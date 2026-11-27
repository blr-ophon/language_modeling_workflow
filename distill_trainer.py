import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from types import SimpleNamespace

from trl import SFTTrainer, SFTConfig
from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss

# NOTE: Teacher and student should be on the same device;
#       otherwise teacher_head.weight.to(device) copies ~1 GB every step.
# TODO: Study this code. Implement skew-kld
# TODO: Mask padding tokens in hidden loss


class DistillConfig(SFTConfig):
    def __init__(self, *args, mapping_strategy, alpha=0.5, temperature=2.0,
                 student_device, loss_alpha, loss_beta, loss_gamma, **kwargs):
        super().__init__(*args, **kwargs)
        self.alpha = alpha
        self.temperature = temperature
        self.mapping_strategy = mapping_strategy
        self.student_device = student_device
        self.loss_alpha = loss_alpha
        self.loss_beta = loss_beta
        self.loss_gamma = loss_gamma


class DistillTrainer(SFTTrainer):
    """
    loss = alpha * CE + beta * T^2 * KL(teacher || student) + gamma * hidden alignment

    No [B, T, V] tensor is ever built:
      * CE  -> Liger's fused linear cross-entropy, which streams over the vocab
      * KL  -> chunked over tokens (only [chunk, V] at a time, recomputed in backward)
      * hidden states -> returned by the backbone forward, because we call the backbone
    """

    def __init__(self, *args, teacher_model=None, kl_chunk=256, **kwargs):
        super().__init__(*args, **kwargs)
        self.teacher_model = teacher_model
        self.kl_chunk = kl_chunk
        if self.teacher_model is not None:
            self.teacher_model.eval()
            self.teacher_model.requires_grad_(False)

        # ignore_index=-100 is the Liger default; add softcap=... for Gemma-2 style models
        self._ce = LigerFusedLinearCrossEntropyLoss(reduction="sum")

    # ------------------------------------------------------------------ plumbing
    @staticmethod
    def _unwrap(model):
        while hasattr(model, "module"):            # DDP / FSDP
            model = model.module
        return model

    @classmethod
    def _base(cls, model):
        model = cls._unwrap(model)
        return model.get_base_model() if hasattr(model, "get_base_model") else model

    @classmethod
    def _backbone(cls, model):
        base = cls._base(model)
        return getattr(base, base.base_model_prefix, base)

    @classmethod
    def _lm_head(cls, model):
        return cls._base(model).get_output_embeddings()

    def _forward_backbone(self, model, inputs, need_hidden):
        kw = {k: v for k, v in inputs.items() if k != "labels"}
        kw["use_cache"] = False
        kw["output_hidden_states"] = need_hidden
        return self._backbone(model)(**kw)

    # ------------------------------------------------------------------ KL chunk
    def _kl_chunk(self, hs, ht, Ws, bs, Wt, bt, T):
        zs = F.log_softmax(F.linear(hs, Ws, bs) / T, dim=-1, dtype=torch.float32)
        with torch.no_grad():
            zt = F.log_softmax(F.linear(ht, Wt, bt) / T, dim=-1, dtype=torch.float32)
        return F.kl_div(zs, zt, log_target=True, reduction="none").sum()

    def _chunked_kl(self, s_in, t_in, Ws, bs, Wt, bt):
        total = s_in.new_zeros(())
        for i in range(0, s_in.shape[0], self.kl_chunk):
            sl = slice(i, i + self.kl_chunk)
            total = total + checkpoint(
                self._kl_chunk, s_in[sl], t_in[sl], Ws, bs, Wt, bt,
                self.args.temperature, use_reentrant=False,
            )
        return total

    # ------------------------------------------------------------------ loss
    def compute_loss(self, model, inputs, num_items_in_batch=None, return_outputs=False):
        alpha, beta, gamma = self.args.loss_alpha, self.args.loss_beta, self.args.loss_gamma
        T = self.args.temperature

        # Eval / predict: no distillation, plain forward is fine.
        if not model.training:
            outputs = model(**inputs)
            return (outputs.loss, outputs) if return_outputs else outputs.loss

        # 1) Backbones only. No lm_head call -> no logits, and hidden states come back.
        s_out = self._forward_backbone(model, inputs, need_hidden=gamma > 0)
        s_last = s_out.last_hidden_state
        s_hidden = s_out.hidden_states if gamma > 0 else None

        t_last = t_hidden = None
        if beta > 0 or gamma > 0:
            with torch.no_grad():
                t_out = self._forward_backbone(self.teacher_model, inputs, need_hidden=gamma > 0)
            t_last = t_out.last_hidden_state
            t_hidden = t_out.hidden_states if gamma > 0 else None

        device = s_last.device
        zero = s_last.new_zeros(())

        # 2) Next-token positions, flattened to [N, H] / [N].
        labels = inputs["labels"]
        s_in = s_last[:, :-1].reshape(-1, s_last.shape[-1])
        y = labels[:, 1:].reshape(-1)
        n_local = (y != -100).sum().clamp(min=1)

        head = self._lm_head(model)
        Ws, bs = head.weight, head.bias

        # 3) Task loss -- Liger fused CE on (hidden, lm_head.weight, labels).
        loss = zero
        loss_task = zero
        loss_logits = zero

        if alpha > 0:
            loss_task = self._ce(Ws, s_in, y, bias=bs) / n_local
            loss = loss + alpha * loss_task

        # 4) Logit KD -- KL(P_teacher || P_student), chunked over tokens.
        if beta > 0:
            t_head = self._lm_head(self.teacher_model)
            t_in = t_last[:, :-1].reshape(-1, t_last.shape[-1]).to(device)
            Wt = t_head.weight.to(device)              # no-op when co-located
            bt = t_head.bias.to(device) if t_head.bias is not None else None
            loss_logits = self._chunked_kl(s_in, t_in, Ws, bs, Wt, bt) / n_local
            loss = loss + beta * T ** 2 * loss_logits  # T^2 keeps the KL gradient scale

        # Keep TRL's token scaling when the Trainer hands us the global count.
        if num_items_in_batch is not None:
            loss = loss * (n_local / torch.as_tensor(num_items_in_batch, device=device).clamp(min=1))

        # 5) Hidden alignment (cosine per mapped layer).
        loss_hidden = zero
        if gamma > 0:
            s_layers = list(s_hidden[1:])                   # drop the embedding output
            t_layers = [h.to(device) for h in t_hidden[1:]] # detached: teacher has no graph
            assert s_layers[0].requires_grad, \
                "student hidden states are detached (reentrant gradient checkpointing?)"
            layer_map = self._map_layers(list(range(len(t_layers))), list(range(len(s_layers))))
            loss_hidden = self.calculate_hidden_loss(s_layers, t_layers, layer_map)
            loss = loss + gamma * loss_hidden

        # Logging
        if (
            model.training
            and self.state.global_step > 0
            and self.state.global_step % self.args.logging_steps == 0
            and getattr(self, "_last_distill_log_step", -1) != self.state.global_step
        ):
            self.log({
                "loss_task": loss_task.detach().item(),
                "loss_logits": loss_logits.detach().item(),
                "loss_hidden": loss_hidden.detach().item(),
                "weighted_task": (alpha * loss_task).detach().item(),
                "weighted_logits": (beta * T ** 2 * loss_logits).detach().item(),
                "weighted_hidden": (gamma * loss_hidden).detach().item(),
            })
            self._last_distill_log_step = self.state.global_step

        if return_outputs:
            return loss, SimpleNamespace(loss=loss.detach())
        return loss

    # ------------------------------------------------------------------ hidden alignment
    def calculate_hidden_loss(self, student_hidden_states, teacher_hidden_states, layer_map):
        teacher_hidden_states = [teacher_hidden_states[i] for i in layer_map]

        assert len(teacher_hidden_states) == len(student_hidden_states)
        assert len(student_hidden_states) != 0

        layer_similarities = []
        for i, hidden_states in enumerate(student_hidden_states):
            layer_hs = hidden_states.reshape(-1, hidden_states.shape[-1])
            tch_layer_hs = teacher_hidden_states[i].reshape(-1, teacher_hidden_states[i].shape[-1])
            similarities = F.cosine_similarity(layer_hs, tch_layer_hs, dim=-1)
            layer_similarities.append(similarities.mean())

        return 1 - torch.stack(layer_similarities).mean()

    def _map_layers(self, teacher_layers, student_layers):
        strategy = self.args.mapping_strategy
        T, S = len(teacher_layers), len(student_layers)

        if strategy == "uniform":
            return [round(i * (T - 1) / (S - 1)) if S > 1 else T - 1 for i in range(S)]
        if strategy == "last":
            diff = T - S
            return [i + diff for i in range(S)]
        raise ValueError(f"unknown mapping_strategy: {strategy!r}")


