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
                 student_device, loss_alpha, loss_beta, loss_gamma, 
                 use_fdd=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.alpha = alpha
        self.temperature = temperature
        self.mapping_strategy = mapping_strategy
        self.student_device = student_device
        self.loss_alpha = loss_alpha
        self.loss_beta = loss_beta
        self.loss_gamma = loss_gamma
        self.use_fdd = use_fdd


class DistillTrainer(SFTTrainer):
    """
    loss = alpha * CE + beta * T^2 * KL(teacher || student) + gamma * hidden_alignment

    Nothing of shape [B, T, V] is ever built:
      * the backbones are called directly, so their hidden states are available
      * CE goes through Liger's Triton kernel, which streams over the vocabulary
      * the KL is chunked over tokens (kl_chunk sets the peak, not the total)
    """

    def __init__(self, *args, teacher_model=None, kl_chunk=512, **kwargs):
        super().__init__(*args, **kwargs)

        self.teacher_model = teacher_model
        self.kl_chunk = kl_chunk

        if self.teacher_model is not None:
            # eval + no_grad: the teacher must never accumulate gradients or dropout
            self.teacher_model.eval()
            self.teacher_model.requires_grad_(False)

        # Task loss. "sum" because we normalize by the token count ourselves
        # (`num_items_in_batch` aware); add `softcap=...` for Gemma-2 style models.
        self._ce = LigerFusedLinearCrossEntropyLoss(reduction="sum")

    # ---------------------------------------------------------------- plumbing

    @staticmethod
    def _unwrap(model):
        # DDP / FSDP wrap the real model; gradient hooks fire either way
        while hasattr(model, "module"):
            model = model.module
        return model

    @classmethod
    def _base(cls, model):
        # PeftModel -> the HF causal LM that owns `.model` and `.lm_head`
        model = cls._unwrap(model)
        return model.get_base_model() if hasattr(model, "get_base_model") else model

    @classmethod
    def _backbone(cls, model):
        # LlamaForCausalLM -> .model (LlamaModel); handles gpt_neox, transformer, ...
        base = cls._base(model)
        return getattr(base, base.base_model_prefix, base)

    @classmethod
    def _lm_head(cls, model):
        # the output embedding module itself: .weight is what Liger needs
        return cls._base(model).get_output_embeddings()

    def _forward_backbone(self, model, inputs, need_hidden):
        """Backbone only -- no lm_head call, so no logits. Hidden states on request."""
        # `labels` is dropped because we compute the loss ourselves from hidden states;
        # everything else (attention_mask, position_ids, seq_lengths) must pass through
        # so padding-free / packed batches behave exactly as they do in a normal forward.
        kw = {k: v for k, v in inputs.items() if k != "labels"}
        kw["use_cache"] = False                      # incompatible with gradient checkpointing
        kw["output_hidden_states"] = need_hidden
        return self._backbone(model)(**kw)

    @staticmethod
    def _token_mask(inputs):
        """[B*T] bool of real (non-pad) tokens. None when the batch is padding-free
        (no attention_mask), in which case every token is real and no masking is needed."""
        attn = inputs.get("attention_mask")
        return None if attn is None else attn.reshape(-1).bool()

    # ------------------------------------------------------------------ KL

    def _kl_chunk(self, hs, ht, Ws, bs, Wt, bt, T):
        """One chunk of KL(teacher || student). Shapes: hs [c, Hs], ht [c, Ht]."""
        # fp32 log_softmax: KL over a 128k vocab in bf16 is noisy, and we only pay
        # for `c` tokens at a time. `dtype=` upcasts inside the kernel, no extra copy.
        zs = F.log_softmax(F.linear(hs, Ws, bs) / T, dim=-1, dtype=torch.float32)
        with torch.no_grad():
            zt = F.log_softmax(F.linear(ht, Wt, bt) / T, dim=-1, dtype=torch.float32)
        # log_target=True -> log_target * (log_target - input), i.e. KL(teacher || student),
        # same direction as the old _logit_loss. Sum, not mean: the caller normalizes.
        return F.kl_div(zs, zt, log_target=True, reduction="none").sum()

    def _chunked_kl(self, s_in, t_in, Ws, bs, Wt, bt):
        """Sum of per-token KL over all rows. `checkpoint` is what bounds memory:
        without it autograd keeps an [N, V] fp32 log-softmax for the whole batch."""
        total = s_in.new_zeros(())
        for i in range(0, s_in.shape[0], self.kl_chunk):
            sl = slice(i, i + self.kl_chunk)
            # note: the backward pass recomputes each chunk, i.e. re-reads the
            # lm_head weights once more. Larger chunks = fewer re-reads = faster.
            total = total + checkpoint(
                self._kl_chunk, s_in[sl], t_in[sl], Ws, bs, Wt, bt,
                self.args.temperature, use_reentrant=False,
            )
        return total

    # ------------------------------------------------------------------ loss

    def compute_loss(self, model, inputs, num_items_in_batch=None, return_outputs=False):
        alpha = self.args.loss_alpha          # weight of the task loss (CE)
        beta = self.args.loss_beta            # weight of the logit KD term (before T^2)
        gamma = self.args.loss_gamma          # weight of the hidden-state alignment
        use_fdd = self.args.use_fdd           # Align layer distance instead of activations
        T = self.args.temperature             # KD temperature (CE always uses T=1)

        # Eval / predict: nothing to distil. Keep the stock forward so
        # prediction_step / compute_metrics still see `.logits`.
        if not model.training:
            outputs = model(**inputs)
            return (outputs.loss, outputs) if return_outputs else outputs.loss

        # ---- 1. Student backbone. No LM head -> no [B, T, V], hidden states on request.
        s_out = self._forward_backbone(model, inputs, need_hidden=gamma > 0)
        s_last = s_out.last_hidden_state                 # [B, T, Hs] == lm_head input
        s_hidden = s_out.hidden_states if gamma > 0 else None   # (embed + one per layer)

        # ---- 2. Teacher backbone, frozen. Also returns hidden states, never logits.
        t_last = t_hidden = None
        if beta > 0 or gamma > 0:                        # skip it entirely if unused
            with torch.no_grad():
                t_out = self._forward_backbone(self.teacher_model, inputs, need_hidden=gamma > 0)
            t_last = t_out.last_hidden_state
            t_hidden = t_out.hidden_states if gamma > 0 else None

        device = s_last.device
        zero = s_last.new_zeros(())

        # ---- 3. Shift to next-token positions and drop everything that isn't scored.
        # After this, CE and KL share the exact same support, so alpha and beta stay
        # comparable. Under padding_free there is no attention_mask and (normally) no
        # -100, so `keep` is all-True and this is a no-op.
        labels = inputs["labels"]
        s_in = s_last[:, :-1].reshape(-1, s_last.shape[-1])
        y = labels[:, 1:].reshape(-1)
        keep = y != -100
        n_local = keep.sum().clamp(min=1)                # token count for both losses

        s_in = s_in[keep]                                # also saves head compute on pads
        y = y[keep]                                      # no -100 left, ignore_index is inert

        head = self._lm_head(model)
        Ws, bs = head.weight, head.bias

        loss = zero
        loss_task = zero
        loss_logits = zero

        # ---- 4. Task loss: Liger fused linear CE on (hidden, lm_head.weight, labels).
        if alpha > 0:
            loss_task = self._ce(Ws, s_in, y, bias=bs) / n_local
            loss = loss + alpha * loss_task

        # ---- 5. Logit KD: KL(teacher || student) at temperature T, chunked over tokens.
        if beta > 0:
            t_head = self._lm_head(self.teacher_model)
            t_in = t_last[:, :-1].reshape(-1, t_last.shape[-1])[keep].to(device)
            Wt = t_head.weight.to(device)                # no-op when co-located
            bt = t_head.bias.to(device) if t_head.bias is not None else None
            loss_logits = self._chunked_kl(s_in, t_in, Ws, bs, Wt, bt) / n_local
            # T^2 re-scales the gradient so the soft term keeps its magnitude as T grows
            loss = loss + beta * T ** 2 * loss_logits

        # ---- 6. Gradient accumulation: HF gives the *global* token count, so divide by
        # it instead of this microbatch's count. Logged terms stay per-token means.
        if num_items_in_batch is not None:
            loss = loss * (n_local / torch.as_tensor(num_items_in_batch, device=device).clamp(min=1))

        # ---- 7. Hidden-state alignment (cosine per mapped layer, no vocab dimension).
        loss_hidden = zero
        if gamma > 0:
            s_layers = list(s_hidden[1:])                # index 0 is the embedding output
            t_layers = [h.to(device) for h in t_hidden[1:]]   # teacher is already detached
            # With reentrant gradient checkpointing the recomputed states come back
            # detached: loss_hidden would be non-zero but contribute no gradient.
            assert s_layers[0].requires_grad, "student hidden states are detached"

            # Default: align on every real token, prompt included -- usually what you
            # want for a pruned student. Swap for `labels.reshape(-1) != -100` to align
            # only on the completion tokens that CE/KL are trained on.
            token_mask = self._token_mask(inputs)

            # student layer i <-> teacher layer layer_map[i]  (see _map_layers)
            layer_map = self._map_layers(list(range(len(t_layers))), list(range(len(s_layers))))
            if use_fdd is True:
                loss_hidden = self.calculate_layer_distance_loss(s_layers, t_layers, layer_map, token_mask)
            else:
                loss_hidden = self.calculate_hidden_loss(s_layers, t_layers, layer_map, token_mask)
            loss = loss + gamma * loss_hidden

        # ---- 8. Logging: guard so it fires once per logging step, not per microbatch.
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

        # No CausalLMOutput here: there are no logits to hand back.
        if return_outputs:
            return loss, SimpleNamespace(loss=loss.detach())
        return loss

    # ------------------------------------------------------- Activation distance alignment

    def calculate_layer_distance_loss(self, student_hidden_states, teacher_hidden_states,
                                      layer_map, token_mask=None):
        """
        student_hidden_states : list of [B, T, Hs], one per student layer (embedding removed)
        teacher_hidden_states : list of [B, T, Ht], one per teacher layer (embedding removed)
        layer_map             : list of length len(student); layer_map[i] is the teacher
                                layer index paired with student layer i
        token_mask            : optional [B*T] bool, real tokens only
        """
        # Reduce the teacher stack down to the layers we actually compare against.
        teacher_hidden_states = [teacher_hidden_states[i] for i in layer_map]
        assert len(teacher_hidden_states) == len(student_hidden_states)
        assert len(student_hidden_states) != 0

        # Distance between a layer and the next one activation
        distance_similarities = []
        for i in range(len(student_hidden_states) - 1):
            hs = student_hidden_states[i]
            hs_next = student_hidden_states[i+1]
            ths = teacher_hidden_states[i]
            ths_next = teacher_hidden_states[i+1]

            hs = hs.reshape(-1, hs.shape[-1])
            hs_next = hs_next.reshape(-1, hs_next.shape[-1])
            ths = ths.reshape(-1, ths.shape[-1])
            ths_next = ths_next.reshape(-1, ths_next.shape[-1])

            if token_mask is not None:
                hs, ths = hs[token_mask], ths[token_mask]
                hs_next, ths_next = hs_next[token_mask], ths_next[token_mask]
            if hs.shape[0] == 0:                         # fully masked microbatch
                continue

            tch_distance = ths_next - ths
            std_distance = hs_next - hs

            distance_similarities.append(F.cosine_similarity(std_distance, tch_distance, dim=-1).mean())

        if not distance_similarities:
            return student_hidden_states[0].new_tensor(0.0)

        return 1 - torch.stack(distance_similarities).mean()

    # ------------------------------------------------------- hidden alignment

    def calculate_hidden_loss(self, student_hidden_states, teacher_hidden_states, layer_map,
                              token_mask=None):
        """
        student_hidden_states : list of [B, T, Hs], one per student layer (embedding removed)
        teacher_hidden_states : list of [B, T, Ht], one per teacher layer (embedding removed)
        layer_map             : list of length len(student); layer_map[i] is the teacher
                                layer index paired with student layer i
        token_mask            : optional [B*T] bool, real tokens only
        """
        # Reduce the teacher stack down to the layers we actually compare against.
        teacher_hidden_states = [teacher_hidden_states[i] for i in layer_map]
        assert len(teacher_hidden_states) == len(student_hidden_states)
        assert len(student_hidden_states) != 0

        layer_similarities = []
        for hs, ths in zip(student_hidden_states, teacher_hidden_states):
            # (B, T, H) -> (B*T, H): one cosine per token, not per sequence.
            # Cosine requires Hs == Ht; a width-pruned residual stream needs a
            # projection here (or CKA, which is dimension-agnostic).
            hs = hs.reshape(-1, hs.shape[-1])
            ths = ths.reshape(-1, ths.shape[-1])

            if token_mask is not None:
                hs, ths = hs[token_mask], ths[token_mask]
            if hs.shape[0] == 0:                         # fully masked microbatch
                continue

            # mean over tokens of this layer, then mean over layers
            layer_similarities.append(F.cosine_similarity(hs, ths, dim=-1).mean())

        if not layer_similarities:
            return student_hidden_states[0].new_tensor(0.0)

        return 1 - torch.stack(layer_similarities).mean()

    def _map_layers(self, teacher_layers, student_layers):
        """Returns a list of length S: student layer i -> teacher layer index."""
        strategy = self.args.mapping_strategy
        T, S = len(teacher_layers), len(student_layers)

        if strategy == "uniform":
            # spread the student's S layers evenly over the teacher's T
            return [round(i * (T - 1) / (S - 1)) if S > 1 else T - 1 for i in range(S)]

        if strategy == "last":
            # skip the teacher's first T-S layers, then pair one-to-one
            return [i + (T - S) for i in range(S)]

        raise ValueError(f"unknown mapping_strategy: {strategy!r}")
