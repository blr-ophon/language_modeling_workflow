import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, DataCollatorWithPadding
)
import tqdm
from transformers import  TrainingArguments
from trl import SFTTrainer, SFTConfig
from utils import profile_sequence_lengths

# TODO: Do using plain trl first, then let unsloth use be optional
# TODO: Pass distill parameters inside cfg to distilltrainer


class DistillConfig(SFTConfig):
    """
    Contains extra training hyperparameters for the distillation loss function
    """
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
    def __init__(self, *args, teacher_model=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.teacher_model = teacher_model
        if self.teacher_model:
            self.teacher_model.eval()
            for param in self.teacher_model.parameters():
                param.requires_grad = False

    def compute_loss(self, model, inputs, num_items_in_batch=None, return_outputs=False):
        """
        loss = alpha*loss_task + beta*loss_logits + gamma*loss_hidden
        """
        alpha = self.args.loss_alpha
        beta = self.args.loss_beta
        gamma = self.args.loss_gamma
        loss_task = None
        loss_logits = None

        device = self.args.student_device           # Perform operations in student device

        # Task loss
        ######################

        labels = inputs["labels"]
        # student_outputs = model(**inputs, output_hidden_states=gamma > 0)
        # student_outputs = model(
        #     # Unpack the input dictionary into keyword arguments, excluding labels
        #     # to prevent the model from computing its own loss.
        #     **{k: v for k, v in inputs.items() if k != "labels"},
        #     output_hidden_states=gamma > 0,
        # )
        # student_logits = student_outputs.logits

        # if alpha > 0:
        #     # For next token prediction, labels are shifted right and last token outputs ignored
        #     shift_logits = student_logits[:, :-1, :]    # Remove last token prediction
        #     shift_labels = labels[:, 1:]                # Remove the first target position
        #     # Flatten batch and sequence dimensions
        #     shift_logits = shift_logits.reshape(-1, student_logits.size(-1))
        #     shift_labels = shift_labels.reshape(-1)

        #     loss_task = F.cross_entropy(
        #         shift_logits,
        #         shift_labels,
        #         ignore_index=-100,  # -100 is the conventional label-masking value
        #                             # used by PyTorch/Hugging Face for ignored targets.
        #     )

        if alpha > 0:
            student_outputs = model(
                **inputs,
                output_hidden_states=gamma > 0
            )
            loss_task = student_outputs.loss

        else:
            loss_task = torch.tensor(0.0, device=device)

        return (loss_task, student_outputs) if return_outputs else loss_task
        # Logit loss
        ######################

        # Get teacher logits

        if beta > 0 or gamma > 0:
            with torch.no_grad():
                teacher_outputs = self.teacher_model(
                        input_ids=inputs["input_ids"],
                        attention_mask=inputs.get("attention_mask"),
                        output_hidden_states=gamma > 0,
                    )
                teacher_logits = teacher_outputs.logits.to(device)

        if beta > 0:
            loss_logits = self._logit_loss(student_logits, teacher_logits)
        else:
            loss_logits = torch.tensor(0.0, device=device)

        # Hidden loss
        ######################

        if gamma > 0:
            # Ignore index (embeddings)
            student_hidden_states = list(student_outputs.hidden_states[1:])
            teacher_hidden_states = list(teacher_outputs.hidden_states[1:])
            for hidden_states in teacher_hidden_states:
                hidden_states = hidden_states.to(device)

            layer_map = self._map_layers(
                list(range(len(teacher_hidden_states))),
                list(range(len(student_hidden_states))),
            )

            loss_hidden = self.calculate_hidden_loss(student_hidden_states, teacher_hidden_states, layer_map)
        else:
            loss_hidden = torch.tensor(0.0, device=device)

        # Final loss and logging
        ######################

        loss = alpha*loss_task + beta*loss_logits + gamma*loss_hidden
        # Log individual and weighted losses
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
                "weighted_logits": (beta * loss_logits).detach().item(),
                "weighted_hidden": (gamma * loss_hidden).detach().item(),
            })

            self._last_distill_log_step = self.state.global_step

        return (loss, student_outputs) if return_outputs else loss

    def calculate_hidden_loss(self, student_hidden_states, teacher_hidden_states, layer_map):
        device = self.args.student_device
        teacher_hidden_states = [teacher_hidden_states[i] for i in layer_map]

        assert len(teacher_hidden_states) == len(student_hidden_states)
        assert len(student_hidden_states) != 0

        layer_similarities = []

        for i, hidden_states in enumerate(student_hidden_states):
            # Flatten batch and sequence dimension
            layer_hs = hidden_states.reshape(-1, hidden_states.shape[-1])
            tch_layer_hs = teacher_hidden_states[i]
            tch_layer_hs = tch_layer_hs.reshape(-1, tch_layer_hs.shape[-1])

            similarities = F.cosine_similarity(layer_hs, tch_layer_hs, dim=-1)
            mean_similarities = torch.mean(similarities, dim=-1)
            layer_similarities.append(mean_similarities)

        loss_hidden = 1 - torch.stack(layer_similarities).mean()

        return loss_hidden
        
    def _map_layers(self, teacher_layers, student_layers):
        mapping = None
        strategy = self.args.mapping_strategy
        T = len(teacher_layers)
        S = len(student_layers)

        if strategy == "uniform":
            mapping = [
                round(i * (T - 1) / (S - 1)) if S > 1 else T - 1
                for i in range(S)
            ]

        elif strategy == "last":
            diff = T - S
            mapping = [i + diff for i in range(S)]

        else:
            pass
            # TODO: raise error notifying invalid stretegy

        return mapping

    def _logit_loss(self, student_logits, teacher_logits):
        """
        Forward KL logit loss
        D_kl(P | Q) = sum(P(x)*log(P(x)/Q(x))
        P is the target distribution, Q is the approximation
        """
        # nn.KLDivLoss expects inputs as log probabilities and labels as normal
        # probabilities. For batch mean it expects [B, N] tensors
        kl_div = nn.KLDivLoss(reduction="batchmean")
        
        # Merge batch and sequence dimension. The KL_div will be averaged by token.
        student_logits = student_logits.reshape(-1, student_logits.shape[-1])
        teacher_logits = teacher_logits.reshape(-1, teacher_logits.shape[-1])

        T = self.args.temperature

        logit_loss = T ** 2 * kl_div(
            F.log_softmax(student_logits / T, dim=-1),
            F.softmax(teacher_logits.detach() / T, dim=-1)
        )

        return logit_loss


def distill_pipeline(cfg, device, teacher_device, train_ds, eval_ds, output_path=None, wandb_run=None):
    model_path = cfg["model"]

    distill_cfg = cfg["distillation"]
    teacher_model_path = distill_cfg["teacher_model"]

    # TODO: handle quantization, peft model loading and library handling here

    distill(cfg, device, device, train_ds, eval_ds, wandb_run)


def distill(cfg, device, teacher_device, train_dataset, eval_dataset, wandb_run=None):
    model_path = cfg["model"]
    distill_cfg = cfg["distillation"]
    teacher_model_path = distill_cfg["teacher_model"]
    mapping_strategy = distill_cfg["mapping_strategy"]
    loss_alpha = distill_cfg["loss_alpha"]
    loss_beta = distill_cfg["loss_beta"]
    loss_gamma = distill_cfg["loss_gamma"]

    output_path = distill_cfg["output_path"]
    last_checkpoint = distill_cfg["last_checkpoint"]
    epochs = distill_cfg["epochs"]
    train_batch_size = distill_cfg["train_batch_size"]
    eval_batch_size = distill_cfg["eval_batch_size"]
    eval_steps = distill_cfg["eval_steps"]
    gradient_accumulation_steps = distill_cfg["gradient_accumulation_steps"]

    learning_rate = float(distill_cfg["learning_rate"])
    optimizer = distill_cfg["optimizer"]
    weight_decay = distill_cfg["weight_decay"]
    warmup_steps = distill_cfg["warmup_steps"]

    max_length = distill_cfg["max_length"]
    packing = distill_cfg["packing"]
    packing_strategy = distill_cfg["packing_strategy"]
    padding_free = distill_cfg["padding_free"]

    is_bf16 = distill_cfg["is_bf16"]

    gradient_checkpointing = distill_cfg["gradient_checkpointing"]
    gradient_checkpointing_kwargs = {}
    if gradient_checkpointing["enabled"]:
        gradient_checkpointing_kwargs={
            "offload": gradient_checkpointing["offload"],
            "every_n_layers": gradient_checkpointing["every_n_layers"],
        }

    empty_cache_steps = distill_cfg["empty_cache_steps"]

    save_steps = distill_cfg["save_steps"]
    save_total_limit = distill_cfg["save_total_limit"]
    logging_steps = distill_cfg["logging_steps"]
    last_checkpoint = distill_cfg["last_checkpoint"]

    liger_kernels = distill_cfg["liger_kernels"]

    # Load model

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype="auto",
        device_map=device,
    )
    if gradient_checkpointing:
        # Disable KV cache
        model.config.use_cache = False

    # Load teacher model

    teacher_model = AutoModelForCausalLM.from_pretrained(
        teacher_model_path,
        torch_dtype="auto",
        device_map=teacher_device,
    )
    teacher_model.eval()
    for param in teacher_model.parameters():
        # Freezes teacher weights
        param.requires_grad = False

    # Dtype and quantization handling. TODO

    print("Parameter dtypes:", {
        p.dtype for p in model.parameters()
    })
    print("Quantized:", getattr(model, "is_quantized", False))


    # Dataset handling. Template etc. TODO

    # TODO: log histogram to wandb
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    profile_sequence_lengths(train_dataset, tokenizer, messages_column=None)

    kwargs = dict(
        mapping_strategy=mapping_strategy,
        student_device=device,
        loss_alpha=loss_alpha,
        loss_beta=loss_beta,
        loss_gamma=loss_gamma,

        use_liger_kernel=liger_kernels,
        bf16=is_bf16,
        fp16=(not is_bf16),

        output_dir=f"{output_path}/checkpoints",

        num_train_epochs=epochs,
        warmup_steps=warmup_steps,
        optim=optimizer,
        weight_decay=weight_decay,
        learning_rate=learning_rate,       # Recommended in qlora paper for
                                           # models below 33B.
        # Data preloading
        dataloader_pin_memory=True,
        dataloader_num_workers=4,
        remove_unused_columns=True,

        # Evaluation, saving and logging
        # Batch size of 16 and this dataset gives around 75 steps total
        eval_strategy="no",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=save_total_limit,
        logging_strategy="steps",
        logging_steps=logging_steps,
        report_to="wandb" if wandb_run is not None else "none",

        # Effective batch size = batch_size * accumulation_steps
        per_device_train_batch_size=train_batch_size,
        per_device_eval_batch_size=eval_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,

        gradient_checkpointing=gradient_checkpointing["enabled"],
        gradient_checkpointing_kwargs=gradient_checkpointing_kwargs,

        # Truncation and packing
        max_length=max_length,
        packing=packing,
        packing_strategy=packing_strategy,
        padding_free=padding_free,
        # torch_compile=True,
        # torch_compile_backend="inductor",

        # completion_only_loss=True           # When using 'prompt' and 'completion' columns
    )

    if empty_cache_steps is not None:
        kwargs["torch_empty_cache_steps"] = empty_cache_steps

    training_args = DistillConfig(**kwargs)

    trainer = DistillTrainer(
        args=training_args,
        model=model,
        teacher_model=teacher_model,
        # peft_config=model.peft_config,

        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
    )

    trainer.train(resume_from_checkpoint=last_checkpoint)
    trainer.save_model(output_path)
