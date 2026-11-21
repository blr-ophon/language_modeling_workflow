import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, DataCollatorWithPadding
)
import tqdm
from transformers import  TrainingArguments
from trl import SFTTrainer

# TODO: Do using plain trl first, then let unsloth use be optional


class TrainingArgumentsDistill(TrainingArguments):
    """
    Contains extra training hyperparameters for the distillation loss function
    """
    def __init__(self, *args, alpha=0.5, temperature=2.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.alpha = alpha
        self.temperature = temperature


class TrainerDistill(SFTTrainer):
    def __init__(self, *args, teacher_model=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.teacher_model = teacher_model
        self.teacher_model.eval()
        for param in self.teacher_model.parameters():
            param.requires_grad = False

    def compute_loss(self, model, inputs):
        """
        L = alpha*L_ce + (1-alpha)*L_kd
        L_kd = (T**2)*D_kl
        where:
            L_ce: cross entropy loss of student model and true label
            D_kl: KL divergence of student and teacher model logits
            L_kd: KL divergence normalized by squared temperature
        """
        breakpoint()
        pass

    def compute_loss_old(self, model, inputs, num_items_in_batch=None, return_outputs=False):
        """
        L = alpha*L_ce + (1-alpha)*L_kd
        L_kd = (T**2)*D_kl
        where:
            L_ce: cross entropy loss of student model and true label
            D_kl: KL divergence of student and teacher model logits
            L_kd: KL divergence normalized by squared temperature
        """
        # Get student cross entropy loss (L_ce) and logits
        labels = inputs.get("labels")
        student_outputs = model(**inputs)
        student_logits = student_outputs.logits

        # Cross entropy expects:
        # logits_student: (batch_size*seq_len, vocab_size)
        # labels: (batch_size*seq_len)
        loss_ce = F.cross_entropy(
            student_logits.view(-1, student_logits.size(-1)),
            labels.view(-1),
            ignore_index=self.processing_class.pad_token_id
        )

        # Get teacher logits
        with torch.no_grad():
            teacher_outputs = self.teacher_model(**inputs)
            teacher_logits = teacher_outputs.logits

        loss_kd = self.forward_KL(student_logits, teacher_logits)
        loss = self.args.alpha * loss_ce + (1 - self.args.alpha) * loss_kd
        return (loss, student_outputs) if return_outputs else loss

    def adaptive_kl_loss(self, student_logits, teacher_logits, temperature=1.0, mu=0.5):
        prob_teacher = F.softmax(teacher_logits / temperature, dim=-1)

        # Max value over vocab for each sequence
        max_probs_teacher, _ = prob_teacher.max(dim=-1)     # [batch_size, seq_len]
        flat_max_probs = max_probs_teacher.view(dim=-1)     # [batch_size * seq_len]
        # Define head tokens (top mu% by teacher confidence)
        threshold = torch.quantile(flat_max_probs, 1 - mu)
        head_mask = (max_probs_teacher >= threshold).float()  # 1 for head, 0 for tail

        fwd_kl = self.forward_KL(student_logits, teacher_logits)
        rev_kl = self.reverse_KL(student_logits, teacher_logits)

        # Compute gaps
        g_head = (head_mask * fwd_kl).sum()
        g_tail = ((1 - head_mask) * rev_kl).sum()
        g_total = g_head + g_tail + 1e-8  # avoid division by zero

        # Weighted AKL loss
        akl_loss = (g_head / g_total) * fwd_kl.mean() + (g_tail / g_total) * rev_kl.mean()

        return akl_loss

    def forward_KL(self, student_logits, teacher_logits):
        """
        D_kl(P | Q) = sum(P(x)*log(P(x)/Q(x))
        P is the target distribution, Q is the approximation
        """
        # nn.KLDivLoss expects inputs as log probabilities and labels as normal
        # probabilities. Loss are averaged over batch dimension.
        kl_div = nn.KLDivLoss(reduction="batchmean")
        loss_kd = self.args.temperature ** 2 * kl_div(
            F.log_softmax(student_logits / self.args.temperature, dim=-1),
            F.softmax(teacher_logits / self.args.temperature, dim=-1)
        )
        return loss_kd

    def reverse_KL(self, student_logits, teacher_logits):
        """
        D_kl(Q | P) = sum(Q(x)*log(Q(x)/P(x))
        P is the target distribution, Q is the approximation
        """
        # nn.KLDivLoss expects inputs as log probabilities and labels as normal
        # probabilities. Loss are averaged over batch dimension.
        kl_div = nn.KLDivLoss(reduction="batchmean")
        loss_kd = self.args.temperature ** 2 * kl_div(
            F.log_softmax(teacher_logits / self.args.temperature, dim=-1),
            F.softmax(student_logits / self.args.temperature, dim=-1)
        )
        return loss_kd


def distill_pipeline(cfg, device, teacher_device, train_ds, eval_ds, output_path=None, wandb_run=None):
    """
    If possible, put teacher and model in different GPUs.
    """
    model_path = cfg["model"]

    distill_cfg = cfg["distillation"]
    teacher_model_path = distill_cfg["teacher_model"]

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map=device,
    )

    teacher_model = AutoModelForCausalLM.from_pretrained(
        teacher_model_path,
        device_map=teacher_device,
    )

    teacher_model.eval()
    for param in teacher_model.parameters():
        # Freezes teacher weights. Still, use inference_mode() or no_grad() on
        # forward pass to disable autograd graphs.
        param.requires_grad = False

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    distill(distill_cfg, model, teacher_model, tokenizer, train_ds, eval_ds)


def distill(distill_cfg, model, teacher_model, tokenizer, train_ds, eval_ds):
    train_dl = get_dataloader(
        train_ds, tokenizer,
        distill_cfg["max_length"],
        distill_cfg["batch_size"]
    )

    eval_dl = get_dataloader(
        eval_ds, tokenizer,
        distill_cfg["max_length"],
        distill_cfg["batch_size"]
    )

    # with torch.inference_mode():
    #     teacher_model.eval()

    breakpoint()
    for batch_idx, batch in enumerate(tqdm(train_dl, desc="Processing batches")):
        # Send batch to device then to model
        inputs = {k: v.to(model.device) for k, v in batch.items()}

        model.model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
        )


def get_dataloader(ds, tokenizer, max_length, batch_size):
    def tokenize_example(example):
        return tokenizer(
            example["text"],
            truncation=True,
            max_length=max_length,
        )

    ds = ds.map(
        tokenize_example,
        remove_columns=ds.column_names,
    )

    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    dataloader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collator,
    )

    return dataloader
