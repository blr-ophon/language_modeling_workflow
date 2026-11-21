import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, DataCollatorWithPadding
)
import tqdm

# TODO: Do using plain trl first, then let unsloth use be optional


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
