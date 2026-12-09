import gc
import torch
from llm_swissknife.data.profiling import profile_sequence_lengths, log_seq_length_histogram
from llm_swissknife.text_generation import run_generation_tests
from transformers import (
    LlamaConfig, AutoTokenizer, LlamaForCausalLM,
    DataCollatorForLanguageModeling, TrainingArguments, Trainer
)

# TODO: Distributed training via accelerate

def load_model(model_cfg, tokenizer):
    architecture  = model_cfg["architecture"]
    if architecture == "llama":
        config = LlamaConfig(
            vocab_size=len(tokenizer),
            hidden_size=model_cfg["hidden_size"],
            intermediate_size=model_cfg["intermediate_size"],
            num_hidden_layers=model_cfg["num_hidden_layers"],
            num_attention_heads=model_cfg["num_attention_heads"],
            num_key_value_heads=model_cfg["num_key_value_heads"],
            max_position_embeddings=model_cfg["max_position_embeddings"],
            rms_norm_eps=model_cfg["rms_norm_eps"],
            rope_theta=model_cfg["rope_theta"],
            bos_token_id=tokenizer.bos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
        model = LlamaForCausalLM(config)

    else:
        # TODO
        model = None

    return model


def pre_train(cfg, device, train_dataset, eval_dataset, output_path=None, wandb_run=None):
    model_cfg = cfg["model"]

    # Load model and tokenizer
    ################################################################################ 

    tokenizer = AutoTokenizer.from_pretrained(model_cfg["tokenizer"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = load_model(model_cfg, tokenizer)

    # Tokenize data
    ################################################################################ 

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=model.context_length,
        )

    train_dataset = train_dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=["text"],
    )
    raw_eval_dataset = eval_dataset
    eval_dataset = eval_dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=["text"],
    )

    # Additional info
    ################################################################################ 

    print("Parameter dtypes:", {
        p.dtype for p in model.parameters()
    })
    print("Quantized:", getattr(model, "is_quantized", False))
    plt, lengths_dataset, lengths = profile_sequence_lengths(
        train_dataset, tokenizer, messages_column=None
    )
    log_seq_length_histogram(lengths, plt, output_path, wandb_run)

    # Load parameters
    ################################################################################ 

    pre_train_cfg = cfg["pre_train"]

    if output_path:
        save_strategy = "steps"
    else:
        save_strategy = "no"

    last_checkpoint = pre_train_cfg["last_checkpoint"]

    epochs = pre_train_cfg["epochs"]
    train_batch_size = pre_train_cfg["train_batch_size"]
    eval_batch_size = pre_train_cfg["eval_batch_size"]
    eval_steps = pre_train_cfg["eval_steps"]
    eval_strategy = pre_train_cfg["eval_strategy"]
    gradient_accumulation_steps = pre_train_cfg["gradient_accumulation_steps"]

    learning_rate = float(pre_train_cfg["learning_rate"])
    optimizer = pre_train_cfg["optimizer"]
    weight_decay = pre_train_cfg["weight_decay"]
    warmup_ratio = pre_train_cfg["warmup_ratio"]

    max_length = pre_train_cfg["max_length"]
    packing = pre_train_cfg["packing"]
    packing_strategy = pre_train_cfg["packing_strategy"]
    padding_free = pre_train_cfg["padding_free"]

    gradient_checkpointing = pre_train_cfg["gradient_checkpointing"]
    gradient_checkpointing_kwargs = {}
    if gradient_checkpointing["enabled"]:
        gradient_checkpointing_kwargs = {
            "offload": gradient_checkpointing["offload"],
            "every_n_layers": gradient_checkpointing["every_n_layers"],
        }
        # Disable KV cache
        model.config.use_cache = False

    empty_cache_steps = pre_train_cfg["empty_cache_steps"]

    save_steps = pre_train_cfg["save_steps"]
    save_total_limit = pre_train_cfg["save_total_limit"]
    logging_steps = pre_train_cfg["logging_steps"]

    # Train
    ################################################################################ 

    kwargs = dict(
        output_dir=f"{output_path}/checkpoints",

        lr_scheduler_type="cosine",
        num_train_epochs=epochs,
        warmup_ratio=warmup_ratio,
        optim=optimizer,
        weight_decay=weight_decay,
        learning_rate=learning_rate,       # Recommended in qlora paper for

        # Data preloading
        dataloader_pin_memory=True,
        dataloader_num_workers=4,
        remove_unused_columns=True,

        # Evaluation, saving and logging
        # Batch size of 16 and this dataset gives around 75 steps total
        eval_steps=eval_steps,
        eval_strategy=eval_strategy,
        save_strategy=save_strategy,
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
    )

    if empty_cache_steps is not None:
        kwargs["torch_empty_cache_steps"] = empty_cache_steps

    training_args = TrainingArguments(**kwargs)

    trainer = Trainer(
        model=model,  # Your GPTModel instance
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )

    trainer.train(resume_from_checkpoint=last_checkpoint)

    del trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    run_generation_tests(
        model=model,
        tokenizer=tokenizer,
        device=device,
        eval_dataset=raw_eval_dataset,
        num_samples=10,
        max_length=128,
        output_path=output_path,
        wandb_run=wandb_run,
        use_unsloth=False,
    )


if __name__ == """__main__""":
    pass
