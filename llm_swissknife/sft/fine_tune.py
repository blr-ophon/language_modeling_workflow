import gc
import torch
from trl import SFTConfig, SFTTrainer
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftConfig
from llm_swissknife.data.profiling import profile_sequence_lengths, log_seq_length_histogram
from llm_swissknife.peft_utils import load_peft_model
from llm_swissknife.text_generation import run_generation_tests


# TODO: Currently supports only language modeling.
#       If instruction fine-tuning. Apply chat template and completion loss


def fine_tune(cfg, device, train_dataset, eval_dataset, output_path=None, wandb_run=None):
    """
    Fine-tune model using custom training configuration and kernels
    """
    model_path = cfg["model"]
    peft_adapter_path = cfg["peft_adapter"]

    fine_tune_cfg = cfg["sft"]

    if output_path:
        save_strategy = "steps"
    else:
        save_strategy = "no"

    last_checkpoint = fine_tune_cfg["last_checkpoint"]
    epochs = fine_tune_cfg["epochs"]
    train_batch_size = fine_tune_cfg["train_batch_size"]
    eval_batch_size = fine_tune_cfg["eval_batch_size"]
    eval_steps = fine_tune_cfg["eval_steps"]
    eval_strategy = fine_tune_cfg["eval_strategy"]
    gradient_accumulation_steps = fine_tune_cfg["gradient_accumulation_steps"]

    learning_rate = float(fine_tune_cfg["learning_rate"])
    optimizer = fine_tune_cfg["optimizer"]
    weight_decay = fine_tune_cfg["weight_decay"]
    warmup_ratio = fine_tune_cfg["warmup_ratio"]

    max_length = fine_tune_cfg["max_length"]
    packing = fine_tune_cfg["packing"]
    packing_strategy = fine_tune_cfg["packing_strategy"]
    padding_free = fine_tune_cfg["padding_free"]

    is_bf16 = fine_tune_cfg["is_bf16"]

    gradient_checkpointing = fine_tune_cfg["gradient_checkpointing"]
    gradient_checkpointing_kwargs = {}
    if gradient_checkpointing["enabled"]:
        gradient_checkpointing_kwargs={
            "offload": gradient_checkpointing["offload"],
            "every_n_layers": gradient_checkpointing["every_n_layers"],
        }

    empty_cache_steps = fine_tune_cfg["empty_cache_steps"]

    save_steps = fine_tune_cfg["save_steps"]
    save_total_limit = fine_tune_cfg["save_total_limit"]
    logging_steps = fine_tune_cfg["logging_steps"]
    last_checkpoint = fine_tune_cfg["last_checkpoint"]

    liger_kernels = fine_tune_cfg["liger_kernels"]
    use_unsloth = fine_tune_cfg["use_unsloth"]
    unsloth_gradient_checkpointing = fine_tune_cfg.get("unsloth_gradient_checkpointing", True)
    effective_grad_ckpt = unsloth_gradient_checkpointing if use_unsloth else gradient_checkpointing["enabled"]
    effective_grad_ckpt_kwargs = {} if use_unsloth else gradient_checkpointing_kwargs

    # Load model
    # TODO: Dtype and quantization handling
    peft_cfg = fine_tune_cfg["peft"]

    peft_enabled = peft_cfg["enabled"]
    load_in_4bit = peft_cfg["load_in_4bit"]

    if peft_enabled:

        if last_checkpoint is not None:
            # Retrieve original LoRA configuration
            # When using last checkpoint, you must load base model and
            # create a new adapter identical to the one used, instead of
            # loading it. The checkpoint will load weights from training

            config = PeftConfig.from_pretrained(peft_adapter_path)
            peft_cfg = {
                "lora_rank": config.r,
                "lora_alpha": config.lora_alpha,
                "target_modules": config.target_modules
                }

        model, tokenizer = load_peft_model(
            model_path=model_path,
            adapter_path=None if last_checkpoint else peft_adapter_path,
            is_bf16=is_bf16,
            max_length=max_length,
            load_in_4bit=load_in_4bit,
            peft_config=peft_cfg,
            is_trainable=True,
            use_unsloth=use_unsloth,
            use_unsloth_gradient_checkpointing=unsloth_gradient_checkpointing,
        )

    else:
        # TODO: Unsloth without LoRA
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype="auto",
            device_map=device,
        )

        tokenizer = AutoTokenizer.from_pretrained(model_path)

    if effective_grad_ckpt:
        # Disable KV cache
        model.config.use_cache = False

    print("Parameter dtypes:", {
        p.dtype for p in model.parameters()
    })
    print("Quantized:", getattr(model, "is_quantized", False))

    # TODO: Dataset handling. Chat template etc.

    plt, lengths_dataset, lengths = profile_sequence_lengths(
        train_dataset, tokenizer, messages_column=None
    )
    log_seq_length_histogram(lengths, plt, output_path, wandb_run)

    kwargs = dict(
        use_liger_kernel=liger_kernels,
        bf16=is_bf16,
        fp16=(not is_bf16),

        output_dir=f"{output_path}/checkpoints",

        num_train_epochs=epochs,
        warmup_ratio=warmup_ratio,
        optim=optimizer,
        weight_decay=weight_decay,
        learning_rate=learning_rate,       # Recommended in qlora paper for
                                           # models below 33B.
        # Data preloading
        dataloader_pin_memory=True,
        dataloader_num_workers=4,
        remove_unused_columns=True,
        group_by_length=True,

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

        gradient_checkpointing=effective_grad_ckpt,
        gradient_checkpointing_kwargs=effective_grad_ckpt_kwargs,

        # Truncation and packing
        max_length=max_length,
        packing=packing,
        packing_strategy=packing_strategy,
        padding_free=padding_free,
        # torch_compile=True,
        # torch_compile_backend="inductor",

        # completion_only_loss=True           # When ising 'prompt' and 'completion' columns
    )

    if empty_cache_steps is not None:
        kwargs["torch_empty_cache_steps"] = empty_cache_steps

    training_args = SFTConfig(**kwargs)

    trainer = SFTTrainer(
        args=training_args,
        model=model,
        # peft_config=model.peft_config,

        train_dataset=train_dataset,
        eval_dataset=eval_dataset,

        # use_cache=False,
    )

    trainer.train(resume_from_checkpoint=last_checkpoint)

    if output_path is not None:
        # TODO: handle overwrite
        trainer.save_model(output_path)

        if wandb_run is not None:
            model_info = {
                "local_name": output_path
            }
            wandb_run.config.update({"local_info": model_info})

    del trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    run_generation_tests(
        model=model,
        tokenizer=tokenizer,
        device=device,
        eval_dataset=eval_dataset,
        num_samples=10,
        max_length=128,
        output_path=output_path,
        wandb_run=wandb_run,
        use_unsloth=use_unsloth,
    )
