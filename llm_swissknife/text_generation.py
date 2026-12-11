from pathlib import Path
import torch
import wandb


COMPLETION_TEST_PROMPTS = [
    (
        "general_knowledge",
        "The capital of France is Paris, and the capital of Japan is",
    ),
    (
        "science",
        "Photosynthesis is the biological process by which plants convert sunlight into",
    ),
    (
        "history",
        "In 1969, the Apollo 11 mission achieved a historic milestone when",
    ),
    (
        "math",
        "If a train travels at 60 kilometers per hour for 2.5 hours, the total distance covered is",
    ),
    (
        "logic_reasoning",
        "All mammals are warm-blooded. Whales are mammals. Therefore, whales are",
    ),
    (
        "literature",
        "It was a cold, silent night in the old coastal village when the lighthouse keeper noticed",
    ),
    (
        "coding",
        'def fibonacci(n):\n    """Return the nth Fibonacci number."""\n    if n <= 1:\n        return n\n',
    ),
    (
        "geography",
        "The Amazon River flows primarily through South America and empties into the",
    ),
    (
        "commonsense",
        "When you put a glass of water into a freezer at -10 degrees Celsius, after a few hours the water will",
    ),
    (
        "portuguese",
        "A inteligência artificial tem transformado diversas áreas da sociedade moderna, incluindo",
    ),
]


def generate_text(model, tokenizer, device, prompt, max_new_tokens, num_beams=1):
    tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    pad_token_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    with torch.no_grad():
        outputs = model.generate(
            inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=max_new_tokens,
            num_return_sequences=1,
            pad_token_id=pad_token_id,
            do_sample=False,
            num_beams=num_beams,
            no_repeat_ngram_size=2,
        )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


def text_completion_test(model, tokenizer, device, max_length=128):
    """Generate 10 diverse text completion samples across different domains."""
    tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    model.eval()
    samples = []

    for category, prompt in COMPLETION_TEST_PROMPTS:
        input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"]
        max_new_tokens = max(1, max_length - input_ids.shape[1])
        completion = generate_text(
            model=model,
            tokenizer=tokenizer,
            device=device,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
        )
        samples.append({
            "category": category,
            "prompt": prompt,
            "completion": completion,
        })

    return samples


def text_completion_from_ds(model, tokenizer, device, ds, num_samples, max_length=128):
    """Generate text completions or QA answers from a dataset with a 'prompt' or 'text' column."""
    tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    column_names = getattr(ds, "column_names", None)
    if column_names is None and len(ds) > 0 and isinstance(ds[0], dict):
        column_names = list(ds[0].keys())

    if column_names and "prompt" in column_names:
        col = "prompt"
    elif column_names and "text" in column_names:
        col = "text"
    else:
        raise ValueError("Dataset must contain a 'prompt' or 'text' column.")

    model.eval()
    samples = []
    n = min(num_samples, len(ds))

    for idx in range(n):
        raw_text = ds[idx][col]
        token_ids = tokenizer(raw_text, add_special_tokens=False)["input_ids"]

        if col == "text":
            max_prompt_tokens = max(1, max_length // 2)
        else:
            max_prompt_tokens = max(1, max_length - 1)

        if len(token_ids) > max_prompt_tokens:
            prompt_text = tokenizer.decode(
                token_ids[:max_prompt_tokens],
                skip_special_tokens=True,
            )
            prompt_len = max_prompt_tokens
        else:
            prompt_text = raw_text
            prompt_len = len(token_ids)

        max_new_tokens = max(1, max_length - prompt_len)
        completion = generate_text(
            model=model,
            tokenizer=tokenizer,
            device=device,
            prompt=prompt_text,
            max_new_tokens=max_new_tokens,
        )
        samples.append({
            "index": idx,
            "column": col,
            "prompt": prompt_text,
            "completion": completion,
        })

    return samples


def run_generation_tests(
    model,
    tokenizer,
    device,
    eval_dataset=None,
    num_samples=10,
    max_length=128,
    output_path=None,
    wandb_run=None,
    use_unsloth=False,
    stage=None,
):
    """Run fixed-prompt and optional eval-dataset generation tests, saving .txt files and W&B tables."""
    if use_unsloth:
        from unsloth import FastLanguageModel
        FastLanguageModel.for_inference(model)
    else:
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        if hasattr(model, "config") and hasattr(model.config, "use_cache"):
            model.config.use_cache = True
    model.eval()

    fixed_samples = text_completion_test(
        model=model,
        tokenizer=tokenizer,
        device=device,
        max_length=max_length,
    )

    ds_samples = []
    if eval_dataset is not None and len(eval_dataset) > 0:
        ds_samples = text_completion_from_ds(
            model=model,
            tokenizer=tokenizer,
            device=device,
            ds=eval_dataset,
            num_samples=num_samples,
            max_length=max_length,
        )

    prefix = f"{stage}_" if stage else ""
    stage_suffix = f" ({stage.replace('_', ' ').title()})" if stage else ""

    if output_path is not None:
        gen_dir = Path(output_path) / "generation_tests"
        gen_dir.mkdir(parents=True, exist_ok=True)
        _save_generation_txt(
            fixed_samples,
            gen_dir / f"{prefix}fixed_prompts.txt",
            title=f"Fixed Prompts Generation Test{stage_suffix}",
            label_key="category",
        )
        if ds_samples:
            _save_generation_txt(
                ds_samples,
                gen_dir / f"{prefix}eval_dataset.txt",
                title=f"Eval Dataset Generation Test{stage_suffix}",
                label_key="index",
            )

    if wandb_run is not None:
        wandb_logs = {
            f"generation_tests/{prefix}fixed_prompts": wandb.Table(
                columns=["category", "prompt", "completion"],
                data=[
                    [s["category"], s["prompt"], s["completion"]]
                    for s in fixed_samples
                ],
            )
        }
        if ds_samples:
            wandb_logs[f"generation_tests/{prefix}eval_dataset"] = wandb.Table(
                columns=["index", "column", "prompt", "completion"],
                data=[
                    [s["index"], s["column"], s["prompt"], s["completion"]]
                    for s in ds_samples
                ],
            )
        wandb_run.log(wandb_logs)

    return {
        "fixed_prompts": fixed_samples,
        "eval_dataset": ds_samples,
    }


def _save_generation_txt(samples, filepath, title, label_key):
    """Write generated prompt/completion samples to a readable .txt file."""
    lines = [f"=== {title} ===\n"]
    for sample in samples:
        lines.append(f"[{sample[label_key]}]")
        lines.append(f"Prompt:\n{sample['prompt']}\n")
        lines.append(f"Completion:\n{sample['completion']}")
        lines.append("-" * 80 + "\n")

    filepath.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved generation test to: {filepath}")
