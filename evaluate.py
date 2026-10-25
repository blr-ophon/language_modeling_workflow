import torch
import time
from lm_eval.models.huggingface import HFLM
import lm_eval
from tabulate import tabulate


def measure_inference_time(model, tokenizer, prompt, max_new_tokens=100):
    inputs = tokenizer(prompt, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # Warm up the model and synchronize GPU timing
    with torch.inference_mode():
        _ = model.generate(**inputs, max_new_tokens=5)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    start = time.perf_counter()

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False
        )

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start
    prompt_tokens = inputs["input_ids"].shape[1]
    generated_tokens = output.shape[1] - prompt_tokens

    return {
        "total_time_s": elapsed,
        "generated_tokens": generated_tokens,
        "latency_per_token_ms": (
            elapsed / generated_tokens * 1000
            if generated_tokens else float("nan")
        ),
        "tokens_per_second": (
            generated_tokens / elapsed if elapsed else 0
        )
    }


def model_evaluate(model, tokenizer, benchmark_tasks):
    eval_model = HFLM(pretrained=model)

    results = lm_eval.simple_evaluate(
        model=eval_model,
        tasks=benchmark_tasks,
        num_fewshot=0
    )

    hf_model = eval_model.model
    hf_model.eval()

    speed = measure_inference_time(
        hf_model,
        tokenizer,
        prompt="The history of artificial intelligence began",
        max_new_tokens=100
    )

    rows = []

    for task, metrics in results["results"].items():
        # Include every computed metric, excluding metadata.
        score_metrics = {
            key: value
            for key, value in metrics.items()
            if isinstance(value, (int, float))
            and not key.startswith("alias")
            and not key.endswith("_stderr")
        }

        if score_metrics:
            for metric, value in score_metrics.items():
                rows.append([
                    task,
                    metric,
                    f"{value:.4f}"
                ])
        else:
            rows.append([task, "N/A", "N/A"])

        # Print the raw metrics to diagnose unexpected results.
        print(f"\nRaw metrics for {task}: {metrics}")

    print("\n=== Benchmark Scores ===")
    print(tabulate(
        rows,
        headers=["Benchmark", "Metric", "Score"],
        tablefmt="github"
    ))

    print("\n=== Inference Speed ===")
    print(f"Latency per token: {speed['latency_per_token_ms']:.2f} ms")
    print(f"Throughput: {speed['tokens_per_second']:.2f} tokens/s")

    return results, speed
