import torch
import time
import gc
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm import SamplingParams
from lm_eval.models.huggingface import HFLM
from lm_eval.models.vllm_causallms import VLLM
import lm_eval
from tabulate import tabulate
from numbers import Real
import wandb
from utils import save_benchmark_csv


# TODO: max_model_lan and gpu_memory_utilization to config.yml


def full_evaluate(cfg, device, output_path=None, wandb_run=None):

    model_path = cfg["model"]
    benchmark_cfg = cfg["benchmark"]
    use_vllm = benchmark_cfg["use_vllm"]
    benchmark_tasks = benchmark_cfg["tasks"]

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if use_vllm:
        gpu_memory_utilization = benchmark_cfg["vllm_gpu_memory_utilization"]

        vllm_engine, lm_eval_results = run_benchmarks_vllm(
            model_path, tokenizer, benchmark_tasks,
            gpu_memory_utilization=gpu_memory_utilization
        )
        model = vllm_engine.model

    else:
        model, lm_eval_results = run_benchmarks(
            model_path, tokenizer, benchmark_tasks
        )

    speed_results = measure_inference_time(
        model, tokenizer, device, use_vllm=use_vllm,
        max_new_tokens=100,
    )

    if use_vllm:
        _unload_vllm_model(vllm_engine)

    output_results(lm_eval_results, speed_results,
                   output_path=output_path, wandb_run=wandb_run)

    return lm_eval_results, speed_results


def measure_inference_time(model, tokenizer, device, use_vllm=False, max_new_tokens=100):
    prompt = "The history of artificial intelligence began"
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # Warm up the model and synchronize GPU timing
    if use_vllm:
        _ = model.generate(
                [prompt],
                sampling_params=SamplingParams(
                    max_tokens=5,
                    temperature=0.0
                )
            )
    else:
        with torch.inference_mode():
            _ = model.generate(**inputs, max_new_tokens=5)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()

    if use_vllm:
        output = model.generate(
            [prompt],
            sampling_params=SamplingParams(
                max_tokens=max_new_tokens,
                temperature=0.0
            )
        )
        generated_tokens = len(output[0].outputs[0].token_ids)

    else:
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False
            )
        prompt_tokens = inputs["input_ids"].shape[1]
        generated_tokens = output.shape[1] - prompt_tokens

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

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


def run_benchmarks_vllm(model_path, tokenizer, benchmark_tasks,
                        batch_size="auto", max_model_len=2048,
                        gpu_memory_utilization=0.8):
    model_vllm = VLLM(
        pretrained=model_path,
        gpu_memory_utilization=gpu_memory_utilization,
        # Disables CUDA graphs. Faster startup, slower inference
        # enforce_eager=True,
        max_model_len=max_model_len,
    )

    lm_eval_results = lm_eval.simple_evaluate(
        model=model_vllm,
        tasks=benchmark_tasks,
        batch_size=batch_size
    )

    return model_vllm, lm_eval_results


def run_benchmarks(model_path, tokenizer, benchmark_tasks,
                   batch_size="auto", max_batch_size=4):

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto"
    )

    model.eval()

    # Wrap the existing model; do not reload it.
    eval_model = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        batch_size=batch_size,
        max_batch_size=max_batch_size,
    )

    lm_eval_results = lm_eval.simple_evaluate(
        model=eval_model,
        tasks=benchmark_tasks,
        num_fewshot=0,
    )

    return model, lm_eval_results


def output_results(lm_eval_results, speed_results,
                   output_path=None, wandb_run=None):
    rows = []
    wandb_metrics = {}
    benchmark_data = {}
    metric_names = []

    for task, metrics in lm_eval_results["results"].items():
        score_metrics = {
            key: value
            for key, value in metrics.items()
            if isinstance(value, Real)
            and not key.startswith("alias")
            and not key.endswith("_stderr")
            and not key.endswith("_stderr,none")
        }

        benchmark_data[task] = score_metrics

        for metric, value in score_metrics.items():
            if metric not in metric_names:
                metric_names.append(metric)

            rows.append([task, metric, f"{value:.4f}"])

        print(f"\nRaw metrics for {task}: {metrics}")

    print("\n=== Benchmark Scores ===")
    print(tabulate(
        rows,
        headers=["Benchmark", "Metric", "Score"],
        tablefmt="github",
    ))

    benchmark_table = (
        pd.DataFrame.from_dict(benchmark_data, orient="index")
        .rename_axis("benchmark")
        .reset_index()
    )

    # Save CSV
    benchmark_table.to_csv("benchmark_results.csv", index=False)

    latency = speed_results["latency_per_token_ms"]
    throughput = speed_results["tokens_per_second"]

    print("\n=== Inference Speed ===")
    print(f"Latency per token: {latency:.2f} ms")
    print(f"Throughput: {throughput:.2f} tokens/s")

    if wandb_run:
        wandb_metrics = {
            "inference/latency_per_token_ms": latency,
            "inference/tokens_per_second": throughput,
        }

        wandb_run.log(wandb_metrics)
        wandb_run.log({
            "benchmark/results_table": wandb.Table(
                dataframe=benchmark_table
            )
        })

    if output_path is not None:
        save_benchmark_csv(benchmark_table, output_path)


def _unload_vllm_model(vllm_engine):
    if vllm_engine is None:
        return

    if hasattr(vllm_engine.model, "shutdown"):
        vllm_engine.model.shutdown()

    del vllm_engine
    gc.collect()
    torch.cuda.empty_cache()
