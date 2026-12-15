import torch
import time
import gc
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftConfig, PeftModel
from vllm import SamplingParams
from lm_eval.models.huggingface import HFLM
from lm_eval.models.vllm_causallms import VLLM
from lm_eval.tasks import TaskManager
import lm_eval
from tabulate import tabulate
from numbers import Real
import wandb
from pathlib import Path
import yaml


# TODO: max_model_len and gpu_memory_utilization to config.yml


def full_evaluate(cfg, device, output_path=None, wandb_run=None):

    model_path = cfg["model"]
    adapter_path = cfg["peft_adapter"]

    benchmark_cfg = cfg["benchmark"]
    use_vllm = benchmark_cfg["use_vllm"]
    benchmark_tasks = benchmark_cfg["tasks"]
    local_save_cfg = cfg["local_save"]
    if local_save_cfg["enabled"] and not local_save_cfg["overwrite"]:
        raise ValueError(
                "Invalid local save configuration for benchmarking: Set "
                "'overwrite' to true and specify the model path to append "
                "the result csv."
            )

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    task_manager = TaskManager(include_path="tasks") if Path("tasks").exists() else None

    if use_vllm:
        gpu_memory_utilization = benchmark_cfg["vllm_gpu_memory_utilization"]
        enforce_eager = benchmark_cfg.get("vllm_enforce_eager", True)
        enable_prefix_caching = benchmark_cfg.get("vllm_enable_prefix_caching", True)

        vllm_engine, lm_eval_results = run_benchmarks_vllm(
            model_path, tokenizer, benchmark_tasks,
            adapter_path,
            gpu_memory_utilization=gpu_memory_utilization,
            enforce_eager=enforce_eager,
            enable_prefix_caching=enable_prefix_caching,
            task_manager=task_manager,
        )
        model = vllm_engine.model

    else:
        model, lm_eval_results = run_benchmarks(
            model_path, tokenizer, benchmark_tasks,
            adapter_path,
            task_manager=task_manager,
        )

    speed_results = None
    if benchmark_cfg["measure_inference"] is True:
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


def run_benchmarks_vllm(model_path, tokenizer, benchmark_tasks, adapter_path=None,
                        batch_size="auto", max_model_len=2048, gpu_memory_utilization=0.8,
                        enforce_eager=True, enable_prefix_caching=True, task_manager=None):

    max_lora_rank = 16          # Dummy value
    if adapter_path is not None:
        config = PeftConfig.from_pretrained(adapter_path)
        max_lora_rank = config.r

    model_vllm = VLLM(
        pretrained=model_path,
        lora_local_path=adapter_path,
        max_lora_rank=max_lora_rank,
        dtype="bfloat16",
        gpu_memory_utilization=gpu_memory_utilization,
        # Disables CUDA graphs. Faster startup and avoids LoRA/hybrid-model CUDA graph faults
        enforce_eager=enforce_eager,
        enable_prefix_caching=enable_prefix_caching,
        max_model_len=max_model_len,
    )
    lm_eval_results = lm_eval.simple_evaluate(
        model=model_vllm,
        tasks=benchmark_tasks,
        batch_size=batch_size,
        task_manager=task_manager,
    )
    return model_vllm, lm_eval_results


def run_benchmarks(model_path, tokenizer, benchmark_tasks, adapter_path=None,
                   batch_size="auto", max_batch_size=4, task_manager=None):
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,      # without this a bf16 checkpoint loads as fp32: 2x memory
        device_map="auto",
    )
    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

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
        task_manager=task_manager,
    )
    return model, lm_eval_results


def output_results(lm_eval_results, speed_results,
                   output_path=None, wandb_run=None):
    rows = []
    wandb_metrics = {}
    benchmark_data = {}
    metric_names = []

    for task, metrics in lm_eval_results["results"].items():
        score_metrics = {}
        for key, value in metrics.items():
            if isinstance(value, bool) or not isinstance(value, Real):
                continue
            if (
                key.startswith("alias")
                or key.endswith("_stderr")
                or key.endswith("_stderr,none")
                or key in {"sample_len", "sample_len,none"}
            ):
                continue
            clean_key = key[:-5] if key.endswith(",none") else key
            score_metrics[clean_key] = float(value)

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

    if speed_results is not None:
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

    if wandb_run:
        long_rows = [
            [task, metric, float(value)]
            for task, metrics in benchmark_data.items()
            for metric, value in metrics.items()
        ]
        wandb_run.log({
            "benchmark/scores_table": wandb.Table(
                columns=["benchmark", "metric", "score"],
                data=long_rows,
            )
        })
        wandb_run.log(lm_eval_results["results"])

    if output_path is not None:
        save_benchmark_csv(benchmark_table, output_path)


def build_custom_ppl_task(ds, task_name):
    task_dir = Path("tasks") / task_name
    task_dir.mkdir(parents=True, exist_ok=True)

    # Save dataset in Parquet format
    ds.select_columns(["text"]).to_parquet(
        str(task_dir / "dataset.parquet")
    )

    # Save task configuration
    config = {
        "task": task_name,
        "dataset_path": "parquet",
        "dataset_kwargs": {
            "data_files": {
                "test": str((task_dir / "dataset.parquet").resolve())
            }
        },
        "test_split": "test",
        "output_type": "loglikelihood_rolling",
        "doc_to_text": "{{text}}",
        "doc_to_target": "{{text}}",
    }

    with open(task_dir / f"{task_name}.yaml", "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    print(f"Created task '{task_name}' with {len(ds)} documents.")


def load_custom_ppl_task(task_name):
    tm = TaskManager(include_path="tasks")
    tm.load([task_name])


def _unload_vllm_model(vllm_engine):
    if vllm_engine is None:
        return

    if hasattr(vllm_engine.model, "shutdown"):
        vllm_engine.model.shutdown()

    del vllm_engine
    gc.collect()
    torch.cuda.empty_cache()


def save_benchmark_csv(benchmark_data, output_dir):
    filepath = output_dir / "benchmark_results.csv"
    benchmark_data.to_csv(filepath, index=False)

    print(f"\nBenchmark results saved to: {filepath}")

    return filepath
