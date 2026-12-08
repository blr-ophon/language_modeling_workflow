import copy
import gc
from numbers import Real
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd
import wandb
from transformers import AutoModelForCausalLM, AutoTokenizer
from depth_pruning import depth_prune
from width_pruning import width_prune
import lm_eval
from lm_eval.models.huggingface import HFLM
import torch


def prune_profile(cfg, device, ds, output_path=None, wandb_run=None):
    model_path = cfg["model"]
    # prune_cfg = cfg["prune"]
    profile_cfg = cfg["prune_profile"]

    cpu_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="cpu",
    )

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    benchmark_tasks = profile_cfg["tasks"]

    # DEPTH PRUNING
    ###########################################################################

    layer_ablation_results = []
    num_layers = len(cpu_model.model.layers)
    for i in range(num_layers):
        model = copy.deepcopy(cpu_model).to(device)
        pruned_model = depth_prune(
            model, tokenizer, device, ds,
            batch_size=1,
            max_length=2048,
            removed_layers_ids=[i],
            keep_original=False
        )
        for new_idx, layer in enumerate(pruned_model.model.layers):
            if hasattr(layer, "layer_idx"):
                layer.layer_idx = new_idx
            if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "layer_idx"):
                layer.self_attn.layer_idx = new_idx

        # Benchmark and save

        lm_eval_results = quick_benchmark(pruned_model, tokenizer,
                                          benchmark_tasks)
        row = {"removed_layer": i}
        row.update(_extract_important_metrics(lm_eval_results))
        layer_ablation_results.append(row)

        del pruned_model, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    results_df = _save_profiling_outputs(
        layer_ablation_results,
        output_path=output_path,
        wandb_run=wandb_run,
    )

    # WIDTH PRUNING
    ###########################################################################

    return results_df


def quick_benchmark(model, tokenizer, benchmark_tasks, batch_size="auto", max_batch_size=2, max_length=2048):
    model.eval()

    eval_model = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        max_length=max_length,
        batch_size=batch_size,
        max_batch_size=max_batch_size,
    )
    lm_eval_results = lm_eval.simple_evaluate(model=eval_model, tasks=benchmark_tasks, num_fewshot=0)
    return lm_eval_results


def _extract_important_metrics(lm_eval_results):
    """Extract numeric task scores from lm_eval results, excluding stderr and metadata."""
    extracted = {}
    for task, metrics in lm_eval_results.get("results", {}).items():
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

            metric_name = key[:-5] if key.endswith(",none") else key
            extracted[f"{task}/{metric_name}"] = float(value)

    return extracted


def _save_profiling_outputs(rows, output_path=None, wandb_run=None):
    """Save all ablation scores to a single CSV, generate line plots, and log to W&B."""
    if not rows:
        return pd.DataFrame()

    output_dir = Path(output_path) / "prune_profile" if output_path is not None else Path(".")
    output_dir.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame(rows)
    csv_path = output_dir / "prune_profiling_results.csv"
    results_df.to_csv(csv_path, index=False)
    print(f"Saved profiling CSV to: {csv_path}")

    metric_columns = [col for col in results_df.columns if col != "removed_layer"]
    for metric_col in metric_columns:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(results_df["removed_layer"], results_df[metric_col], marker="o")
        ax.set_xlabel("Removed Layer")
        ax.set_ylabel(metric_col)
        ax.set_title(f"{metric_col} vs. Removed Layer")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(True, linestyle="--", alpha=0.5)
        fig.tight_layout()

        safe_name = metric_col.replace("/", "_").replace(" ", "_")
        plot_path = output_dir / f"{safe_name}.png"
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        print(f"Saved profiling plot to: {plot_path}")

    if wandb_run is not None:
        table = wandb.Table(dataframe=results_df)
        wandb_logs = {"prune_profile/results_table": table}
        for metric_col in metric_columns:
            wandb_logs[f"prune_profile/{metric_col}_line"] = wandb.plot.line(
                table,
                x="removed_layer",
                y=metric_col,
                title=f"{metric_col} vs. Removed Layer",
            )
        wandb_run.log(wandb_logs)

    return results_df
