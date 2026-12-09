import copy
import numpy as np
import gc
from numbers import Real
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd
import wandb
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorWithPadding
from depth_pruning import calculate_layer_BI_importance, depth_prune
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

    benchmark_tasks = profile_cfg["benchmark_tasks"]

    # DEPTH PRUNING
    ###########################################################################

    depth_results_df = None
    depth_ratio_results_df = None
    if profile_cfg["depth_prune"] is True:
        depth_profiling_options = profile_cfg["depth_profiling_options"]
        bi_importance = None

        if "layer_bi_importance" in depth_profiling_options:
            bi_importance = _compute_layer_bi_importance(
                cpu_model, tokenizer, device, ds,
                batch_size=1,
                max_length=2048,
            )
            _save_bi_importance_plot(
                bi_importance,
                output_path=output_path,
                wandb_run=wandb_run,
            )

        if "single_layer_ablation" in depth_profiling_options:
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
                _reindex_layers(pruned_model)

                # Benchmark and save

                lm_eval_results = quick_benchmark(pruned_model, tokenizer,
                                                  benchmark_tasks)
                row = {"removed_layer": i}
                if bi_importance is not None:
                    row["bi_importance"] = float(bi_importance[i])
                row.update(_extract_important_metrics(lm_eval_results))
                layer_ablation_results.append(row)

                del pruned_model, model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            depth_results_df = _save_profiling_outputs(
                layer_ablation_results,
                x_col="removed_layer",
                x_label="Removed Layer",
                prefix="depth",
                integer_x=True,
                output_path=output_path,
                wandb_run=wandb_run,
                exclude_plot_cols={"bi_importance"},
            )

        if "prune_ratio" in depth_profiling_options:
            max_depth_prune_ratio = profile_cfg["max_depth_prune_ratio"]
            depth_prune_ratio_steps = profile_cfg["depth_prune_ratio_steps"]

            num_layers = len(cpu_model.model.layers)
            num_steps = int(np.floor(max_depth_prune_ratio / depth_prune_ratio_steps + 1e-9))
            values = [round(step * depth_prune_ratio_steps, 6) for step in range(num_steps + 1)]
            depth_ratio_results = []
            seen_removed_counts = set()

            for value in values:
                expected_removed = int(round(value * num_layers))
                if expected_removed in seen_removed_counts:
                    print(
                        f"Skipping depth prune ratio {value}: "
                        f"already profiled {expected_removed} removed layers."
                    )
                    continue

                model = copy.deepcopy(cpu_model).to(device)
                pruned_model = depth_prune(
                    model, tokenizer, device, ds,
                    batch_size=1,
                    max_length=2048,
                    prune_ratio=value,
                    protected_edge_layers=profile_cfg["protected_edge_layers"],
                    max_removed_seq_length=profile_cfg["max_removed_seq_length"],
                    keep_original=False
                )
                actual_removed = num_layers - len(pruned_model.model.layers)
                if actual_removed < expected_removed:
                    print(
                        f"Stopping depth prune_ratio profiling at {value}: "
                        f"requested {expected_removed} removed layers, but protection "
                        f"heuristics only allowed {actual_removed}."
                    )
                    del pruned_model, model
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    break

                seen_removed_counts.add(actual_removed)
                _reindex_layers(pruned_model)

                # Benchmark and save

                print(f"Benchmarking for depth prune ratio of: {value}")
                lm_eval_results = quick_benchmark(pruned_model, tokenizer,
                                                  benchmark_tasks)

                row = {"prune_ratio": value}
                row.update(_extract_important_metrics(lm_eval_results))
                depth_ratio_results.append(row)

                del pruned_model, model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            depth_ratio_results_df = _save_profiling_outputs(
                depth_ratio_results,
                x_col="prune_ratio",
                x_label="Depth Prune Ratio",
                prefix="depth_ratio",
                integer_x=False,
                output_path=output_path,
                wandb_run=wandb_run,
            )

    # WIDTH PRUNING
    ###########################################################################

    width_results_df = None
    if profile_cfg["width_prune"] is True:
        max_width_prune_ratio = profile_cfg["max_width_prune_ratio"]
        width_prune_ratio_steps = profile_cfg["width_prune_ratio_steps"]

        num_steps = int(np.floor(max_width_prune_ratio / width_prune_ratio_steps + 1e-9))
        values = [round(step * width_prune_ratio_steps, 6) for step in range(num_steps + 1)]
        width_prune_results = []

        for value in values:
            model = copy.deepcopy(cpu_model).to(device)
            pruned_model = width_prune(
                model, tokenizer, device, ds,
                batch_size=1,
                max_length=2048,
                prune_ratio=value,
                keep_original=False
            )

            # Benchmark and save
            
            print(f"Benchmarking for width prune ratio of: {value}")
            lm_eval_results = quick_benchmark(pruned_model, tokenizer,
                                              benchmark_tasks)

            row = {"prune_ratio": value}
            row.update(_extract_important_metrics(lm_eval_results))
            width_prune_results.append(row)

            del pruned_model, model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        width_results_df = _save_profiling_outputs(
            width_prune_results,
            x_col="prune_ratio",
            x_label="Width Prune Ratio",
            prefix="width",
            integer_x=False,
            output_path=output_path,
            wandb_run=wandb_run,
        )

    return {
        "depth": depth_results_df,
        "depth_ratio": depth_ratio_results_df,
        "width": width_results_df,
    }


def _reindex_layers(model):
    """Re-index layer_idx on remaining decoder layers and attention modules after depth pruning."""
    for new_idx, layer in enumerate(model.model.layers):
        if hasattr(layer, "layer_idx"):
            layer.layer_idx = new_idx
        if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "layer_idx"):
            layer.self_attn.layer_idx = new_idx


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


def _compute_layer_bi_importance(cpu_model, tokenizer, device, ds, batch_size=1, max_length=2048):
    """Compute per-layer BI importance once on the unpruned model."""
    def tokenize_example(example):
        return tokenizer(
            example["text"],
            truncation=True,
            max_length=max_length,
        )

    tokenized_ds = ds.map(
        tokenize_example,
        remove_columns=ds.column_names,
    )
    dataloader = DataLoader(
        tokenized_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=DataCollatorWithPadding(tokenizer=tokenizer),
    )

    model = copy.deepcopy(cpu_model).to(device)
    try:
        importance = calculate_layer_BI_importance(model, dataloader, device)
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return importance


def _save_bi_importance_plot(bi_importance, output_path=None, wandb_run=None):
    """Save a Layer vs. BI Importance plot (when output_path is set) and log to W&B."""
    if not bi_importance:
        return pd.DataFrame()

    bi_df = pd.DataFrame([
        {"layer": int(layer_idx), "bi_importance": float(score)}
        for layer_idx, score in sorted(bi_importance.items())
    ])

    if output_path is not None:
        output_dir = Path(output_path) / "prune_profile"
        output_dir.mkdir(parents=True, exist_ok=True)

        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(bi_df["layer"], bi_df["bi_importance"], marker="o")
        ax.set_xlabel("Layer")
        ax.set_ylabel("BI Importance")
        ax.set_title("BI Importance vs. Layer")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(True, linestyle="--", alpha=0.5)
        fig.tight_layout()

        plot_path = output_dir / "depth_bi_importance.png"
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        print(f"Saved BI importance plot to: {plot_path}")

    if wandb_run is not None:
        table = wandb.Table(dataframe=bi_df)
        wandb_run.log({
            "prune_profile/depth/bi_importance_table": table,
            "prune_profile/depth/bi_importance_line": wandb.plot.line(
                table,
                x="layer",
                y="bi_importance",
                title="BI Importance vs. Layer",
            ),
        })

    return bi_df


def _save_profiling_outputs(
    rows,
    x_col,
    x_label,
    prefix,
    integer_x=False,
    output_path=None,
    wandb_run=None,
    exclude_plot_cols=None,
):
    """Save profiling CSV/plots (when output_path is set) and log interactive plots to W&B."""
    if not rows:
        return pd.DataFrame()

    results_df = pd.DataFrame(rows)
    excluded = {x_col} | set(exclude_plot_cols or ())
    metric_columns = [col for col in results_df.columns if col not in excluded]

    if output_path is not None:
        output_dir = Path(output_path) / "prune_profile"
        output_dir.mkdir(parents=True, exist_ok=True)

        csv_path = output_dir / f"{prefix}_prune_profiling_results.csv"
        results_df.to_csv(csv_path, index=False)
        print(f"Saved profiling CSV to: {csv_path}")

        for metric_col in metric_columns:
            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.plot(results_df[x_col], results_df[metric_col], marker="o")
            ax.set_xlabel(x_label)
            ax.set_ylabel(metric_col)
            ax.set_title(f"{metric_col} vs. {x_label}")
            if integer_x:
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(True, linestyle="--", alpha=0.5)
            fig.tight_layout()

            safe_name = metric_col.replace("/", "_").replace(" ", "_")
            plot_path = output_dir / f"{prefix}_{safe_name}.png"
            fig.savefig(plot_path, dpi=150)
            plt.close(fig)
            print(f"Saved profiling plot to: {plot_path}")

    if wandb_run is not None:
        table = wandb.Table(dataframe=results_df)
        wandb_logs = {f"prune_profile/{prefix}/results_table": table}
        for metric_col in metric_columns:
            wandb_logs[f"prune_profile/{prefix}/{metric_col}_line"] = wandb.plot.line(
                table,
                x=x_col,
                y=metric_col,
                title=f"{metric_col} vs. {x_label}",
            )
        wandb_run.log(wandb_logs)

    return results_df
