import copy
import gc
from numbers import Real
from pathlib import Path

import lm_eval
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import wandb
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager
from matplotlib.ticker import MaxNLocator
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_swissknife.pruning.common import build_pruning_dataloader
from llm_swissknife.pruning.depth import calculate_layer_BI_importance, depth_prune
from llm_swissknife.pruning.depth_block import (
    ZeroBlock,
    block_prune,
    calculate_block_BI_importance,
)
from llm_swissknife.pruning.vocab_profile import profile_vocab_trim
from llm_swissknife.pruning.width import width_prune

VALID_DEPTH_BLOCK_TYPES = ("layer", "attn", "mlp")


class PruneProfiler:
    """Profiles depth and width pruning impact across tasks, ratios, and layers."""

    def __init__(self, cfg, device, ds, output_path=None, wandb_run=None):
        self.cfg = cfg
        self.profile_cfg = cfg["prune_profile"]
        self.depth_cfg = self.profile_cfg["depth_prune"]
        self.width_cfg = self.profile_cfg["width_prune"]
        self.vocab_cfg = self.profile_cfg.get("vocab_trim", {"enabled": False})
        self.model_path = cfg["model"]
        self.device = device
        self.ds = ds
        self.output_path = Path(output_path) if output_path is not None else None
        self.wandb_run = wandb_run
        self.benchmark_tasks = self.profile_cfg["benchmark_tasks"]
        self.task_manager = TaskManager(include_path="tasks") if Path("tasks").exists() else None

        needs_model = (
            self.depth_cfg["enabled"] is True or self.width_cfg["enabled"] is True
        )
        if needs_model:
            self.cpu_model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                dtype=torch.bfloat16,
                device_map="cpu",
            )
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
        else:
            self.cpu_model = None
            self.tokenizer = None

    def run(self):
        """Execute all profiling modes enabled in cfg['prune_profile']."""
        bi_df = None
        depth_results_df = None
        depth_ratio_results_df = None
        width_results_df = None
        vocab_results_df = None

        if self.depth_cfg["enabled"] is True:
            block_type = self._get_depth_block_type()
            depth_options = self.depth_cfg["profiling_type"]
            bi_importance = None

            if "layer_bi_importance" in depth_options:
                bi_importance, bi_df = self.profile_bi_importance(block_type=block_type)

            if "single_layer_ablation" in depth_options:
                depth_results_df = self.profile_single_layer_ablation(
                    bi_importance=bi_importance,
                    block_type=block_type,
                )

            if "prune_ratio" in depth_options:
                depth_ratio_results_df = self.profile_depth_ratios(block_type=block_type)

        if self.width_cfg["enabled"] is True:
            width_results_df = self.profile_width_ratios()

        if self.vocab_cfg.get("enabled") is True:
            vocab_results_df = profile_vocab_trim(
                cfg=self.cfg,
                ds=self.ds,
                output_path=self.output_path,
                wandb_run=self.wandb_run,
            )

        return {
            "bi_importance": bi_df,
            "depth": depth_results_df,
            "depth_ratio": depth_ratio_results_df,
            "width": width_results_df,
            "vocab_trim": vocab_results_df,
        }

    def profile_bi_importance(self, batch_size=1, max_length=2048, block_type=None):
        """Compute per-layer or per-block BI importance once on the unpruned model and plot it."""
        block_type = self._get_depth_block_type(block_type)
        dataloader = build_pruning_dataloader(
            self.ds,
            self.tokenizer,
            batch_size=batch_size,
            max_length=max_length,
            shuffle=False,
        )

        model = self._clone_model_to_device()
        try:
            if block_type == "layer":
                bi_importance = calculate_layer_BI_importance(model, dataloader, self.device)
            else:
                bi_importance = calculate_block_BI_importance(
                    model, dataloader, self.device, block_type=block_type
                )
        finally:
            self._release_device_memory(model)

        bi_df = _save_bi_importance_plot(
            bi_importance,
            prefix=self._depth_prefix(block_type),
            title=self._bi_plot_title(block_type),
            output_path=self.output_path,
            wandb_run=self.wandb_run,
        )
        return bi_importance, bi_df

    def profile_single_layer_ablation(
        self, bi_importance=None, batch_size=1, max_length=2048, block_type=None
    ):
        """Remove one layer or block at a time and benchmark each ablated model."""
        block_type = self._get_depth_block_type(block_type)
        layer_ablation_results = []
        num_layers = len(self.cpu_model.model.layers)

        for layer_idx in range(num_layers):
            model = self._clone_model_to_device()
            pruned_model = None
            try:
                if block_type == "layer":
                    pruned_model = depth_prune(
                        model,
                        self.tokenizer,
                        self.device,
                        self.ds,
                        batch_size=batch_size,
                        max_length=max_length,
                        removed_layers_ids=[layer_idx],
                        keep_original=False,
                    )
                else:
                    pruned_model = block_prune(
                        model,
                        self.tokenizer,
                        self.device,
                        self.ds,
                        batch_size=batch_size,
                        max_length=max_length,
                        block_type=block_type,
                        removed_layer_ids=[layer_idx],
                        keep_original=False,
                    )
                lm_eval_results = self.quick_benchmark(pruned_model)
                row = {"removed_layer": layer_idx}
                if bi_importance is not None:
                    row["bi_importance"] = float(bi_importance[layer_idx])
                row.update(_extract_important_metrics(lm_eval_results))
                layer_ablation_results.append(row)
            finally:
                self._release_device_memory(pruned_model, model)

        return _save_profiling_outputs(
            layer_ablation_results,
            x_col="removed_layer",
            x_label=self._ablation_x_label(block_type),
            prefix=self._depth_prefix(block_type),
            integer_x=True,
            output_path=self.output_path,
            wandb_run=self.wandb_run,
            exclude_plot_cols={"bi_importance"},
        )

    def profile_depth_ratios(self, batch_size=1, max_length=2048, block_type=None):
        """Sweep depth prune ratios and benchmark until protection heuristics cap removal."""
        block_type = self._get_depth_block_type(block_type)
        values = self._build_ratio_steps(
            self.depth_cfg["max_prune_ratio"],
            self.depth_cfg["prune_ratio_steps"],
        )
        num_layers = len(self.cpu_model.model.layers)
        depth_ratio_results = []
        seen_removed_counts = set()
        unit_plural = "layers" if block_type == "layer" else f"{block_type} blocks"

        for value in values:
            expected_removed = int(round(value * num_layers))
            if expected_removed in seen_removed_counts:
                print(
                    f"Skipping depth ({block_type}) prune ratio {value}: "
                    f"already profiled {expected_removed} removed {unit_plural}."
                )
                continue

            model = self._clone_model_to_device()
            pruned_model = None
            stopped_by_heuristics = False
            try:
                if block_type == "layer":
                    pruned_model = depth_prune(
                        model,
                        self.tokenizer,
                        self.device,
                        self.ds,
                        batch_size=batch_size,
                        max_length=max_length,
                        prune_ratio=value,
                        protected_edge_layers=self.depth_cfg["protected_edge_layers"],
                        max_removed_seq_length=self.depth_cfg["max_removed_seq_length"],
                        keep_original=False,
                    )
                    actual_removed = num_layers - len(pruned_model.model.layers)
                else:
                    pruned_model = block_prune(
                        model,
                        self.tokenizer,
                        self.device,
                        self.ds,
                        batch_size=batch_size,
                        max_length=max_length,
                        block_type=block_type,
                        prune_ratio=value,
                        protected_edge_layers=self.depth_cfg["protected_edge_layers"],
                        max_removed_seq_length=self.depth_cfg["max_removed_seq_length"],
                        keep_original=False,
                    )
                    actual_removed = self._count_removed_blocks(
                        pruned_model, block_type, original_num_layers=num_layers
                    )

                if actual_removed < expected_removed:
                    print(
                        f"Stopping depth ({block_type}) prune_ratio profiling at {value}: "
                        f"requested {expected_removed} removed {unit_plural}, but protection "
                        f"heuristics only allowed {actual_removed}."
                    )
                    stopped_by_heuristics = True
                else:
                    seen_removed_counts.add(actual_removed)
                    print(f"Benchmarking for depth ({block_type}) prune ratio of: {value}")
                    lm_eval_results = self.quick_benchmark(pruned_model)
                    row = {"prune_ratio": value}
                    row.update(_extract_important_metrics(lm_eval_results))
                    depth_ratio_results.append(row)
            finally:
                self._release_device_memory(pruned_model, model)

            if stopped_by_heuristics:
                break

        return _save_profiling_outputs(
            depth_ratio_results,
            x_col="prune_ratio",
            x_label=self._ratio_x_label(block_type),
            prefix=f"{self._depth_prefix(block_type)}_ratio",
            integer_x=False,
            output_path=self.output_path,
            wandb_run=self.wandb_run,
        )

    def profile_width_ratios(self, batch_size=1, max_length=2048):
        """Sweep width prune ratios and benchmark each pruned model."""
        values = self._build_ratio_steps(
            self.width_cfg["max_prune_ratio"],
            self.width_cfg["prune_ratio_steps"],
        )
        width_prune_results = []

        for value in values:
            model = self._clone_model_to_device()
            pruned_model = None
            try:
                pruned_model = width_prune(
                    model,
                    self.tokenizer,
                    self.device,
                    self.ds,
                    batch_size=batch_size,
                    max_length=max_length,
                    prune_ratio=value,
                    keep_original=False,
                )
                print(f"Benchmarking for width prune ratio of: {value}")
                lm_eval_results = self.quick_benchmark(pruned_model)
                row = {"prune_ratio": value}
                row.update(_extract_important_metrics(lm_eval_results))
                width_prune_results.append(row)
            finally:
                self._release_device_memory(pruned_model, model)

        return _save_profiling_outputs(
            width_prune_results,
            x_col="prune_ratio",
            x_label="Width Prune Ratio",
            prefix="width",
            integer_x=False,
            output_path=self.output_path,
            wandb_run=self.wandb_run,
        )

    def quick_benchmark(self, model, batch_size="auto", max_batch_size=2, max_length=2048):
        model.eval()
        eval_model = HFLM(
            pretrained=model,
            tokenizer=self.tokenizer,
            max_length=max_length,
            batch_size=batch_size,
            max_batch_size=max_batch_size,
        )
        return lm_eval.simple_evaluate(
            model=eval_model,
            tasks=self.benchmark_tasks,
            num_fewshot=0,
            task_manager=self.task_manager,
        )

    def _get_depth_block_type(self, block_type=None):
        resolved = self.depth_cfg["block_type"] if block_type is None else block_type
        if resolved not in VALID_DEPTH_BLOCK_TYPES:
            raise ValueError(
                f"Unsupported depth_prune.block_type '{resolved}'. "
                f"Expected one of {VALID_DEPTH_BLOCK_TYPES}."
            )
        return resolved

    @staticmethod
    def _depth_prefix(block_type):
        return "depth" if block_type == "layer" else f"depth_{block_type}"

    @staticmethod
    def _bi_plot_title(block_type):
        if block_type == "layer":
            return "BI Importance vs. Layer"
        label = "Attention Block" if block_type == "attn" else "MLP Block"
        return f"{label} BI Importance vs. Layer"

    @staticmethod
    def _ablation_x_label(block_type):
        if block_type == "layer":
            return "Removed Layer"
        label = "Attention Block" if block_type == "attn" else "MLP Block"
        return f"Removed {label} (Layer)"

    @staticmethod
    def _ratio_x_label(block_type):
        if block_type == "layer":
            return "Depth Prune Ratio"
        return f"Depth ({block_type}) Prune Ratio"

    @staticmethod
    def _count_removed_blocks(model, block_type, original_num_layers=None):
        if block_type == "attn":
            zero_blocks = sum(
                1
                for layer in model.model.layers
                if isinstance(getattr(layer, "self_attn", None), ZeroBlock)
                or isinstance(getattr(layer, "linear_attn", None), ZeroBlock)
            )
        else:
            zero_blocks = sum(
                1 for layer in model.model.layers if isinstance(getattr(layer, "mlp", None), ZeroBlock)
            )
        dropped_empty_layers = (
            original_num_layers - len(model.model.layers)
            if original_num_layers is not None
            else 0
        )
        return zero_blocks + dropped_empty_layers

    def _clone_model_to_device(self):
        return copy.deepcopy(self.cpu_model).to(self.device)

    @staticmethod
    def _release_device_memory(*objects):
        for obj in objects:
            del obj
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @staticmethod
    def _build_ratio_steps(max_ratio, step):
        num_steps = int(np.floor(max_ratio / step + 1e-9))
        return [round(idx * step, 6) for idx in range(num_steps + 1)]


def prune_profile(cfg, device, ds, output_path=None, wandb_run=None):
    """Run pruning profiling using PruneProfiler."""
    profiler = PruneProfiler(
        cfg=cfg,
        device=device,
        ds=ds,
        output_path=output_path,
        wandb_run=wandb_run,
    )
    return profiler.run()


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


def _save_bi_importance_plot(
    bi_importance,
    prefix="depth",
    title="BI Importance vs. Layer",
    output_path=None,
    wandb_run=None,
):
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
        ax.set_title(title)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(True, linestyle="--", alpha=0.5)
        fig.tight_layout()

        plot_path = output_dir / f"{prefix}_bi_importance.png"
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        print(f"Saved BI importance plot to: {plot_path}")

    if wandb_run is not None:
        table = wandb.Table(dataframe=bi_df)
        wandb_run.log({
            f"prune_profile/{prefix}/bi_importance_table": table,
            f"prune_profile/{prefix}/bi_importance_line": wandb.plot.line(
                table,
                x="layer",
                y="bi_importance",
                title=title,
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
