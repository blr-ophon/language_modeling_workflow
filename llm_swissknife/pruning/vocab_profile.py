import copy
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import wandb
from transformers import AutoConfig, AutoTokenizer

from llm_swissknife.pruning.vocab_trim import align_vocab_size
from tokenizer_extension.benchmarking import find_unreachable_tokens_tokenization
from tokenizer_extension.pruning import LeafFrequencyPruner, PretrainedPruner


def _get_embedding_dim_and_tie(model_path):
    """Read hidden_size and tie_word_embeddings from model config without loading weights."""
    try:
        model_cfg = AutoConfig.from_pretrained(model_path)
    except Exception:
        return None, True

    text_cfg = getattr(model_cfg, "text_config", None)
    hidden_size = getattr(model_cfg, "hidden_size", None)
    if hidden_size is None and text_cfg is not None:
        hidden_size = getattr(text_cfg, "hidden_size", None)

    tie = getattr(model_cfg, "tie_word_embeddings", None)
    if tie is None and text_cfg is not None:
        tie = getattr(text_cfg, "tie_word_embeddings", True)
    if tie is None:
        tie = True

    return hidden_size, bool(tie)


def _build_vocab_sweep(base_vocab_size, min_vocab_size, step, max_vocab_size=None):
    """Build descending candidate vocab sizes starting at base_vocab_size down to min_vocab_size."""
    if step <= 0:
        raise ValueError(f"vocab_size_steps must be positive, got {step}.")

    min_aligned = align_vocab_size(min_vocab_size)
    if min_aligned >= base_vocab_size:
        return [base_vocab_size]

    sizes = [base_vocab_size]
    if max_vocab_size is not None and max_vocab_size < base_vocab_size:
        current = align_vocab_size(max_vocab_size)
    else:
        # Start from the highest multiple of 256 strictly below base_vocab_size
        current = ((base_vocab_size - 1) // 256) * 256
        # Step down by `step` from base if base is already close
        if base_vocab_size - current < step // 2:
            current = align_vocab_size(max(min_aligned, current - step))

    while current >= min_aligned:
        if current < base_vocab_size and current not in sizes:
            sizes.append(current)
        next_val = current - step
        if next_val < min_aligned:
            break
        current = align_vocab_size(next_val)
        if current >= sizes[-1]:
            break

    if min_aligned not in sizes:
        sizes.append(min_aligned)

    return sizes


def _measure_tokenizer(tokenizer, eval_docs):
    total_tokens = 0
    for doc in eval_docs:
        total_tokens += len(tokenizer.encode(doc, add_special_tokens=False))
    return total_tokens


def _save_vocab_profile_outputs(results_df, output_path=None, wandb_run=None):
    if results_df.empty:
        return

    metric_cols = [col for col in results_df.columns if col != "vocab_size"]

    if output_path is not None:
        output_dir = Path(output_path) / "prune_profile"
        output_dir.mkdir(parents=True, exist_ok=True)

        csv_path = output_dir / "vocab_trim_profiling_results.csv"
        results_df.to_csv(csv_path, index=False)
        print(f"Saved vocab profiling CSV to: {csv_path}")

        table_path = output_dir / "vocab_trim_results_table.txt"
        table_path.write_text(results_df.to_string(index=False) + "\n", encoding="utf-8")
        print(f"Saved vocab profiling table to: {table_path}")

        for metric_col in metric_cols:
            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.plot(results_df["vocab_size"], results_df[metric_col], marker="o")
            ax.set_xlabel("Vocab Size")
            ax.set_ylabel(metric_col)
            ax.set_title(f"{metric_col} vs. Vocab Size")
            ax.invert_xaxis()
            ax.grid(True, linestyle="--", alpha=0.5)
            fig.tight_layout()

            safe_name = metric_col.replace("/", "_").replace(" ", "_")
            plot_path = output_dir / f"vocab_trim_{safe_name}.png"
            fig.savefig(plot_path, dpi=150)
            plt.close(fig)
            print(f"Saved vocab profiling plot to: {plot_path}")

    if wandb_run is not None:
        results_table = wandb.Table(dataframe=results_df)
        plot_table = wandb.Table(dataframe=results_df)
        wandb_logs = {"vocab_trim/results_table": results_table}
        for metric_col in metric_cols:
            wandb_logs[f"vocab_trim/{metric_col}_line"] = wandb.plot.line(
                plot_table,
                x="vocab_size",
                y=metric_col,
                title=f"{metric_col} vs. Vocab Size",
            )
        wandb_run.log(wandb_logs)


def profile_vocab_trim(cfg, ds, eval_ds=None, output_path=None, wandb_run=None):
    """
    Sweep target vocab sizes using LeafFrequencyPruner and measure fertility,
    chars/token, token count increase %, and embedding parameter size.
    """
    model_path = cfg["model"]
    vocab_cfg = cfg["prune_profile"]["vocab_trim"]

    min_vocab_size = vocab_cfg["min_vocab_size"]
    vocab_size_steps = vocab_cfg["vocab_size_steps"]
    max_vocab_size = vocab_cfg.get("max_vocab_size")
    pruner_path = vocab_cfg.get("pruner_path")
    eval_samples = vocab_cfg.get("eval_samples", 500)

    base_tokenizer = AutoTokenizer.from_pretrained(model_path)
    base_vocab_size = len(base_tokenizer)

    if eval_ds is not None:
        train_docs = list(ds["text"]) if ds is not None else []
        eval_docs = list(eval_ds["text"])[:eval_samples]
    else:
        all_docs = list(ds["text"])
        n_eval = min(eval_samples, max(1, len(all_docs) // 5))
        eval_docs = all_docs[:n_eval]
        train_docs = all_docs[n_eval:] if len(all_docs) > n_eval else all_docs

    if pruner_path is not None:
        print(f"Loading precomputed pruner from: {pruner_path}")
        pruner = PretrainedPruner.load(pruner_path)
    else:
        print(f"Training LeafFrequencyPruner on {len(train_docs):,} docs...")
        pruner = LeafFrequencyPruner()
        pruner.train(base_tokenizer, train_docs)
        if output_path is not None:
            pruner_dir = Path(output_path) / "prune_profile"
            pruner_dir.mkdir(parents=True, exist_ok=True)
            pruner.save(pruner_dir / "leaf_freq.json")

    hidden_size, tie_word_embeddings = _get_embedding_dim_and_tie(model_path)
    emb_multiplier = 1 if tie_word_embeddings else 2

    total_words = sum(len(doc.split()) for doc in eval_docs)
    total_chars = sum(len(doc) for doc in eval_docs)
    sweep_sizes = _build_vocab_sweep(
        base_vocab_size=base_vocab_size,
        min_vocab_size=min_vocab_size,
        step=vocab_size_steps,
        max_vocab_size=max_vocab_size,
    )

    print(
        f"Profiling vocab_trim on {len(eval_docs):,} eval docs "
        f"({total_words:,} words, {total_chars:,} chars) across {len(sweep_sizes)} vocab sizes..."
    )

    rows = []
    base_total_tokens = None

    for target_size in sweep_sizes:
        tok = copy.deepcopy(base_tokenizer)
        n_remove = base_vocab_size - target_size
        if n_remove > 0:
            pruner.prune(tok, n_remove)

        actual_vocab_size = len(tok)
        n_unreachable = len(find_unreachable_tokens_tokenization(tok))
        total_tokens = _measure_tokenizer(tok, eval_docs)
        if base_total_tokens is None:
            base_total_tokens = total_tokens

        fertility = total_tokens / total_words if total_words > 0 else 0.0
        chars_per_token = total_chars / total_tokens if total_tokens > 0 else 0.0
        token_increase_pct = (
            (total_tokens / base_total_tokens - 1.0) * 100.0 if base_total_tokens > 0 else 0.0
        )

        row = {
            "vocab_size": actual_vocab_size,
            "unreachable_tokens": n_unreachable,
            "fertility": round(fertility, 4),
            "chars_per_token": round(chars_per_token, 4),
            "token_increase_pct": round(token_increase_pct, 2),
        }
        if hidden_size is not None:
            row["embedding_params_m"] = round(
                (actual_vocab_size * hidden_size * emb_multiplier) / 1e6, 2
            )
        rows.append(row)

    results_df = pd.DataFrame(rows)
    print("\n" + results_df.to_string(index=False) + "\n")

    _save_vocab_profile_outputs(results_df, output_path=output_path, wandb_run=wandb_run)
    return results_df
