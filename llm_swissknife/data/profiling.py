import numpy as np
import matplotlib.pyplot as plt
import wandb
from pathlib import Path


def profile_sequence_lengths(
    dataset,
    tokenizer,
    text_column="text",
    messages_column="messages",
    max_lengths=(512, 1024, 2048, 4096),
    num_bins=60,
):
    """
    Measure tokenized sequence lengths and visualize their distribution.

    Supports:
      - Conversational datasets with a 'messages' column
      - Plain-text datasets with a 'text' column
    """

    tokenizer = getattr(tokenizer, "tokenizer", tokenizer)

    def get_length(example):
        if messages_column in example and example[messages_column] is not None:
            tokens = tokenizer.apply_chat_template(
                example[messages_column],
                tokenize=True,
                add_generation_prompt=False,
            )
        elif text_column in example:
            tokens = tokenizer(
                example[text_column],
                add_special_tokens=True,
                truncation=False,
            )["input_ids"]
        else:
            raise ValueError("No supported text column found.")

        return {"sequence_length": len(tokens)}

    # Tokenize without truncation
    lengths_dataset = dataset.map(
        get_length,
        desc="Measuring sequence lengths",
    )

    lengths = np.asarray(
        lengths_dataset["sequence_length"]
    )

    # Statistics
    print(f"Number of samples: {len(lengths):,}")
    print(f"Mean:               {lengths.mean():.1f}")
    print(f"Median:             {np.median(lengths):.1f}")
    print(f"Std:                {lengths.std():.1f}")
    print(f"Minimum:            {lengths.min():,}")
    print(f"Maximum:            {lengths.max():,}")

    print("\nPercentiles:")
    for p in [50, 75, 90, 95, 97, 99, 99.5, 100]:
        print(f"P{p:<5}: {np.percentile(lengths, p):.0f}")

    # Truncation analysis
    print("\nTruncation analysis:")
    total_tokens = lengths.sum()

    for limit in max_lengths:
        retained = np.minimum(lengths, limit).sum()
        discarded = total_tokens - retained
        truncated_samples = np.sum(lengths > limit)

        print(
            f"{limit:>5} tokens | "
            f"{truncated_samples / len(lengths):>6.2%} samples truncated | "
            f"{discarded / total_tokens:>6.2%} tokens discarded"
        )

    # Plot
    plt.figure(figsize=(12, 6))

    plt.hist(
        lengths,
        bins=num_bins,
        edgecolor="black",
        alpha=0.75,
    )

    for limit in max_lengths:
        plt.axvline(
            limit,
            linestyle="--",
            label=f"max_length = {limit}",
        )

    plt.xlabel("Sequence length (tokens)")
    plt.ylabel("Number of samples")
    plt.title("Dataset Sequence Length Distribution")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    return plt, lengths_dataset, lengths


def log_seq_length_histogram(
    lengths,
    plt,
    output_path=None,
    wandb_run=None,
):

    if wandb_run:
        seq_table = wandb.Table(
            data=[[int(length)] for length in lengths],
            columns=["sequence_length"],
        )

        wandb_run.log({
            "dataset/sequence_length_histogram": wandb.plot.histogram(
                seq_table,
                "sequence_length",
                title="Dataset Sequence Length Distribution",
            ),
            "dataset/sequence_length_distribution": wandb.Image(
                plt.gcf()
            ),
        })

    if output_path:
        output_path = Path(output_path)
        log_dir = output_path / "log"
        log_dir.mkdir(parents=True, exist_ok=True)

        plt.savefig(
            log_dir / "sequence_length_histogram",
            dpi=300,
            bbox_inches="tight",
        )
