import torch
import hashlib
import torch.nn.functional as F
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import wandb

# TODO: reorganizer functions to proper places


def generate_text(model, tokenizer, device, prompt , max_new_tokens):
    inputs = tokenizer(prompt, return_tensors='pt').to(device)
    with torch.no_grad():
        outputs = model.generate(
            inputs['input_ids'],
            attention_mask=inputs['attention_mask'],
            max_new_tokens=max_new_tokens,
            num_return_sequences=1,
            pad_token_id=tokenizer.pad_token_id,
            do_sample=False,
            num_beams=3,
            no_repeat_ngram_size=2
        )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


def calculate_cosine_importance(input_tensor, output_tensor, attention_mask, layer_idx, is_first_batch=False):
    if input_tensor.numel() == 0 or output_tensor.numel() == 0:
        return 0.0

    similarities = F.cosine_similarity(
        input_tensor, output_tensor, dim=-1
    )

    attention_mask = attention_mask.to(similarities.device)
    valid_similarities = similarities * attention_mask
    num_valid_tokens = attention_mask.sum()

    if num_valid_tokens == 0:
        if is_first_batch:
            print(f"Warning: layer {layer_idx} contained only padding tokens in this batch.")
            return 0.0

    mean_similarity = valid_similarities.sum() / num_valid_tokens

    if not torch.isfinite(mean_similarity):
        if is_first_batch:
            print(f"Warning: layer {layer_idx} generated non-finite similarity values.")
        return 0.0

    return 1.0 - mean_similarity.item()


def print_sorted_importance(importance_scores):
    sorted_importance = sorted(
        importance_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    for layer_idx, score in sorted_importance:
        print(f"Layer {layer_idx}: {score:.6f}")


def get_num_parameters(model):
    return sum(p.numel() for p in model.parameters())


def save_output(model, tokenizer, local_dir):
    # Save model and configuration locally
    model.save_pretrained(local_dir, safe_serialization=True)

    if tokenizer is not None:
        tokenizer.save_pretrained(local_dir)

    print(f"Model saved locally to: {local_dir}")


def push_output_to_hub(model, tokenizer, repo_id, private=True):
    # Push to Hugging Face Hub if a repository is specified
    if repo_id is not None:
        model.push_to_hub(repo_id, private=private)

        if tokenizer is not None:
            tokenizer.push_to_hub(repo_id, private=private)

        print(f"Model pushed to Hugging Face Hub: {repo_id}")


def create_output_folder(path, overwrite=False):
    path = Path(path)

    if overwrite:
        path.mkdir(parents=True, exist_ok=True)
    else:
        if path.exists():
            parent = path.parent
            name = path.name
            counter = 1

            while True:
                new_path = parent / f"{name}_{counter:02d}"
                if not new_path.exists():
                    path = new_path
                    break
                counter += 1

        path.mkdir(parents=True)

    return path


def save_benchmark_csv(benchmark_data, output_dir):
    filepath = output_dir / "benchmark_results.csv"
    benchmark_data.to_csv(filepath, index=False)

    print(f"\nBenchmark results saved to: {filepath}")

    return filepath


def print_model_info(model_info):
    print("\n========== MODEL INFORMATION ==========")

    for filename, info in model_info["files"].items():
        print(f"\nFile: {filename}")
        print(f"  Size: {info['size_mb']:,.3f} MB")
        print(f"  Size: {info['size_bytes']:,} bytes")
        print(f"  SHA-256: {info['checksum']}")

    print("\n-------------- TOTAL ------------------")
    print(f"Total model size: {model_info['total_size_mb']:,.3f} MB")
    print(f"Total model size: {model_info['total_size_bytes']:,} bytes")
    print(f"SHA-256: {model_info['checksum']}")
    print("========================================\n")


def get_model_info(model_dir):
    model_dir = Path(model_dir)

    weight_files = (
        list(model_dir.glob("*.safetensors")) +
        list(model_dir.glob("*.bin")) +
        list(model_dir.glob("*.pth"))
    )

    if not weight_files:
        raise FileNotFoundError(f"No model weight files found in {model_dir}")

    result = {
        "files": {},
        "total_size_mb": 0,
        "total_size_bytes": 0,
        "checksum": None
    }

    total_hash = hashlib.sha256()

    for file_path in sorted(weight_files):
        file_hash = hashlib.sha256()
        file_size = 0

        with open(file_path, "rb") as f:
            while chunk := f.read(1024 * 1024):
                file_size += len(chunk)
                file_hash.update(chunk)
                total_hash.update(chunk)

        result["files"][file_path.name] = {
            "size_mb": round(file_size / (1024 ** 2), 3),
            "size_bytes": file_size,
            "checksum": file_hash.hexdigest()
        }

        result["total_size_bytes"] += file_size

    result["total_size_mb"] = round(
        result["total_size_bytes"] / (1024 ** 2), 3
    )
    result["checksum"] = total_hash.hexdigest()

    return result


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


if __name__ == """__main__""":
    pass
