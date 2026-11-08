import torch
import hashlib
import torch.nn.functional as F
from pathlib import Path
import pandas as pd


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


if __name__ == """__main__""":
    pass
