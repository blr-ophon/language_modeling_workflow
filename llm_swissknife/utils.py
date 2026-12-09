import hashlib
from pathlib import Path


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
