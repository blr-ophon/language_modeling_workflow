import torch
import torch.nn.functional as F
from pathlib import Path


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


def save_and_push_model(
    model,
    tokenizer=None,
    local_dir="./pruned_model",
    repo_id=None,
    private=True,
):
    """
    Save a pruned Hugging Face model locally and optionally push it to the Hub.

    Args:
        model: The pruned Hugging Face model.
        tokenizer: Optional tokenizer associated with the model.
        local_dir: Local directory to save the model.
        repo_id: Hugging Face repo ID, e.g. 'username/model-name'.
        private: Whether the Hub repository should be private.
    """
    local_dir = Path(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)

    # Save model and configuration locally
    model.save_pretrained(local_dir, safe_serialization=True)

    # Save tokenizer if provided
    if tokenizer is not None:
        tokenizer.save_pretrained(local_dir)

    print(f"Model saved locally to: {local_dir}")

    # Push to Hugging Face Hub if a repository is specified
    if repo_id is not None:
        model.push_to_hub(repo_id, private=private)

        if tokenizer is not None:
            tokenizer.push_to_hub(repo_id, private=private)

        print(f"Model pushed to Hugging Face Hub: {repo_id}")

if __name__ == """__main__""":
    pass
