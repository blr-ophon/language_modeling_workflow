import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import copy
from transformers import DataCollatorWithPadding
from utils import print_sorted_importance


def depth_prune(model, tokenizer, device, dataset, prune_ratio):
    """
    Dataset must be formatted with a 'text' collumn containing the entire prompt and answer
    """
    def tokenize_example(example):
        return tokenizer(
            example["text"],
            truncation=True,
            max_length=512,
        )

    dataset = dataset.map(
        tokenize_example,
        remove_columns=dataset.column_names,
    )
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    dataloader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True,
        collate_fn=collator,
    )

    # dataloader = DataLoader(ds, batch_size=8, shuffle=True)
    importance = calculate_layer_importance_cosine(
        model, dataloader, device)
    print_sorted_importance(importance)
    removed_layers = select_layers_depth_pruning(model, importance, prune_ratio, 0.1)
    print(f"Removing layers: {removed_layers}")
    pruned_model = remove_layers(model, removed_layers)
    return pruned_model


def remove_layers(model, layers_to_remove):
    model_copy = copy.deepcopy(model)

    layers = model_copy.model.layers
    remove_set = set(layers_to_remove)

    model_copy.model.layers = torch.nn.ModuleList(
        layer for i, layer in enumerate(layers)
        if i not in remove_set
    )

    return model_copy


def select_layers_depth_pruning(
    model,
    importance_scores: dict[int, np.float64],
    ratio: float,
    protected_ratio: float = 0.1,
):
    """
    Remove the least important non-consecutive transformer layers.

    Args:
        model: Hugging Face model with model.model.layers.
        importance_scores: Mapping {layer_idx: importance_score}.
                           Lower scores indicate less important layers.
        ratio: Fraction of total layers to remove.
        protected_ratio: Fraction protected at each boundary.

    Returns:
        A deep copy of the model with selected layers removed.
    """
    n_layers = len(model.model.layers)

    if not 0 <= ratio <= 1:
        raise ValueError("ratio must be between 0 and 1.")
    if not 0 <= protected_ratio < 0.5:
        raise ValueError("protected_ratio must be in [0, 0.5).")

    if any(
        not isinstance(idx, (int, np.integer)) or not 0 <= idx < n_layers
        for idx in importance_scores
    ):
        raise ValueError("Importance-score keys must be valid layer indices.")

    if any(not np.isfinite(score) for score in importance_scores.values()):
        raise ValueError("Importance scores must be finite.")

    n_remove = int(round(ratio * n_layers))
    n_protected = int(np.ceil(protected_ratio * n_layers))

    candidates = [
        idx for idx in importance_scores
        if n_protected <= idx < n_layers - n_protected
    ]
    candidates.sort(key=lambda idx: importance_scores[idx])

    removed = set()

    for idx in candidates:
        if len(removed) == n_remove:
            break

        if idx - 1 not in removed and idx + 1 not in removed:
            removed.add(idx)

    if len(removed) != n_remove:
        print(
            f"Warning: Requested {n_remove} removals, but only {len(removed)} "
            "can be selected with the given scores and constraints."
        )

    return removed


def calculate_layer_importance_cosine(model, dataloader, device):
    hooks, layer_inputs, layer_outputs, num_layers = setup_layer_hooks(model)
    layer_importance_scores = {i: [] for i in range(num_layers)}

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader, desc="Processing batches")):
            inputs = {k: v.to(device) for k,v in batch.items()} # Send inputs to device
            model(**inputs)

            for layer_idx in range(num_layers):
                if layer_idx not in layer_inputs or layer_idx not in layer_outputs:
                    raise RuntimeError(f"Layer {layer_idx} Hook failed.")

                block_importance = calculate_cosine_importance(
                    layer_inputs[layer_idx],
                    layer_outputs[layer_idx],
                    inputs["attention_mask"],
                    layer_idx,
                    is_first_batch=(batch_idx==0)
                )

                layer_importance_scores[layer_idx].append(block_importance)

            layer_inputs.clear()
            layer_outputs.clear()

    for hook in hooks:
        hook.remove()

    final_scores = {}
    for layer_idx, scores in layer_importance_scores.items():
        valid_scores = [s for s in scores if np.isfinite(s)]
        if not valid_scores:
            raise RuntimeError(f"Layer {layer_idx} not captured. Hook failed.")
        else:
            final_scores[layer_idx] = np.mean(valid_scores)

    return final_scores



def calculate_cosine_importance(input_tensor, output_tensor, attention_mask, layer_idx, is_first_batch=False):
    """
    Averaged cosine similarity of input and output tensor vectors. Ignores padding tokens.
    """
    if input_tensor.numel() == 0 or output_tensor.numel() == 0:
        return 0.0

    similarities = F.cosine_similarity(input_tensor, output_tensor, dim=-1)

    attention_mask = attention_mask.to(similarities.device)
    valid_similarities = similarities * attention_mask
    num_valid_tokens = attention_mask.sum()

    if num_valid_tokens == 0: #D
        if is_first_batch:
            print(f"Warning: layer {layer_idx} contained only padding tokens in this batch.")
        return 0.0

    mean_similarity = valid_similarities.sum() / num_valid_tokens

    if not torch.isfinite(mean_similarity):
        if is_first_batch:
            print(f"Warning: layer {layer_idx} generated non-finite similarity values.")
        return 0.0

    return 1.0 - mean_similarity.item()


def setup_layer_hooks(model):
    num_layers = len(model.model.layers)
    layer_inputs = {}
    layer_outputs = {}
    hooks = []

    def create_hook(layer_idx):
        def hook(module, input, output):
            input_tensor = input[0] if isinstance(input, tuple) else input
            layer_inputs[layer_idx] = input_tensor.detach()

            output_tensor = output[0] if isinstance(output, tuple) else output
            layer_outputs[layer_idx] = output_tensor.detach()

        return hook

    for i, layer in enumerate(model.model.layers):
        hooks.append(
            layer.register_forward_hook(create_hook(i))
        )

    return hooks, layer_inputs, layer_outputs, num_layers
