import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
import copy
from llm_swissknife.pruning.common import build_pruning_dataloader

# TODO: Put inside class DepthPruner and pass a config to it.
# TODO: CRITICAL: Do not calculate similarities with padding tokens


def depth_prune(model, tokenizer, device, dataset,
                batch_size, max_length, prune_ratio=0.25,
                protected_edge_layers=1, max_removed_seq_length=3,
                removed_layers_ids=None, keep_original=False):
    """
    Dataset must be formatted with a 'text' collumn containing the entire prompt and answer
    """
    original_layer_types = getattr(model.config, "layer_types", None)

    if original_layer_types is not None:
        original_layer_types = original_layer_types.copy()

    if keep_original:
        # NOTE: This will keep the new model in the same device as original
        model = copy.deepcopy(model)


    if removed_layers_ids is None:
        dataloader = build_pruning_dataloader(
            dataset, tokenizer, batch_size=batch_size, max_length=max_length, shuffle=True
        )

        importance = calculate_layer_BI_importance(
            model, dataloader, device
        )
        _print_sorted_importance(importance)
    
        removed_layers_ids = select_layers_depth_pruning(
            model, importance, prune_ratio, protected_edge_layers, max_removed_seq_length
        )

    print(f"Removing layers: {removed_layers_ids}")
    pruned_model = remove_layers(model, removed_layers_ids)

    # Update config
    if original_layer_types is not None:
        kept_layer_indices = [
            i for i in range(len(original_layer_types))
            if i not in removed_layers_ids
        ]
        pruned_model.config.layer_types = [
            original_layer_types[i] for i in kept_layer_indices
        ]

    pruned_model.config.num_hidden_layers = len(pruned_model.model.layers)
    return pruned_model


def remove_layers(model, layers_to_remove):
    layers = model.model.layers
    remove_set = set(layers_to_remove)

    model.model.layers = torch.nn.ModuleList(
        layer for i, layer in enumerate(layers)
        if i not in remove_set
    )

    for new_idx, layer in enumerate(model.model.layers):
        if hasattr(layer, "layer_idx"):
            layer.layer_idx = new_idx
        if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "layer_idx"):
            layer.self_attn.layer_idx = new_idx
        if hasattr(layer, "linear_attn") and hasattr(layer.linear_attn, "layer_idx"):
            layer.linear_attn.layer_idx = new_idx

    return model


def select_layers_depth_pruning(
    model,
    importance_scores: dict[int, np.float64],
    ratio: float,
    protected_layers: int = 1,
    max_removed_seq_length: int | None = 1,
):
    """
    Select the least important transformer layers for depth pruning.

    Layers at the beginning and end of the model are protected.
    Optionally, limit the maximum number of consecutive layers removed.

    Args:
        model: Hugging Face model with model.model.layers.
        importance_scores: Mapping {layer_idx: importance_score}.
                          Lower scores indicate less important layers.
        ratio: Fraction of total layers to remove.
        protected_layers: Number of layers protected at each boundary.
        max_removed_seq_length: Maximum consecutive removed layers.
                                None disables sequence-length restriction.

    Returns:
        Set of layer indices selected for removal.
    """
    n_layers = len(model.model.layers)

    if not 0 <= ratio <= 1:
        raise ValueError("ratio must be between 0 and 1.")

    if not 0 <= protected_layers:
        raise ValueError("protected_layers must be non-negative.")

    if (
        max_removed_seq_length is not None
        and max_removed_seq_length < 1
    ):
        raise ValueError("max_removed_seq_length must be >= 1 or None.")

    if any(
        not isinstance(idx, (int, np.integer))
        or not 0 <= idx < n_layers
        for idx in importance_scores
    ):
        raise ValueError("Importance-score keys must be valid layer indices.")

    if any(
        not np.isfinite(score)
        for score in importance_scores.values()
    ):
        raise ValueError("Importance scores must be finite.")

    n_remove = int(round(ratio * n_layers))

    candidates = [
        idx for idx in importance_scores
        if protected_layers <= idx < n_layers - protected_layers
    ]

    candidates.sort(key=lambda idx: importance_scores[idx])

    removed = set()

    for idx in candidates:
        if len(removed) == n_remove:
            break

        if idx in removed:
            continue

        if max_removed_seq_length is not None:
            # Count consecutive removed layers immediately to the left.
            left = 0
            j = idx - 1

            while j in removed:
                left += 1
                j -= 1

            # Count consecutive removed layers immediately to the right.
            right = 0
            j = idx + 1

            while j in removed:
                right += 1
                j += 1

            if left + 1 + right > max_removed_seq_length:
                continue

        removed.add(idx)

    if len(removed) != n_remove:
        print(
            f"Warning: Requested {n_remove} removals, but only "
            f"{len(removed)} can be selected with the given "
            "scores and constraints."
        )

    return removed


################################################################################
# BI importance
# *) Shortened LLaMa
################################################################################


def calculate_layer_BI_importance(model, dataloader, device):
    # Setup hooks. The similarities are stored in layer_similarities at each pass
    hooks, layer_similarities, num_layers = _setup_layer_hooks_for_similarities(model)

    total_sim_sum = {i: 0.0 for i in range(num_layers)}
    total_valid_tokens = {i: 0 for i in range(num_layers)}

    try:
        with torch.inference_mode():
            model.eval()
            model.config.use_cache = False

            for batch_idx, batch in enumerate(tqdm(dataloader, desc="Processing batches")):
                # Send batch to device then to model
                inputs = {k: v.to(device) for k, v in batch.items()}

                model.model(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                )

                # Accumulate token-level similarity sum and count in FP32/FP64
                for layer_idx in range(num_layers):
                    if layer_idx not in layer_similarities:
                        raise RuntimeError(f"Layer {layer_idx} Hook failed.")

                    sim_sum, valid_count = _batch_similarity_sum_and_count(
                        layer_similarities[layer_idx],
                        inputs["attention_mask"],
                        is_first_batch=(batch_idx == 0),
                    )
                    total_sim_sum[layer_idx] += sim_sum
                    total_valid_tokens[layer_idx] += valid_count

                layer_similarities.clear()
    finally:
        for hook in hooks:
            hook.remove()

    final_scores = {}
    for layer_idx in range(num_layers):
        if total_valid_tokens[layer_idx] == 0:
            raise RuntimeError(f"Layer {layer_idx} not captured. Hook failed.")

        mean_similarity = total_sim_sum[layer_idx] / total_valid_tokens[layer_idx]
        final_scores[layer_idx] = 1.0 - mean_similarity

    return final_scores


def _batch_similarity_sum_and_count(similarities, attention_mask, is_first_batch=False):
    """
    Sums finite token cosine similarities ignoring padding tokens, returning (sum, count).
    """
    valid_mask = attention_mask.to(similarities.device).bool() & torch.isfinite(similarities)
    num_valid_tokens = int(valid_mask.sum().item())

    if num_valid_tokens == 0:
        if is_first_batch:
            print("Warning: layer contained no valid finite tokens in this batch.")
        return 0.0, 0

    sim_sum = similarities[valid_mask].double().sum().item()
    return sim_sum, num_valid_tokens


def _setup_layer_hooks_for_similarities(model):
    num_layers = len(model.model.layers)
    layer_similarities = {}
    hooks = []

    def create_hook(layer_idx):
        def hook(module, input, output):
            input_tensor = input[0] if isinstance(input, tuple) else input
            output_tensor = output[0] if isinstance(output, tuple) else output

            layer_similarities[layer_idx] = F.cosine_similarity(
                input_tensor.float(),
                output_tensor.float(),
                dim=-1,
            )

        return hook

    for i, layer in enumerate(model.model.layers):
        hooks.append(
            layer.register_forward_hook(create_hook(i))
        )

    return hooks, layer_similarities, num_layers


def _print_sorted_importance(importance_scores):
    sorted_importance = sorted(
        importance_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    for layer_idx, score in sorted_importance:
        print(f"Layer {layer_idx}: {score:.6f}")
