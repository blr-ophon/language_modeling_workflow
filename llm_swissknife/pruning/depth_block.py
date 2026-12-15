import copy
import inspect
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from llm_swissknife.pruning.common import build_pruning_dataloader
from llm_swissknife.pruning.depth import remove_layers


VALID_BLOCK_TYPES = ("attn", "mlp")


class ZeroBlock(nn.Module):
    """Drop-in 0-parameter replacement for a pruned self-attention or MLP block."""

    def __init__(self, return_tuple=False):
        super().__init__()
        self.return_tuple = return_tuple

    def forward(self, hidden_states, *args, **kwargs):
        zeros = torch.zeros_like(hidden_states)
        if self.return_tuple:
            return zeros, None
        return zeros


def _get_block_attr(layer, block_type):
    """Return (attribute_name, return_tuple) for the target sub-block on `layer`."""
    if block_type == "attn":
        if hasattr(layer, "self_attn"):
            return "self_attn", True
        if hasattr(layer, "linear_attn"):
            return "linear_attn", False
        raise AttributeError(
            f"Layer {type(layer).__name__} has neither 'self_attn' nor 'linear_attn'."
        )
    if block_type == "mlp":
        return "mlp", False
    raise ValueError(f"Unsupported block_type '{block_type}'. Expected one of {VALID_BLOCK_TYPES}.")


def _is_prenorm_model(model):
    """Detect whether model.model.layers[0] uses pre-norm or post-norm around attention."""
    layer = model.model.layers[0]
    has_input_ln = hasattr(layer, "input_layernorm")
    has_post_attn_ln = hasattr(layer, "post_attention_layernorm")

    if has_input_ln and not has_post_attn_ln:
        return True
    if has_post_attn_ln and not has_input_ln:
        return False

    try:
        src = inspect.getsource(type(layer).forward)
        input_ln_pos = src.find("self.input_layernorm")
        attn_pos = src.find("self.self_attn")
        if attn_pos == -1:
            attn_pos = src.find("self.linear_attn")
        if input_ln_pos != -1 and attn_pos != -1:
            return input_ln_pos < attn_pos
    except (OSError, TypeError):
        pass

    return has_input_ln


def _get_block_norm_attr(layer, block_type, prenorm):
    """Return the attribute name of the LayerNorm belonging to `block_type` on `layer`."""
    if block_type == "attn":
        return "input_layernorm" if prenorm else "post_attention_layernorm"
    if block_type == "mlp":
        if prenorm:
            if hasattr(layer, "pre_feedforward_layernorm"):
                return "pre_feedforward_layernorm"
            return "post_attention_layernorm"
        if hasattr(layer, "post_feedforward_layernorm"):
            return "post_feedforward_layernorm"
        return None
    raise ValueError(f"Unsupported block_type '{block_type}'. Expected one of {VALID_BLOCK_TYPES}.")


def block_prune(
    model,
    tokenizer,
    device,
    dataset,
    batch_size,
    max_length,
    block_type="attn",
    prune_ratio=0.25,
    protected_edge_layers=1,
    max_removed_seq_length=3,
    removed_layer_ids=None,
    prenorm=None,
    keep_original=False,
):
    """
    Prune attention ('attn') or MLP ('mlp') sub-blocks + their associated layer norms.
    Dataset must be formatted with a 'text' column containing the entire prompt and answer.
    """
    if block_type not in VALID_BLOCK_TYPES:
        raise ValueError(f"Unsupported block_type '{block_type}'. Expected one of {VALID_BLOCK_TYPES}.")

    if prenorm is None:
        prenorm = _is_prenorm_model(model)
        print(f"Detected {'pre-norm' if prenorm else 'post-norm'} architecture.")

    if keep_original:
        # NOTE: This will keep the new model in the same device as original
        model = copy.deepcopy(model)

    if removed_layer_ids is None:
        dataloader = build_pruning_dataloader(
            dataset, tokenizer, batch_size=batch_size, max_length=max_length, shuffle=True
        )

        importance = calculate_block_BI_importance(
            model, dataloader, device, block_type=block_type, prenorm=prenorm
        )
        _print_sorted_importance(importance)

        removed_layer_ids = select_layers_depth_pruning(
            model, importance, prune_ratio, protected_edge_layers, max_removed_seq_length
        )

    print(f"Removing '{block_type}' blocks in layers: {removed_layer_ids}")
    pruned_model = remove_block(
        model, removed_layer_ids, block_type=block_type, prenorm=prenorm
    )
    pruned_model = remove_empty_layers(pruned_model)
    return pruned_model


def remove_empty_layers(model):
    """
    Remove any decoder layers where both attention (self_attn/linear_attn) and mlp
    have been replaced by ZeroBlock (e.g. after running attn and mlp pruning sequentially).
    """
    empty_layer_ids = []
    for idx, layer in enumerate(model.model.layers):
        attn_is_zero = (
            isinstance(getattr(layer, "self_attn", None), ZeroBlock)
            or isinstance(getattr(layer, "linear_attn", None), ZeroBlock)
        )
        mlp_is_zero = isinstance(getattr(layer, "mlp", None), ZeroBlock)
        if attn_is_zero and mlp_is_zero:
            empty_layer_ids.append(idx)
    if not empty_layer_ids:
        return model

    original_layer_types = None
    if hasattr(model.config, "layer_types") and model.config.layer_types is not None:
        original_layer_types = list(model.config.layer_types)

    print(f"Removing fully pruned (empty) layers: {empty_layer_ids}")
    model = remove_layers(model, empty_layer_ids)

    if original_layer_types is not None:
        empty_set = set(empty_layer_ids)
        model.config.layer_types = [
            lt for i, lt in enumerate(original_layer_types) if i not in empty_set
        ]
    model.config.num_hidden_layers = len(model.model.layers)
    return model


def remove_block(model, layer_ids, block_type, prenorm=True):
    """
    Remove either the attention or MLP sub-block and its associated layer norm
    for the given layer IDs.

    Args:
        model: Hugging Face causal LM with model.model.layers.
        layer_ids: Iterable of layer indices whose sub-blocks should be removed.
        block_type: 'attn' (self_attn + norm) or 'mlp' (mlp + norm).
        prenorm: If True (Pre-Norm, e.g. Llama/Qwen/Mistral), removes the pre-block norm.
                 If False (Post-Norm), removes the post-block norm.
    """
    if block_type not in VALID_BLOCK_TYPES:
        raise ValueError(f"Unsupported block_type '{block_type}'. Expected one of {VALID_BLOCK_TYPES}.")

    layers = model.model.layers
    num_layers = len(layers)
    remove_set = set(layer_ids)

    for layer_idx in remove_set:
        if not 0 <= layer_idx < num_layers:
            raise IndexError(f"Layer index {layer_idx} out of range for {num_layers} layers.")

        layer = layers[layer_idx]
        block_attr, return_tuple = _get_block_attr(layer, block_type)
        setattr(layer, block_attr, ZeroBlock(return_tuple=return_tuple))

        norm_attr = _get_block_norm_attr(layer, block_type, prenorm)
        if norm_attr is not None:
            if not hasattr(layer, norm_attr):
                raise AttributeError(
                    f"Layer {layer_idx} has no '{norm_attr}' (block_type='{block_type}', prenorm={prenorm})."
                )
            setattr(layer, norm_attr, nn.Identity())

    return model


def select_layers_depth_pruning(
    model,
    importance_scores: dict[int, np.float64],
    ratio: float,
    protected_layers: int = 1,
    max_removed_seq_length: int | None = 1,
):
    """
    Select the least important transformer layers for block pruning.

    Layers at the beginning and end of the model are protected.
    Optionally, limit the maximum number of consecutive layers removed.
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
            left = 0
            j = idx - 1
            while j in removed:
                left += 1
                j -= 1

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
# Block BI importance (ShortGPT style, across norm + sub-block + residual)
################################################################################


def calculate_block_BI_importance(model, dataloader, device, block_type="attn", prenorm=None):
    """
    Compute per-layer Block Influence (1 - E[cos(X_in, X_out)]) across the
    selected sub-block ('attn' or 'mlp') including its layer norm and residual.
    """
    if block_type not in VALID_BLOCK_TYPES:
        raise ValueError(f"Unsupported block_type '{block_type}'. Expected one of {VALID_BLOCK_TYPES}.")

    if prenorm is None:
        prenorm = _is_prenorm_model(model)

    hooks, block_similarities, num_layers = _setup_block_hooks_for_similarities(
        model, block_type=block_type, prenorm=prenorm
    )

    total_sim_sum = {i: 0.0 for i in range(num_layers)}
    total_valid_tokens = {i: 0 for i in range(num_layers)}

    try:
        with torch.inference_mode():
            model.eval()
            model.config.use_cache = False

            for batch_idx, batch in enumerate(tqdm(dataloader, desc="Processing batches")):
                inputs = {k: v.to(device) for k, v in batch.items()}

                model.model(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                )

                for layer_idx in range(num_layers):
                    if layer_idx not in block_similarities:
                        raise RuntimeError(f"Layer {layer_idx} ({block_type}) Hook failed.")

                    sim_sum, valid_count = _batch_similarity_sum_and_count(
                        block_similarities[layer_idx],
                        inputs["attention_mask"],
                        is_first_batch=(batch_idx == 0),
                    )
                    total_sim_sum[layer_idx] += sim_sum
                    total_valid_tokens[layer_idx] += valid_count

                block_similarities.clear()
    finally:
        for hook in hooks:
            hook.remove()

    final_scores = {}
    for layer_idx in range(num_layers):
        if total_valid_tokens[layer_idx] == 0:
            raise RuntimeError(f"Layer {layer_idx} ({block_type}) not captured. Hook failed.")

        mean_similarity = total_sim_sum[layer_idx] / total_valid_tokens[layer_idx]
        final_scores[layer_idx] = 1.0 - mean_similarity

    return final_scores


def _batch_similarity_sum_and_count(similarities, attention_mask, is_first_batch=False):
    """Sums finite token cosine similarities ignoring padding tokens, returning (sum, count)."""
    valid_mask = attention_mask.to(similarities.device).bool() & torch.isfinite(similarities)
    num_valid_tokens = int(valid_mask.sum().item())

    if num_valid_tokens == 0:
        if is_first_batch:
            print("Warning: block contained no valid finite tokens in this batch.")
        return 0.0, 0

    sim_sum = similarities[valid_mask].double().sum().item()
    return sim_sum, num_valid_tokens


def _setup_block_hooks_for_similarities(model, block_type="attn", prenorm=True):
    """
    Register forward hooks to measure cosine similarity between the residual
    stream entering the block (including its norm) and leaving the block.
    """
    layers = model.model.layers
    num_layers = len(layers)
    block_inputs = {}
    block_similarities = {}
    hooks = []

    def make_input_hook(layer_idx):
        def hook(module, inputs, output):
            x_in = inputs[0] if isinstance(inputs, tuple) else inputs
            block_inputs[layer_idx] = x_in
        return hook

    def make_prenorm_output_hook(layer_idx):
        def hook(module, inputs, output):
            delta = output[0] if isinstance(output, tuple) else output
            x_in = block_inputs.pop(layer_idx)
            x_out = x_in + delta
            block_similarities[layer_idx] = F.cosine_similarity(
                x_in.float(),
                x_out.float(),
                dim=-1,
            )
        return hook

    def make_postnorm_output_hook(layer_idx):
        def hook(module, inputs, output):
            x_out = output[0] if isinstance(output, tuple) else output
            x_in = block_inputs.pop(layer_idx)
            block_similarities[layer_idx] = F.cosine_similarity(
                x_in.float(),
                x_out.float(),
                dim=-1,
            )
        return hook

    for i, layer in enumerate(layers):
        block_attr, _ = _get_block_attr(layer, block_type)
        subblock = getattr(layer, block_attr)
        norm_attr = _get_block_norm_attr(layer, block_type, prenorm)

        if prenorm:
            norm_module = getattr(layer, norm_attr)
            hooks.append(norm_module.register_forward_hook(make_input_hook(i)))
            hooks.append(subblock.register_forward_hook(make_prenorm_output_hook(i)))
        else:
            if norm_attr is not None and hasattr(layer, norm_attr):
                norm_module = getattr(layer, norm_attr)
                hooks.append(subblock.register_forward_hook(make_input_hook(i)))
                hooks.append(norm_module.register_forward_hook(make_postnorm_output_hook(i)))
            else:
                hooks.append(subblock.register_forward_hook(make_input_hook(i)))
                hooks.append(subblock.register_forward_hook(make_prenorm_output_hook(i)))

    return hooks, block_similarities, num_layers


def _print_sorted_importance(importance_scores):
    sorted_importance = sorted(
        importance_scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    for layer_idx, score in sorted_importance:
        print(f"Layer {layer_idx}: {score:.6f}")
