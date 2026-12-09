import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import copy
from tqdm import tqdm
from transformers import DataCollatorWithPadding


# NOTE: Using the model.model() approach might have differences between models
# TODO: Allow optional use of mean absolute


class HookState:
    def __init__(self):
        self.attention_mask = None
        self.batch_activation_sums = {}


def width_prune(model, tokenizer, device, dataset, prune_ratio, batch_size,
                max_length, keep_original=False):
    """
    Dataset must be formatted with a 'text' collumn containing the entire prompt and answer
    """
    if not 0.0 <= prune_ratio < 1.0:
        raise ValueError(f"Width prune_ratio must be in [0, 1), got {prune_ratio}")

    if keep_original:
        # NOTE: This will keep the new model in the same device as original
        model = copy.deepcopy(model)

    def tokenize_example(example):
        return tokenizer(
            example["text"],
            truncation=True,
            max_length=max_length,
        )
    dataset = dataset.map(
        tokenize_example,
        remove_columns=dataset.column_names,
    )
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collator,
    )

    has_gate_activation = False
    try:
        model.model.layers[0].mlp.gate_proj
        has_gate_activation = True
    except AttributeError:
        print("Model has no gated activation function")

    weight_scores = compute_weight_scores(model, has_gate_activation)
    activation_scores = compute_activation_scores(model, dataloader, device)
    final_scores = {
        k: (weight_scores[k] * activation_scores[k]).detach()
        for k in weight_scores
    }
    del weight_scores

    n_layers = len(final_scores)
    n_pruned_neurons = int(prune_ratio * final_scores[0].shape[0])

    for layer_idx in range(n_layers):
        neurons_to_prune = torch.argsort(final_scores[layer_idx])[:n_pruned_neurons]
        remove_neurons_mlp(model, layer_idx, neurons_to_prune, has_gate_activation)

    # Update model config

    new_intermediate = model.model.layers[0].mlp.up_proj.out_features
    for layer in model.model.layers:
        assert layer.mlp.up_proj.out_features == new_intermediate
    model.config.intermediate_size = new_intermediate
    for layer in model.model.layers:
        if hasattr(layer.mlp, "intermediate_size"):
            layer.mlp.intermediate_size = new_intermediate

    return model


def _setup_down_proj_hooks(model, state):
    hooks = []

    def create_hook(layer_idx):
        def hook(module, input, output):
            # Using input of the output layer to capture gated output of hidden layer
            input_tensor = input[0] if isinstance(input, tuple) else input

            # Remove padding token activations
            if state.attention_mask is None:
                raise RuntimeError("Attention mask was not set before forward pass.")
            valid_activations = input_tensor[state.attention_mask]

            # [b,s,d] --> [d]. Result in FP32
            batch_activation_sum = valid_activations.float().square().sum(dim=0)
            state.batch_activation_sums[layer_idx] = batch_activation_sum
        return hook

    for i, layer in enumerate(model.model.layers):
        hooks.append(
            layer.mlp.down_proj.register_forward_hook(create_hook(i))
        )

    return hooks 


def compute_activation_scores(model, dataloader, device):
    """
    Returns RMS activations per neuron across all valid tokens,
    Excludes padding tokens.
    """
    hook_state = HookState()
    hooks = _setup_down_proj_hooks(model, hook_state)
    num_layers = len(model.model.layers)

    total_activation_sums = {}
    total_tokens = 0

    try:

        with torch.inference_mode():
            model.eval()
            model.config.use_cache = False

            for batch in tqdm(dataloader, desc="Processing batches"):

                inputs = {k: v.to(device) for k, v in batch.items()}
                hook_state.attention_mask = inputs["attention_mask"].bool()

                batch_tokens = hook_state.attention_mask.sum().item()
                total_tokens += batch_tokens

                model.model(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"].bool(),
                )

                for layer_idx in range(num_layers):
                    if layer_idx not in hook_state.batch_activation_sums:
                        raise RuntimeError(
                            f"Layer {layer_idx} Hook failed."
                        )

                    batch_activation_sum = hook_state.batch_activation_sums[layer_idx]

                    if layer_idx not in total_activation_sums:
                        total_activation_sums[layer_idx] = batch_activation_sum.clone()
                    else:
                        total_activation_sums[layer_idx] += batch_activation_sum

                hook_state.batch_activation_sums.clear()

    finally:
        for hook in hooks:
            hook.remove()

    if total_tokens == 0:
        raise RuntimeError("No valid tokens found in the dataloader.")

    final_scores = {
        layer_idx: (total_activation_sums[layer_idx] / total_tokens).sqrt()
        for layer_idx in range(num_layers)
    }

    return final_scores


@torch.no_grad()
def compute_weight_scores(model, has_gate_activation):
    """
    Computer neuron weight scores
    """
    n_layers = len(model.model.layers)
    importance_scores = {}

    for layer_idx in range(n_layers):
        mlp = model.model.layers[layer_idx].mlp

        up_proj = mlp.up_proj.weight
        up_proj_distance = up_proj.amax(dim=-1) - up_proj.amin(dim=-1)
        up_proj_score = up_proj_distance / (up_proj_distance.max() + 1e-8)
        layer_importance = up_proj_score

        if has_gate_activation:
            gate_proj = mlp.gate_proj.weight
            gate_proj_distance = gate_proj.amax(dim=-1) - gate_proj.amin(dim=-1)
            gate_proj_score = gate_proj_distance / (gate_proj_distance.max() + 1e-8)
            layer_importance += gate_proj_score

        down_proj = mlp.down_proj.weight
        down_proj_distance = down_proj.amax(dim=-2) - down_proj.amin(dim=-2)
        down_proj_score = down_proj_distance / (down_proj_distance.max() + 1e-8)
        layer_importance += down_proj_score

        importance_scores[layer_idx] = layer_importance

    return importance_scores


def remove_neurons_mlp(model, layer_idx, neuron_idx_list, has_gate_activation):
    mlp = model.model.layers[layer_idx].mlp

    up_proj = mlp.up_proj
    down_proj = mlp.down_proj
    assert down_proj.in_features == up_proj.out_features

    W_up = up_proj.weight
    W_down = down_proj.weight

    if has_gate_activation is True:
        gate_proj = mlp.gate_proj
        assert up_proj.out_features == gate_proj.out_features
        W_gate = gate_proj.weight

    # W_up and W_gate are (hidden_dim, d_model)
    # We remove row (neuron_idx) in W_up and W_gate and column (neuron_idx) in W_down

    accelerator = W_up.device

    removed_neurons_idx = neuron_idx_list.detach().clone().to(accelerator)
    removed_neurons_mask = torch.ones(W_up.size(0), device=accelerator,
                                      dtype=torch.bool)
    removed_neurons_mask[removed_neurons_idx] = False

    # Create copies pf weights on CPU

    with torch.no_grad():
        # no_grad() because slicing parameters creates graph reference
        W_up = W_up[removed_neurons_mask, :].cpu()
        if has_gate_activation:
            W_gate = W_gate[removed_neurons_mask, :].cpu()
        W_down = W_down[:, removed_neurons_mask].cpu()

    new_up = nn.Linear(
        up_proj.in_features,
        W_up.shape[0],
        bias=up_proj.bias is not None,
        device="cpu",
        dtype=W_up.dtype
    )
    new_up.requires_grad_(up_proj.weight.requires_grad)

    if has_gate_activation:
        new_gate = nn.Linear(
            gate_proj.in_features,
            W_gate.shape[0],
            bias=gate_proj.bias is not None,
            device="cpu",
            dtype=W_gate.dtype
        )
        new_gate.requires_grad_(gate_proj.weight.requires_grad)

    new_down = nn.Linear(
        W_down.shape[1],
        down_proj.out_features,
        bias=down_proj.bias is not None,
        device="cpu",
        dtype=W_down.dtype
    )
    new_down.requires_grad_(down_proj.weight.requires_grad)

    with torch.no_grad():
        new_up.weight.copy_(W_up)
        new_down.weight.copy_(W_down)

        if up_proj.bias is not None:
            new_up.bias.copy_(up_proj.bias[removed_neurons_mask])

        if down_proj.bias is not None:
            new_down.bias.copy_(down_proj.bias)

        mlp.up_proj = new_up
        mlp.down_proj = new_down

        if has_gate_activation:
            new_gate.weight.copy_(W_gate)
            if gate_proj.bias is not None:
                new_gate.bias.copy_(gate_proj.bias[removed_neurons_mask])
            mlp.gate_proj = new_gate

    # Unload previous weights from accelerator and switch to new ones

    del up_proj, down_proj
    del W_up, W_down
    if has_gate_activation:
        del gate_proj, W_gate

    mlp.up_proj = mlp.up_proj.to(accelerator)
    if has_gate_activation:
        mlp.gate_proj = mlp.gate_proj.to(accelerator)
    mlp.down_proj = mlp.down_proj.to(accelerator)
