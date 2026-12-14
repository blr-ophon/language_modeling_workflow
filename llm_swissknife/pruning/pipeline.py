from transformers import AutoModelForCausalLM, AutoTokenizer
from llm_swissknife.utils import (
    get_num_parameters, save_output,
    get_model_info, print_model_info
)
from llm_swissknife.pruning.depth import depth_prune
from llm_swissknife.pruning.width import width_prune
from llm_swissknife.pruning.depth_block import block_prune
from llm_swissknife.text_generation import run_generation_tests


#  TODO: add pruned layer list to prune_config


def prune_model(cfg, device, ds, output_path=None, wandb_run=None):
    # TODO: Both width and depth pruning are tokenizing the dataset, leave
    # tokenization on this function.
    model_path = cfg["model"]
    prune_cfg = cfg["prune"]

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto"
    )

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_model_size = get_num_parameters(model)

    # DEPTH PRUNING
    ###########################################################################

    pruned_model = model
    depth_cfg = prune_cfg["depth_prune"]
    if depth_cfg["enabled"]:
        block_type = depth_cfg["block_type"]

        if block_type == "layer":
            pruned_model = depth_prune(
                pruned_model, tokenizer, device, ds,
                prune_ratio=depth_cfg["prune_ratio"],
                protected_edge_layers=depth_cfg["protected_edge_layers"],
                max_removed_seq_length=depth_cfg["max_removed_seq_length"],
                batch_size=prune_cfg["batch_size"],
                max_length=prune_cfg["max_length"],
                removed_layers_ids=depth_cfg["removed_layers_ids"],
                keep_original=False
            )
        elif block_type in {"attn", "mlp"}:
            pruned_model = block_prune(
                pruned_model, tokenizer, device, ds,
                block_type=block_type,
                prune_ratio=depth_cfg["prune_ratio"],
                protected_edge_layers=depth_cfg["protected_edge_layers"],
                max_removed_seq_length=depth_cfg["max_removed_seq_length"],
                batch_size=prune_cfg["batch_size"],
                max_length=prune_cfg["max_length"],
                removed_layer_ids=depth_cfg["removed_layers_ids"],
                keep_original=False
            )
        else:
            raise ValueError(
                f"Unsupported block_type '{block_type}'. "
                "Expected 'layer', 'attn', or 'mlp'."
            )

        depth_result = (
            f"Size after depth pruning ({block_type}): {get_num_parameters(pruned_model):,} "
            f"({get_num_parameters(pruned_model) / 1e9:.1f}B)"
        )
        print(depth_result)

    # WIDTH PRUNING
    ###########################################################################

    width_cfg = prune_cfg["width_prune"]
    if width_cfg["enabled"]:
        pruned_model = width_prune(
            pruned_model, tokenizer, device, ds,
            prune_ratio=width_cfg["prune_ratio"],
            batch_size=prune_cfg["batch_size"],
            max_length=prune_cfg["max_length"],
            keep_original=False
        )

        print(
            f"Size after width pruning: {get_num_parameters(pruned_model):,} "
            f"({get_num_parameters(pruned_model) / 1e9:.1f}B)"
        )

        # Update config
        pruned_model.config.intermediate_size = (
            pruned_model.model.layers[0].mlp.up_proj.out_features
        )

    print(
        f"Base model size: {base_model_size:,} ({base_model_size / 1e9:.1f}B)\n"
        f"Final model size: {get_num_parameters(pruned_model):,} "
        f"({get_num_parameters(pruned_model) / 1e9:.1f}B)"
    )

    if output_path is not None:
        save_output(pruned_model, tokenizer, output_path)

        model_info = get_model_info(output_path)
        print_model_info(model_info)

        if wandb_run is not None:
            model_info.update({
                "base_model_size": base_model_size,
                "final_model_size": get_num_parameters(pruned_model)
            })
            model_info["local_name"] = output_path
            wandb_run.config.update({"local_info": model_info})

    run_generation_tests(
        model=pruned_model,
        tokenizer=tokenizer,
        device=device,
        eval_dataset=None,
        max_length=128,
        output_path=output_path,
        wandb_run=wandb_run,
        use_unsloth=False,
        stage="after_pruning",
    )
