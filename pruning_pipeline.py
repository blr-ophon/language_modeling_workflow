from transformers import AutoModelForCausalLM, AutoTokenizer
from utils import(
    get_num_parameters, save_output,
    get_model_info, print_model_info
)
from depth_pruning import depth_prune
from width_pruning import width_prune


#  TODO: add pruned layer list to prune_config
#  TODO: Allow the user to specify the layers he wanst to prune


def prune_model(cfg, device, ds, output_path=None, wandb_run=None):
    # TODO: to pruning_pipeline. Leave only a wrapper.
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

    if prune_cfg["depth_prune"]:
        pruned_model = depth_prune(
            model, tokenizer, device, ds,
            prune_ratio=prune_cfg["depth_prune_ratio"],
            protected_layers=prune_cfg["protected_edge_layers"],
            max_removed_seq_length=prune_cfg["max_removed_seq_length"],
            batch_size=prune_cfg["batch_size"],
            max_length=prune_cfg["max_length"],
            keep_original=False
        )
        depth_result = (
            f"Size after depth pruning: {get_num_parameters(pruned_model):,} "
            f"({get_num_parameters(pruned_model) / 1e9:.1f}B)"
        )
        print(depth_result)

    # WIDTH PRUNING
    ###########################################################################

    if prune_cfg["width_prune"]:
        pruned_model = width_prune(
            model, tokenizer, device, ds,
            prune_ratio=prune_cfg["width_prune_ratio"],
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
