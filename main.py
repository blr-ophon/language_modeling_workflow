import torch
from datasets import concatenate_datasets
from transformers import AutoModelForCausalLM, AutoTokenizer
import wandb
import argparse
import yaml
from evaluate import full_evaluate
from utils import (
    generate_text, save_and_push_model,
    get_num_parameters
)
from my_data import (
    load_winogrande_depth_pruning, load_xwinograd_pt_depth_pruning,
    load_lambada_depth_pruning, load_wikitext_pruning
    )
from depth_pruning import depth_prune
from width_pruning import width_prune

# TODO: Command push model, benchmarks and logs to hub.
# TODO: Allow teacher model to be in CPU (llama.cpp)
# TODO: Change width to mlp prune and depth to layer prune
# TODO: Turn this workflow into a module so that you can 
#       easily run it on notebooks if needed
# TODO: Assert last modified checkpoint is used if logging to
#       a previous run. Same for continued finetuning.


def get_device():
    device = "cpu"
    if torch.accelerator.is_available():
        device = torch.accelerator.current_accelerator()
    return device


def benchmark(cfg, wandb_run=None):
    model_path = cfg["model"]
    benchmark_cfg = cfg["benchmark"]
    device = get_device()

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_vllm = benchmark_cfg["use_vllm"]
    full_evaluate(model_path, tokenizer, device, benchmark_cfg["tasks"],
                  use_vllm, wandb_run=wandb_run)


def prune(cfg, ds):
    model_path = cfg["model"]
    prune_cfg = cfg["prune"]

    device = get_device()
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
            protected_ratio=prune_cfg["depth_protected_ratio"],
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

    print(
        f"Base model size: {base_model_size:,} ({base_model_size / 1e9:.1f}B)\n"
        f"Final model size: {get_num_parameters(pruned_model):,} "
        f"({get_num_parameters(pruned_model) / 1e9:.1f}B)"
    )
    save_and_push_model(pruned_model, tokenizer, "./pruned_model")


def distill(cfg):
    pass


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(
        dest="command",
        required=True
    )
    subparsers.add_parser("benchmark")
    subparsers.add_parser("prune")
    subparsers.add_parser("distill")
    subparsers.add_parser("push_to_hub")
    args = parser.parse_args()

    # Open config file

    with open("config.yml", "r") as file:
        cfg = yaml.safe_load(file)

    # Wandb

    wandb_cfg = cfg["wandb"]
    wandb_run = None

    if wandb_cfg["log_to_wandb"]:
        wandb.login()

        if wandb_cfg["from_previous_run"]:
            wandb_run = wandb.init(
                entity=wandb_cfg["entity"],
                project=wandb_cfg["project"],
                id=wandb_cfg["previous_run_id"],
                resume="must",
                allow_val_change=True
            )

        else:
            wandb_run = wandb.init(
                entity=wandb_cfg["entity"],
                project=wandb_cfg["project"],
                notes=wandb_cfg["notes"],
                config={"model": cfg["model"]},
            )

    # Execute cmd commands

    if args.command == "benchmark":
        benchmark(cfg, wandb_run)

    elif args.command == "prune":
        ds1 = load_winogrande_depth_pruning(calibration_samples=50)
        ds2 = load_lambada_depth_pruning(calibration_samples=50)
        ds3 = load_wikitext_pruning(calibration_samples=50)
        ds = concatenate_datasets([ds1, ds2, ds3])
        prune(cfg, ds)
        wandb_run.config.update({
            "prune_config": cfg["prune"]
        })

    elif args.command == "distill":
        distill(cfg)
        wandb_run.config.update(cfg["distill"])


if __name__ == """__main__""":
    main()
