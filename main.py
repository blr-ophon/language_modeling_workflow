import torch
from datasets import concatenate_datasets
import wandb
import argparse
import yaml
from pathlib import Path
from evaluate import full_evaluate
from utils import create_output_folder
from my_data import (
    load_winogrande_depth_pruning, load_xwinograd_pt_depth_pruning,
    load_lambada_depth_pruning, load_wikitext_pruning
    )
from pruning_pipeline import  prune_model

# TODO: Command push model, benchmarks and logs to hub.
# TODO: Allow teacher model to be in CPU (llama.cpp)
# TODO: Change width to mlp prune and depth to layer prune
# TODO: Turn this workflow into a module so that you can 
#       easily run it on notebooks if needed
# TODO: Assert last modified checkpoint is used if logging to
#       a previous run. Same for continued finetuning.
# TODO: Meticulously document everything, putting paper reference
#       when needed.
# TODO: checksum and model size


def get_device():
    device = "cpu"
    if torch.accelerator.is_available():
        device = torch.accelerator.current_accelerator()
    return device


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

    # Local path and device

    output_path = None

    local_save_cfg = cfg["local_save"]
    if local_save_cfg["overwrite"]:
        pass
        # TODO:

    if local_save_cfg["enabled"]:
        output_path = create_output_folder(
            f"./out/{local_save_cfg['name']}",
            local_save_cfg["overwrite"]
        )

    device = get_device()

    # Wandb

    wandb_run = None

    wandb_cfg = cfg["wandb"]
    if wandb_cfg["enable_wandb"]:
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
                # config={"model": cfg["model"]},
            )

    # Execute cmd commands

    if args.command == "benchmark":
        full_evaluate(cfg, device, output_path, wandb_run=wandb_run)

    elif args.command == "prune":
        ds1 = load_winogrande_depth_pruning(calibration_samples=50)
        ds2 = load_lambada_depth_pruning(calibration_samples=50)
        ds3 = load_wikitext_pruning(calibration_samples=50)
        ds = concatenate_datasets([ds1, ds2, ds3])
        prune_model(cfg, device, ds, output_path, wandb_run)

        prune_cfg = cfg["prune"]
        prune_cfg["from model"] = cfg["model"]
        wandb_run.config.update({
            "prune_config": cfg["prune"]
        })

    elif args.command == "distill":
        distill(cfg)
        wandb_run.config.update(cfg["distill"])


if __name__ == """__main__""":
    main()
