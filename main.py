import argparse
from pathlib import Path
import shutil
import yaml


# TODO: Command push model, benchmarks and logs to hub.
# TODO: Allow teacher model to be in CPU (llama.cpp)
# TODO: Change width to mlp prune and depth to layer prune
# TODO: Meticulously document everything, putting paper reference
#       when needed.
# TODO: assert datasets are in the desired format in pruning
# TODO: Use pathlib correctly, pass output_path as paths not strings.
#       see log_seq_length. start every function like that
# TODO: Docstrings with args and returned values
# TODO: A personal guide compiling tips and knowledge from different
#       papers and books.
# TODO: Log datasets individually. If you are doing a test suite and it crashes,
#       you can come back from the ones that failed or discard them.
# TODO: Verify if throughput calculation looks like the one used on ShortenedLlama
# TODO: Modularize config.yml into multiple config files in configs
# TODO: Load big models (8B >>) with quantization for pruning 
# TODO: Prune VL components


def create_new_project(project_name, src_dir="configs", dest_root="local_configs"):
    src_path = Path(src_dir)
    dest_path = Path(dest_root) / project_name

    if not src_path.exists():
        raise FileNotFoundError(f"Source config directory not found: {src_path}")
    if dest_path.exists():
        raise FileExistsError(f"Project directory already exists: {dest_path}")

    config_files = sorted(
        p for p in src_path.iterdir()
        if p.is_file() and p.suffix in {".yml", ".yaml"}
    )
    dest_path.mkdir(parents=True, exist_ok=False)
    for cfg_file in config_files:
        shutil.copy2(cfg_file, dest_path / cfg_file.name)

    print(f"Created project '{project_name}' at {dest_path} with {len(config_files)} config files:")
    for cfg_file in config_files:
        print(f"  - {dest_path / cfg_file.name}")


def get_device():
    import torch

    device = "cpu"
    if torch.accelerator.is_available():
        device = torch.accelerator.current_accelerator()
    return device


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
            "--config",
            type=str,
            default="config.yml",
            help="Path to the configuration YAML file"
        )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True
    )
    subparsers.add_parser("benchmark")
    subparsers.add_parser("prune")
    subparsers.add_parser("distill")
    subparsers.add_parser("push_to_hub")
    subparsers.add_parser("build_ppl_task")
    subparsers.add_parser("sft")
    subparsers.add_parser("prune_profile")
    subparsers.add_parser("vocab_trim")
    subparsers.add_parser("vocab_profile")
    new_project_parser = subparsers.add_parser(
        "new_project",
        help="Copy template configs from configs/ to local_configs/<name>",
    )
    new_project_parser.add_argument(
        "--name",
        type=str,
        required=True,
        help="Project name (creates local_configs/<name>)",
    )

    args = parser.parse_args()

    if args.command == "new_project":
        create_new_project(args.name)
        return

    if args.command in {"distill", "sft"}:
        import unsloth  # noqa: F401
    from datasets import concatenate_datasets
    import wandb
    from llm_swissknife.evaluate import full_evaluate, build_custom_ppl_task
    from llm_swissknife.utils import create_output_folder
    from llm_swissknife.pruning.pipeline import prune_model
    from llm_swissknife.distill.pipeline import distill_model
    from llm_swissknife.sft.fine_tune import fine_tune
    from llm_swissknife.pre_training import pre_train
    from llm_swissknife.pruning.profile import prune_profile
    from llm_swissknife.pruning.vocab_profile import profile_vocab_trim
    from llm_swissknife.pruning.vocab_trim import vocab_trim
    from my_data import (
        load_cosmopedia_distill,
        load_gigaverbo_v2_synth,
        load_wikipedia_pt,
        load_tiny_stories,
    )

    # Open config file

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    # Local path and device

    output_path = None

    local_save_cfg = cfg["local_save"]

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
                group=wandb_cfg["group"],
                name=wandb_cfg["name"],
                notes=wandb_cfg["notes"],
            )

        artifact = wandb.Artifact(
            name="training-config",
            type="config",
        )

        # Save config file as artifact.
        artifact.add_file(
            args.config,
            name="config.yml",
        )
        wandb_run.log_artifact(artifact)

    # Execute cmd commands

    if args.command == "benchmark":
        full_evaluate(cfg, device, output_path, wandb_run=wandb_run)

    elif args.command == "prune":
        ds1, _, ds1_info = load_gigaverbo_v2_synth(250)
        ds2, _, ds2_info = load_wikipedia_pt(250)
        ds = concatenate_datasets([ds1, ds2])

        prune_cfg = cfg["prune"]
        if wandb_run:
            logged_prune_cfg = {
                "from_model": cfg["model"],
                "batch_size": prune_cfg["batch_size"],
                "max_length": prune_cfg["max_length"],
            }
            if prune_cfg["depth_prune"]["enabled"]:
                logged_prune_cfg["depth_prune"] = prune_cfg["depth_prune"]
            if prune_cfg["width_prune"]["enabled"]:
                logged_prune_cfg["width_prune"] = prune_cfg["width_prune"]
            wandb_run.config.update({
                "prune_config": logged_prune_cfg,
                "user_dataset_config": {
                    "datasets": {
                        "1": ds1_info,
                        "2": ds2_info,
                    }
                }
            })

        prune_model(cfg, device, ds, output_path, wandb_run)

    elif args.command == "distill":
        # train_ds, eval_ds, ds_config_1 = load_cosmopedia_distill(400, eval_ds_ratio=0.1)

        train_ds_1, eval_ds_1, ds_config_1 = load_gigaverbo_v2_synth(30000, eval_ds_ratio=0.1)
        train_ds_2, eval_ds_2, ds_config_2 = load_wikipedia_pt(10000, eval_ds_ratio=0.1)
        train_ds = concatenate_datasets([train_ds_1, train_ds_2])
        eval_ds = concatenate_datasets([eval_ds_1, eval_ds_2])

        if wandb_run:
            wandb_run.config.update({
                # Separate field to not conflict with SFTTrainer auto-saved parameters
                "user_distill_config": cfg["distillation"],
                "user_dataset_config": {
                    "datasets": {
                        "1": ds_config_1,
                        "2": ds_config_2,
                    }
                }
            })

        distill_model(cfg, device, device, train_ds, eval_ds, output_path, wandb_run)

    elif args.command == "build_ppl_task":
        train_ds, _ = load_cosmopedia_distill(500)
        build_custom_ppl_task(train_ds, "cosmopedia_ppl_custom")

    elif args.command == "sft":
        # train_ds, eval_ds, ds_config_1 = load_cosmopedia_distill(8, eval_ds_ratio=0.1)
        train_ds_1, eval_ds_1, ds_config_1 = load_gigaverbo_v2_synth(50000, eval_ds_ratio=0.1)
        train_ds_2, eval_ds_2, ds_config_2 = load_wikipedia_pt(10000, eval_ds_ratio=0.1)
        train_ds = concatenate_datasets([train_ds_1, train_ds_2])
        eval_ds = concatenate_datasets([eval_ds_1, eval_ds_2])

        if wandb_run:
            wandb_run.config.update({
                # Separate field to not conflict with SFTTrainer auto-saved parameters
                "user_sft_config": cfg["sft"],
                "user_dataset_config": {
                    "datasets": {
                        "1": ds_config_1,
                        "2": ds_config_2,
                    }
                }
            })

        fine_tune(cfg, device, train_ds, eval_ds, output_path, wandb_run)

    elif args.command == "pretrain":
        train_ds, eval_ds, ds_info = load_tiny_stories(1000, 0.1)
        # train_ds, eval_ds, ds_info = load_cosmopedia_v2(1000, 0.1)
        if wandb_run:
            wandb_run.config.update({
                # Separate field to not conflict with SFTTrainer auto-saved parameters
                "user_sft_config": cfg["pretrain"],
                "user_dataset_config": {
                    "datasets": {
                        "1": ds_info,
                    }
                }
            })

        pre_train(cfg, device, train_ds, eval_ds, output_path, wandb_run)

    elif args.command == "prune_profile":
        ds1, _, ds1_info = load_gigaverbo_v2_synth(800)
        ds2, _, ds2_info = load_wikipedia_pt(200)
        ds = concatenate_datasets([ds1, ds2])
        if wandb_run:
            profile_cfg = cfg["prune_profile"]
            logged_profile_cfg = {
                "from_model": cfg["model"],
                "benchmark_tasks": profile_cfg["benchmark_tasks"],
            }
            if profile_cfg["depth_prune"]["enabled"]:
                logged_profile_cfg["depth_prune"] = profile_cfg["depth_prune"]
            if profile_cfg["width_prune"]["enabled"]:
                logged_profile_cfg["width_prune"] = profile_cfg["width_prune"]
            if profile_cfg.get("vocab_trim", {}).get("enabled"):
                logged_profile_cfg["vocab_trim"] = profile_cfg["vocab_trim"]
            wandb_run.config.update({
                "prune_profile_config": logged_profile_cfg,
                "prune_profile_datasets": {
                    "datasets": {
                        "1": ds1_info,
                        "2": ds2_info,
                    }
                }
            })
        prune_profile(cfg, device, ds, output_path, wandb_run)

    elif args.command == "vocab_trim":
        ds1, _, ds1_info = load_gigaverbo_v2_synth(30000)
        ds2, _, ds2_info = load_wikipedia_pt(20000)
        ds = concatenate_datasets([ds1, ds2])
        if wandb_run:
            wandb_run.config.update({
                "vocab_trim_config": {
                    "from_model": cfg["model"],
                    **cfg["prune"]["vocab_trim"],
                },
                "vocab_trim_datasets": {
                    "datasets": {
                        "1": ds1_info,
                        "2": ds2_info,
                    }
                }
            })

        vocab_trim(cfg, device, ds, output_path, wandb_run)

    elif args.command == "vocab_profile":
        ds1, _, ds1_info = load_gigaverbo_v2_synth(30000)
        ds2, _, ds2_info = load_wikipedia_pt(20000)
        ds = concatenate_datasets([ds1, ds2]).shuffle(seed=42)
        if wandb_run:
            wandb_run.config.update({
                "vocab_profile_config": {
                    "from_model": cfg["model"],
                    **cfg["prune_profile"]["vocab_trim"],
                },
                "vocab_profile_datasets": {
                    "datasets": {
                        "1": ds1_info,
                        "2": ds2_info,
                    }
                }
            })
        profile_vocab_trim(cfg, ds, output_path=output_path, wandb_run=wandb_run)


if __name__ == """__main__""":
    main()
