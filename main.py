import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import concatenate_datasets, DatasetDict
from transformers import AutoModelForCausalLM, AutoTokenizer
import lm_eval
from lm_eval import evaluator
from lm_eval.models.huggingface import HFLM
from lm_eval.models.vllm_causallms import VLLM
import time
import argparse
import tabulate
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


def get_device():
    device = "cpu"
    if torch.accelerator.is_available():
        device = torch.accelerator.current_accelerator()
    return device


def benchmark(cfg):
    model_path = cfg["model"]
    benchmark_cfg = cfg["benchmark"]
    device = get_device()

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_vllm = benchmark_cfg["use_vllm"]
    full_evaluate(model_path, tokenizer, device, benchmark_cfg["tasks"],
                  use_vllm)


def prune(cfg, ds):
    model_path = cfg["model"]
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

    pruned_model = depth_prune(model, tokenizer, device, ds, prune_ratio=0.5,
                               keep_original=False)
    depth_result = (
        "###################################################################\n"
        "DEPTH PRUNING\n"
        "###################################################################\n"
        f"Size after depth pruning: {get_num_parameters(pruned_model):,} "
        f"({get_num_parameters(pruned_model) / 1e9:.1f}B)"
    )
    print(depth_result)

    # WIDTH PRUNING
    ###########################################################################

    pruned_model = width_prune(model, tokenizer, device, ds, prune_ratio=0.4,
                               keep_original=False)
    print(
        "###################################################################\n"
        "WIDTH PRUNING\n"
        "###################################################################\n"
        f"Size after width pruning: {get_num_parameters(pruned_model):,} "
        f"({get_num_parameters(pruned_model) / 1e9:.1f}B)"
    )

    print(
        "###################################################################\n"
        "RESULT\n"
        "###################################################################\n"
        f"Base model size: {base_model_size:,} ({base_model_size / 1e9:.1f}B)\n"
        f"Final model size: {get_num_parameters(pruned_model):,} "
        f"({get_num_parameters(pruned_model) / 1e9:.1f}B)"
    )
    save_and_push_model(pruned_model, tokenizer, "./pruned_model")


def distill(cfg):
    pass


def main():
    with open("config.yml", "r") as file:
        cfg = yaml.safe_load(file)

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

    if args.command == "benchmark":
        benchmark(cfg)

    elif args.command == "prune":
        ds1 = load_winogrande_depth_pruning(calibration_samples=5)
        ds2 = load_lambada_depth_pruning(calibration_samples=5)
        ds3 = load_wikitext_pruning(calibration_samples=5)
        ds = concatenate_datasets([ds1, ds2, ds3])
        prune(cfg, ds)

    elif args.command == "distill":
        distill(cfg)


if __name__ == """__main__""":
    main()
