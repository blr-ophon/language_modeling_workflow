import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import concatenate_datasets, DatasetDict
import lm_eval
from lm_eval import evaluator
from lm_eval.models.huggingface import HFLM
import time
import json
import tabulate
from evaluate import model_evaluate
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

# TODO:
# Use VLLM for faster calibration
# Use unsloth for knowledge distillation


def get_device():
    device = "cpu"
    if torch.accelerator.is_available():
        device = torch.accelerator.current_accelerator()
    return device


def main():

    device = get_device()
    # model_path = "google/gemma-3-270m"
    model_path = "Qwen/Qwen3-0.6B"
    # model_path = "AIInstituteLNCC/manaca-1b-instruct"

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto"
    )

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token


    # PRE-EVALUATION
    ###########################################################################

    base_model_size = get_num_parameters(model)

    benchmark_tasks = [
        # "arc_easy",
        "winogrande",
        # "hellaswag",
        "lambada_openai",
        "wikitext",

        # "xwinograd_pt",
        # "portuguese_bench",
        # "enem_challenge",
        # "mmlu_pt_llama",
        # "assin2_rte",
        # "assin2_sts",
        # "belebele_por_Latn"
    ]

    model_evaluate(model, tokenizer, benchmark_tasks)
    ds1 = load_winogrande_depth_pruning(calibration_samples=500)
    ds2 = load_lambada_depth_pruning(calibration_samples=500)
    ds3 = load_wikitext_pruning(calibration_samples=500)
    ds = concatenate_datasets([ds1, ds2, ds3])

    # DEPTH PRUNING
    ########################################################################### 

    pruned_model = depth_prune(model, tokenizer, device, ds, prune_ratio=0.5, keep_original=False)
    depth_result = (
        "###################################################################\n"
        "DEPTH PRUNING\n"
        "###################################################################\n"
        f"Size after depth pruning: {get_num_parameters(pruned_model):,} "
        f"({get_num_parameters(pruned_model) / 1e9:.1f}B)"
    )
    print(depth_result)
    model_evaluate(pruned_model, tokenizer, benchmark_tasks)

    # WIDTH PRUNING
    ########################################################################### 

    pruned_model = width_prune(model, tokenizer, device, ds, prune_ratio=0.4, keep_original=False)
    print(
        "###################################################################\n"
        "WIDTH PRUNING\n"
        "###################################################################\n"
        f"Size after width pruning: {get_num_parameters(pruned_model):,} "
        f"({get_num_parameters(pruned_model) / 1e9:.1f}B)"
    )
    model_evaluate(pruned_model, tokenizer, benchmark_tasks)

    print(
        "###################################################################\n"
        "RESULT\n"
        "###################################################################\n"
        f"Base model size: {base_model_size:,} ({base_model_size / 1e9:.1f}B)\n"
        f"Final model size: {get_num_parameters(pruned_model):,} "
        f"({get_num_parameters(pruned_model) / 1e9:.1f}B)"
    )
    # save_and_push_model(pruned_model, tokenizer, "./pruned_model")


if __name__ == """__main__""":
    main()
