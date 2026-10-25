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
from utils import generate_text, save_and_push_model
from my_data import (
    load_winogrande_depth_pruning, load_xwinograd_pt_depth_pruning,
    load_lambada_depth_pruning
    )
from depth_pruning import calculate_layer_importance_cosine, depth_prune

def get_device():
    device = "cpu"
    if torch.accelerator.is_available():
        device = torch.accelerator.current_accelerator()
    return device


def main():

    device = get_device()
    # model_path = "google/gemma-3-270m"
    # model_path = "AIInstituteLNCC/manaca-1b-instruct"
    model_path = "Qwen/Qwen3-0.6B"

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto"
    )

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token


    # PRE-EVALUATION
    ###########################################################################

    benchmark_tasks = [
        # "arc_easy",
        "winogrande",
        # "hellaswag",
        "lambada_openai"

        # "xwinograd_pt",
        # "portuguese_bench",
        # "enem_challenge",
        # "mmlu_pt_llama",
        # "assin2_rte",
        # "assin2_sts",
        # "belebele_por_Latn"
    ]

    model_evaluate(model, tokenizer, benchmark_tasks)
    breakpoint()


    # DEPTH PRUNING
    ########################################################################### 


    ds_1 = load_winogrande_depth_pruning(calibration_samples=500)
    ds_2 = load_lambada_depth_pruning(calibration_samples=100)

    ds = concatenate_datasets([ds_1, ds_2])

    breakpoint()

    pruned_model = depth_prune(model, tokenizer, device, ds, prune_ratio=0.5)

    model_evaluate(pruned_model, tokenizer, benchmark_tasks)
    model_parameters = sum(p.numel() for p in model.parameters())
    pruned_model_parameters = sum(p.numel() for p in pruned_model.parameters())
    print(f"Parameters:\nBase:{model_parameters}\nPruned:{pruned_model_parameters}")



    # WIDTH PRUNING
    ########################################################################### 

    save_and_push_model(pruned_model, tokenizer, "./pruned_model")


if __name__ == """__main__""":
    main()
