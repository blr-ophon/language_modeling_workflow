import os
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tokenizer_extension.models import modify_embeddings
from tokenizer_extension.pruning import LeafFrequencyPruner, PretrainedPruner
from tokenizer_extension.utils import write_json
from llm_swissknife.utils import get_num_parameters


def _format_params(num_params):
    if num_params >= 1e9:
        return f"{num_params:,} ({num_params / 1e9:.2f}B)"
    return f"{num_params:,} ({num_params / 1e6:.2f}M)"


def _get_embedding_stats(model):
    input_emb = model.get_input_embeddings()
    output_emb = model.get_output_embeddings()

    in_params = input_emb.weight.numel() if input_emb is not None else 0
    tied = (
        input_emb is not None
        and output_emb is not None
        and input_emb.weight.data_ptr() == output_emb.weight.data_ptr()
    )
    if output_emb is None or tied:
        total_emb_params = in_params
    else:
        total_emb_params = in_params + output_emb.weight.numel()

    return total_emb_params, tied


def _remap_token_id(token_id, old_tokenizer, new_tokenizer):
    if token_id is None:
        return None
    if isinstance(token_id, list):
        remapped = [
            _remap_token_id(tid, old_tokenizer, new_tokenizer) for tid in token_id
        ]
        return [tid for tid in remapped if tid is not None]
    token_str = old_tokenizer.convert_ids_to_tokens(token_id)
    if token_str is None:
        return None
    new_id = new_tokenizer.convert_tokens_to_ids(token_str)
    return new_id if new_id != new_tokenizer.unk_token_id or token_str == new_tokenizer.unk_token else None


def _sync_special_token_ids(model, old_tokenizer, new_tokenizer):
    # Remap special token IDs in model.config and generation_config after vocab pruning,
    # since pruned tokenizers re-index kept special tokens (e.g. eos_token_id) into 0..vocab_size-1.
    for attr in ("eos_token_id", "bos_token_id", "pad_token_id"):
        old_cfg_id = getattr(model.config, attr, None)
        if old_cfg_id is not None:
            new_id = _remap_token_id(old_cfg_id, old_tokenizer, new_tokenizer)
            if new_id is None:
                new_id = getattr(new_tokenizer, attr, None)
            setattr(model.config, attr, new_id)

        gen_cfg = getattr(model, "generation_config", None)
        if gen_cfg is not None:
            old_gen_id = getattr(gen_cfg, attr, None)
            if old_gen_id is not None:
                new_id = _remap_token_id(old_gen_id, old_tokenizer, new_tokenizer)
                if new_id is None:
                    new_id = getattr(new_tokenizer, attr, None)
                setattr(gen_cfg, attr, new_id)


def align_vocab_size(target_vocab_size, multiple=256):
    aligned = max(multiple, round(target_vocab_size / multiple) * multiple)
    if aligned != target_vocab_size:
        print(
            f"Adjusted target_vocab_size: {target_vocab_size:,} -> {aligned:,} "
            f"(aligned to multiple of {multiple})"
        )
    return aligned


def vocab_trim(cfg, device, dataset, output_path=None, wandb_run=None):
    model_path = cfg["model"]
    vocab_cfg = cfg["prune"]["vocab_trim"]
    if not vocab_cfg.get("enabled", True):
        print("vocab_trim is disabled in config; skipping.")
        return None

    target_vocab_size = align_vocab_size(vocab_cfg["target_vocab_size"])
    pruner_path = vocab_cfg.get("pruner_path")

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    base_vocab_size = len(tokenizer)

    if pruner_path is not None:
        print(f"Loading precomputed pruner from: {pruner_path}")
        pruner = PretrainedPruner.load(pruner_path)
    else:
        train_docs = list(dataset["text"])
        pruner = LeafFrequencyPruner()
        pruner.train(tokenizer, train_docs)

    n_tokens = base_vocab_size - target_vocab_size
    if n_tokens <= 0:
        print(
            f"Target vocab size ({target_vocab_size:,}) >= base vocab size "
            f"({base_vocab_size:,}); nothing to prune."
        )
        return None

    pruner.prune(tokenizer, n_tokens)
    trimmed_vocab_size = len(tokenizer)

    print(f"Base vocab size:    {base_vocab_size:,}")
    print(
        f"Trimmed vocab size: {trimmed_vocab_size:,} "
        f"(-{base_vocab_size - trimmed_vocab_size:,}, "
        f"{(1 - trimmed_vocab_size / base_vocab_size) * 100:.1f}% reduction)"
    )

    prune_lm_head(model_path, tokenizer, device, output_path, wandb_run)

    if output_path is not None and pruner_path is None:
        output_dir = Path(output_path)
        pruner.save(output_dir / "leaf_freq.json")

    return tokenizer


def prune_lm_head(model_path, new_tokenizer, device, output_path=None, wandb_run=None):
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
    )
    original_tokenizer = AutoTokenizer.from_pretrained(model_path)

    base_total_params = get_num_parameters(model)
    base_emb_params, base_tied = _get_embedding_stats(model)
    tie_label = "tied" if base_tied else "emb + lm_head, untied"
    print(f"Base model size:        {_format_params(base_total_params)}")
    print(
        f"Base embedding weights: {_format_params(base_emb_params)} "
        f"({tie_label}, {base_emb_params / base_total_params * 100:.1f}% of model)"
    )

    changes = modify_embeddings(
        model,
        old_tokenizer=original_tokenizer,
        new_tokenizer=new_tokenizer,
        init_method="mean_of_constituents",
        ignore_size_mismatch=True,
    )
    _sync_special_token_ids(model, original_tokenizer, new_tokenizer)

    pruned_total_params = get_num_parameters(model)
    pruned_emb_params, pruned_tied = _get_embedding_stats(model)
    pruned_tie_label = "tied" if pruned_tied else "emb + lm_head, untied"
    print(
        f"Pruned model size:      {_format_params(pruned_total_params)} "
        f"({(1 - pruned_total_params / base_total_params) * 100:.1f}% reduction)"
    )
    print(
        f"Pruned embedding weights: {_format_params(pruned_emb_params)} "
        f"({pruned_tie_label}, {pruned_emb_params / pruned_total_params * 100:.1f}% of model)"
    )

    if output_path:
        model.save_pretrained(output_path)
        new_tokenizer.save_pretrained(output_path)
        write_json(changes, os.path.join(output_path, "embedding_changes.json"))
