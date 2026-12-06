from datasets import load_dataset, concatenate_datasets
from huggingface_hub import HfApi
from datasets import get_dataset_config_names, load_dataset, Dataset


def load_cosmopedia_v2(num_samples, eval_ds_ratio=None, seed=42):
    # Loads with streaming to avoid downloading the entire dataset.
    dataset_name = "HuggingFaceTB/smollm-corpus"
    subset = "cosmopedia-v2"

    ds = load_dataset(
        dataset_name,
        subset,
        split="train",
        streaming=True,
    )
    ds = ds.shuffle(seed=seed).take(num_samples)
    
    # From iterable dataset (streaming) to normal dataset
    ds = Dataset.from_list(list(ds))
    ds = ds.remove_columns(
        [col for col in ds.column_names if col != "text"]
    )

    train_ds, eval_ds = (None, None)

    if eval_ds_ratio:
        ds = ds.train_test_split(
            test_size=eval_ds_ratio,
            seed=seed
        )
        train_ds = ds["train"]
        eval_ds = ds["test"]

    else:
        train_ds = ds

    dataset_info = {
        "dataset_name": dataset_name,
        "subset": subset,
        "num_samples": num_samples,
        "train_ds_length": len(train_ds),
        "eval_ds_length": len(eval_ds) if eval_ds else 0,
        "seed": seed
    }
    return train_ds, eval_ds, dataset_info


def load_tiny_stories(num_samples, eval_ds_ratio=None, seed=42):
    dataset_name = "roneneldan/TinyStories"
    ds = load_dataset(
        dataset_name,
        split="train",
        streaming=True,
    )
    ds = ds.shuffle(seed=seed).take(num_samples)
    
    # From iterable dataset (streaming) to normal dataset
    ds = Dataset.from_list(list(ds))
    ds = ds.remove_columns(
        [col for col in ds.column_names if col != "text"]
    )

    train_ds, eval_ds = (None, None)
    if eval_ds_ratio:
        ds = ds.train_test_split(
            test_size=eval_ds_ratio,
            seed=seed,
        )
        train_ds = ds["train"]
        eval_ds = ds["test"]

    else:
        train_ds = ds

    dataset_info = {
        "dataset_name": dataset_name,
        "num_samples": num_samples,
        "eval_ds_ratio": eval_ds_ratio,
        "train_ds_length": len(train_ds),
        "eval_ds_length": len(eval_ds) if eval_ds else 0,
        "seed": seed
    }

    return train_ds, eval_ds, dataset_info


def load_gigaverbo_v2_synth(num_samples, eval_ds_ratio=None, seed=42):
    # Loads with streaming to avoid downloading the entire dataset.
    dataset_name = "Polygl0t/gigaverbo-v2-synth"

    ds = load_dataset(
        dataset_name,
        split="train",
        streaming=True,
    )
    ds = ds.shuffle(seed=seed).take(num_samples)
    
    # From iterable dataset (streaming) to normal dataset
    ds = Dataset.from_list(list(ds))
    ds = ds.remove_columns(
        [col for col in ds.column_names if col != "text"]
    )

    train_ds, eval_ds = (None, None)
    if eval_ds_ratio:
        ds = ds.train_test_split(
            test_size=eval_ds_ratio,
            seed=seed,
        )
        train_ds = ds["train"]
        eval_ds = ds["test"]

    else:
        train_ds = ds

    dataset_info = {
        "dataset_name": dataset_name,
        "num_samples": num_samples,
        "eval_ds_ratio": eval_ds_ratio,
        "train_ds_length": len(train_ds),
        "eval_ds_length": len(eval_ds) if eval_ds else 0,
        "seed": seed
    }

    return train_ds, eval_ds, dataset_info


def load_wikipedia_pt(num_samples, eval_ds_ratio=None, seed=42):
    # Loads with streaming to avoid downloading the entire dataset.
    dataset_name = "TucanoBR/wikipedia-PT"

    ds = load_dataset(
        dataset_name,
        split="train",
        streaming=True,
    )
    ds = ds.shuffle(seed=seed).take(num_samples)
    
    # From iterable dataset (streaming) to normal dataset
    ds = Dataset.from_list(list(ds))
    ds = ds.remove_columns(
        [col for col in ds.column_names if col != "text"]
    )

    train_ds, eval_ds = (None, None)
    if eval_ds_ratio:
        ds = ds.train_test_split(
            test_size=eval_ds_ratio,
            seed=seed
        )
        train_ds = ds["train"]
        eval_ds = ds["test"]

    else:
        train_ds = ds

    dataset_info = {
        "dataset_name": dataset_name,
        "num_samples": num_samples,
        "eval_ds_ratio": eval_ds_ratio,
        "train_ds_length": len(train_ds),
        "eval_ds_length": len(eval_ds) if eval_ds else 0,
        "seed": seed
    }

    return train_ds, eval_ds, dataset_info


def load_cosmopedia_distill(samples_per_subset, eval_ds_ratio=None, seed=42):
    # Loads with streaming to avoid downloading the entire dataset.
    dataset_name = "HuggingFaceTB/cosmopedia"
    subsets = ["stories", "wikihow", "openstax", "web_samples_v1"]

    ds_subsets = []
    for subset in subsets:
        ds = load_dataset(
            dataset_name,
            subset,
            split="train",
            streaming=True,
        )
        ds = ds.shuffle(seed=seed).take(samples_per_subset)
        ds_subsets.append(ds)
    ds = concatenate_datasets(ds_subsets)
    
    # From iterable dataset (streaming) to normal dataset
    ds = Dataset.from_list(list(ds))
    ds = ds.remove_columns(
        [col for col in ds.column_names if col != "text"]
    )

    train_ds, eval_ds = (None, None)

    if eval_ds_ratio:
        ds = ds.train_test_split(
            test_size=eval_ds_ratio,
            seed=seed
        )
        train_ds = ds["train"]
        eval_ds = ds["test"]

    else:
        train_ds = ds

    dataset_info = {
        "dataset_name": dataset_name,
        "subsets": subsets,
        "samples_per_subset": samples_per_subset,
        "train_ds_length": len(train_ds),
        "eval_ds_length": len(eval_ds) if eval_ds else 0,
        "seed": seed
    }
    return train_ds, eval_ds, dataset_info


def load_wikitext_pruning(num_samples):
    ds = load_dataset(
        "Salesforce/wikitext", "wikitext-2-v1",
        split="train",
    )
    ds = ds.filter(
        lambda example: example["text"] is not None
        and len(example["text"].strip()) > 0
    )
    ds = ds.shuffle().select(range(num_samples))
    ds = ds.remove_columns(
        [col for col in ds.column_names if col != "text"]
    )
    return ds


def load_lambada_depth_pruning(num_samples): 
    ds = load_dataset(
        "cimec/lambada",
        split="train",
    )
    ds = ds.filter(
        lambda example: example["text"] is not None
        and len(example["text"].strip()) > 0
    )
    ds = ds.shuffle().select(range(num_samples))

    ds = ds.remove_columns(
        [col for col in ds.column_names if col != "text"]
    )

    return ds


def load_winogrande_depth_pruning(num_samples):
    ds = load_dataset(
        "allenai/winogrande", "winogrande_xl",
        split="train",
    )
    ds = ds.shuffle().select(range(num_samples))

    def format_ds(example):
        option1 = example["option1"]
        option2 = example["option2"]
        answer = example["answer"]
        answer_text = option1 if answer == "1" else option2

        example["text"] = (
            f"sentence: {example['sentence']}\n"
            f"option 1: {option1}\n"
            f"option 2: {option2}\n"
            f"answer: {answer}. {answer_text}"
        )
        return example

    ds = ds.map(format_ds)

    ds = ds.remove_columns(
        [col for col in ds.column_names if col != "text"]
    )

    return ds


def load_xwinograd_pt_depth_pruning(num_samples):
    ds = load_dataset(
        "Muennighoff/xwinograd", "pt",
        split="train",
    )
    ds = ds.shuffle().select(range(num_samples))

    def format_ds(example):
        option1 = example["option1"]
        option2 = example["option2"]
        answer = example["answer"]
        answer_text = option1 if answer == "1" else option2

        example["text"] = (
            f"sentence: {example['sentence']}\n"
            f"option 1: {option1}\n"
            f"option 2: {option2}\n"
            f"answer: {answer}. {answer_text}"
        )
        return example

    ds = ds.map(format_ds)

    ds = ds.remove_columns(
        [col for col in ds.column_names if col != "text"]
    )

    return ds


def load_alpaca(num_samples):
    ds = load_dataset(
        "tatsu-lab/alpaca",
        split="train",
    )
    ds = ds.filter(
        lambda example: example["text"] is not None
        and len(example["text"].strip()) > 0
    )
    ds = ds.shuffle().select(range(num_samples))

    ds = ds.remove_columns(
        [col for col in ds.column_names if col != "text"]
    )

    return ds


if __name__ == """__main__""":
    ds = load_gigaverbo_v2_synth_distill(5)
    ds2 = load_wikipedia_pt(10)
    breakpoint()
