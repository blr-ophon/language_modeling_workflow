from datasets import load_dataset, concatenate_datasets


def load_wikitext_pruning(calibration_samples):
    ds = load_dataset(
        "Salesforce/wikitext", "wikitext-2-v1",
        split="train",
    )
    ds = ds.filter(
        lambda example: example["text"] is not None
        and len(example["text"].strip()) > 0
    )
    ds = ds.shuffle(seed=42).select(range(calibration_samples))
    ds = ds.remove_columns(
        [col for col in ds.column_names if col != "text"]
    )
    return ds


def load_lambada_depth_pruning(calibration_samples): 
    ds = load_dataset(
        "cimec/lambada",
        split="train",
    )
    ds = ds.filter(
        lambda example: example["text"] is not None
        and len(example["text"].strip()) > 0
    )
    ds = ds.shuffle(seed=42).select(range(calibration_samples))

    ds = ds.remove_columns(
        [col for col in ds.column_names if col != "text"]
    )

    return ds


def load_winogrande_depth_pruning(calibration_samples):
    ds = load_dataset(
        "allenai/winogrande", "winogrande_xl",
        split="train",
    )
    ds = ds.shuffle(seed=42).select(range(calibration_samples))

    def format_ds(example):
        option1 = example["option1"]
        option2 = example["option2"]
        answer = example["answer"]
        answer_text = option1 if answer == "1" else option2

        example["text"] = (
            f"sentence: {example["sentence"]}\n"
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


def load_xwinograd_pt_depth_pruning(calibration_samples):
    ds = load_dataset(
        "Muennighoff/xwinograd", "pt",
        split="train",
    )
    ds = ds.shuffle(seed=42).select(range(calibration_samples))

    def format_ds(example):
        option1 = example["option1"]
        option2 = example["option2"]
        answer = example["answer"]
        answer_text = option1 if answer == "1" else option2

        example["text"] = (
            f"sentence: {example["sentence"]}\n"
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


def load_alpaca(calibration_samples):
    ds = load_dataset(
        "tatsu-lab/alpaca",
        split="train",
    )
    ds = ds.filter(
        lambda example: example["text"] is not None
        and len(example["text"].strip()) > 0
    )
    ds = ds.shuffle(seed=42).select(range(calibration_samples))

    ds = ds.remove_columns(
        [col for col in ds.column_names if col != "text"]
    )

    return ds


if __name__ == """__main__""":
    ds = load_wikitext_pruning(100)
    breakpoint()
