from torch.utils.data import DataLoader
from transformers import DataCollatorWithPadding


def build_pruning_dataloader(dataset, tokenizer, batch_size, max_length, shuffle=True):
    """Tokenize a text dataset and wrap it in a padded DataLoader for pruning."""
    def tokenize_example(example):
        return tokenizer(
            example["text"],
            truncation=True,
            max_length=max_length,
        )

    tokenized_ds = dataset.map(
        tokenize_example,
        remove_columns=dataset.column_names,
    )
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    return DataLoader(
        tokenized_ds,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collator,
    )
