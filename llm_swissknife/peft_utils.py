from transformers import BitsAndBytesConfig, AutoModelForCausalLM, AutoTokenizer
import torch
from peft import PeftModel, LoraConfig, get_peft_model, prepare_model_for_kbit_training

# TODO: load_peft_model assumes model is either in bf16 or fp16.
#       Will break for pre-quantized models or fp32 models


def load_peft_model(
    model_path,
    adapter_path,
    is_bf16,
    max_length,
    load_in_4bit,
    peft_config=None,
    is_trainable=False,
    use_unsloth=False,
    use_unsloth_gradient_checkpointing=True,
):
    """
    Load an existing PEFT adapter or create a new one.
    """

    dtype = torch.bfloat16 if is_bf16 else torch.float16

    if use_unsloth:
        from unsloth import FastLanguageModel

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_path,
            max_seq_length=max_length,
            dtype=None,
            load_in_4bit=load_in_4bit,
        )
        # Multimodal models (e.g. Qwen3.5) return a Processor; unwrap the text tokenizer
        tokenizer = getattr(tokenizer, "tokenizer", tokenizer)

        if adapter_path:
            model.load_adapter(
                adapter_path,
                is_trainable=is_trainable,
            )

            print(f"Loaded existing adapter: {adapter_path}")

        elif peft_config is not None:

            model = FastLanguageModel.get_peft_model(
                model,
                r=peft_config["lora_rank"],
                target_modules=peft_config["target_modules"],
                lora_alpha=peft_config["lora_alpha"],
                lora_dropout=0,
                bias="none",
                use_gradient_checkpointing="unsloth" if use_unsloth_gradient_checkpointing else False,
                use_rslora=peft_config.get("use_rslora", False),
            )

        else:
            raise ValueError(
                "Provide either an adapter_path or a peft_config"
            )

    else:

        bnb_config = None

        if load_in_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )

        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=bnb_config,
            torch_dtype=dtype,
            device_map="auto",
        )

        tokenizer = AutoTokenizer.from_pretrained(model_path)

        if adapter_path:

            model = PeftModel.from_pretrained(
                model,
                adapter_path,
                is_trainable=is_trainable,
            )

            print(f"Loaded existing adapter: {adapter_path}")

        elif peft_config is not None:

            model = prepare_model_for_kbit_training(model)

            lora_cfg = LoraConfig(
                r=peft_config["lora_rank"],
                lora_alpha=peft_config["lora_alpha"],
                target_modules=peft_config["target_modules"],
                lora_dropout=0.0,
                bias="none",
                task_type="CAUSAL_LM",
                use_rslora=peft_config.get("use_rslora", False),
            )

            model = get_peft_model(model, lora_cfg)

        else:
            raise ValueError(
                "Provide either an adapter_path or a peft_config"
            )

    return model, tokenizer


def merge_peft_adapter(model_path, adapter_path, output_path):
    """
    Merge adapter into full model.
    """
    base_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
    )

    peft_model = PeftModel.from_pretrained(
        base_model,
        adapter_path,
    )

    merged_model = peft_model.merge_and_unload()

    # Save merged model
    merged_model.save_pretrained(
        output_path,
        safe_serialization=True,
    )

    # Save tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.save_pretrained(output_path)
