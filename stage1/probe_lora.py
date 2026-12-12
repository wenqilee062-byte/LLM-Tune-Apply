"""Check the installed training stack with one audited sample and no optimizer."""

import argparse
import json
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


from evaluate import environment, save_json
from protocol import COURSE_ROOT, training_encoding


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(42)
    model_path = COURSE_ROOT / "models" / "Qwen2.5-0.5B"
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, use_safetensors=True, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to("cuda")
    config = LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16, lora_dropout=0.05,
                        target_modules=["q_proj", "v_proj"], bias="none")
    model = get_peft_model(base, config)
    model.train()
    with (COURSE_ROOT / "train" / "initial_train.jsonl").open(encoding="utf-8-sig") as source:
        sample = json.loads(next(source))
    encoded = training_encoding(tokenizer, sample["messages"])
    batch = {key: torch.tensor([value], device="cuda") for key, value in encoded.items()}
    loss = model(**batch, use_cache=False).loss
    assert loss.isfinite().item()
    loss.backward()
    trainable, total = model.get_nb_trainable_parameters()
    gradients = [param.grad for param in model.parameters() if param.requires_grad]
    assert all(grad is not None and grad.isfinite().all().item() for grad in gradients)
    assert any(grad.abs().max().item() > 0 for grad in gradients)
    result = {
        "purpose": "single-example forward and backward environment probe",
        "seed": 42,
        "training_export_line_1based": 1,
        "optimizer_steps": 0,
        "environment": environment(),
        "gpu": torch.cuda.get_device_name(),
        "r": config.r,
        "lora_alpha": config.lora_alpha,
        "target_modules": sorted(config.target_modules),
        "dropout": config.lora_dropout,
        "supervised_tokens": sum(token != -100 for token in encoded["labels"]),
        "loss": loss.item(),
        "trainable_parameters": trainable,
        "total_parameters": total,
        "trainable_ratio": trainable / total,
        "all_trainable_gradients_finite": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, result)
    print(f"LoRA forward/backward passed with {trainable:,} trainable parameters.")


if __name__ == "__main__":
    main()
