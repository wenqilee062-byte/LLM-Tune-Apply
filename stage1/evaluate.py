"""Generate and score tool calls using the shared three-stage protocol."""

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from collections import Counter
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from protocol import (
    ASSISTANT_START,
    CATEGORIES,
    COURSE_ROOT,
    DECODING,
    OUTCOMES,
    TURN_END,
    benchmark_prompt,
    expected_calls,
    read_jsonl,
    score,
    to_json,
)


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def save_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def by_id(rows):
    index = {row["id"]: row for row in rows}
    if len(index) != len(rows):
        raise ValueError("Duplicate benchmark IDs")
    return index


def load_examples(benchmark, split, limit):
    partition = "test" if split == "test" else "dev"
    questions_file = benchmark / f"{partition}_questions.jsonl"
    answers_file = benchmark / f"{partition}_answers.jsonl"
    system_file = benchmark / "system_prompt.txt"
    format_file = benchmark / "user_message_format.txt"
    source_files = [questions_file, answers_file, system_file, format_file]
    questions = by_id(read_jsonl(questions_file))
    answers = by_id(read_jsonl(answers_file))
    if questions.keys() != answers.keys():
        raise ValueError("Question and answer IDs differ")
    ids = list(questions)
    if split == "quick100":
        quick_file = benchmark / "quick100_ids.csv"
        source_files.append(quick_file)
        with quick_file.open(encoding="utf-8-sig", newline="") as source:
            ids = list(by_id(list(csv.DictReader(source))))
    if limit is not None:
        ids = ids[:limit]
    system = system_file.read_text(encoding="utf-8-sig").rstrip("\n")
    user_format = format_file.read_text(encoding="utf-8-sig").rstrip("\n")
    examples = []
    for index, sample_id in enumerate(ids, 1):
        question = questions[sample_id]
        category = sample_id.rsplit("_", 1)[0]
        if category not in CATEGORIES:
            raise ValueError(f"Unknown category for {sample_id}")
        ground_truth = answers[sample_id]["ground_truth"]
        examples.append({
            "index": index,
            "id": sample_id,
            "category": category,
            "prompt": benchmark_prompt(question, system, user_format),
            "ground_truth": ground_truth,
            "expected": expected_calls(question, ground_truth),
        })
    return examples, {path.name: sha256(path) for path in source_files}


def summarize(rows):
    def stats(records):
        counts = Counter(row["outcome"] for row in records)
        return {
            "n": len(records),
            **{outcome: counts[outcome] for outcome in OUTCOMES},
            "accuracy": counts["correct"] / len(records) if records else None,
        }

    return {
        "overall": stats(rows),
        "by_category": {
            category: stats([row for row in rows if row["category"] == category])
            for category in CATEGORIES
        },
        "by_detail": dict(sorted(Counter(
            row["detail"] for row in rows if row["detail"] is not None
        ).items())),
        "by_stop": dict(Counter(row["stop_reason"] for row in rows)),
    }


def environment():
    packages = {}
    for name in ("torch", "transformers", "tokenizers", "safetensors", "peft",
                 "accelerate", "huggingface-hub"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {"os": platform.platform(), "python": platform.python_version(), **packages}


def generation_tail(tokens, stops):
    for index, token in enumerate(tokens):
        if token in stops:
            return tokens[:index + 1], stops[token]
    return tokens, "max_new_tokens"


def evaluate(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    start = time.perf_counter()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in this Python environment")
    if args.device == "cpu":
        torch.set_num_threads(args.cpu_threads)
    dtype = torch.bfloat16
    if args.device == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("The shared evaluation configuration requires BF16 support")

    examples, sources = load_examples(args.benchmark, args.split, args.limit)
    if not examples:
        raise ValueError("No examples selected")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.padding_side = "left"
    stops = {tokenizer.eos_token_id: "model_eos",
             tokenizer.convert_tokens_to_ids(TURN_END): "assistant_end"}
    if None in stops or len(stops) != 2 or tokenizer.encode(TURN_END, add_special_tokens=False) != [
        tokenizer.convert_tokens_to_ids(TURN_END)
    ]:
        raise ValueError("Expected the Qwen Base EOS and ChatML end tokens")
    tokenizer.pad_token = tokenizer.eos_token
    for example in examples:
        if not example["prompt"].endswith(ASSISTANT_START):
            raise ValueError("Assistant generation start is missing")
        example["input_ids"] = tokenizer.encode(example["prompt"], add_special_tokens=False)

    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, use_safetensors=True, torch_dtype=dtype,
        attn_implementation="sdpa",
    ).to(args.device)
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter, local_files_only=True)
    model.eval()
    if max(len(row["input_ids"]) for row in examples) + DECODING["max_new_tokens"] > (
        model.config.max_position_embeddings
    ):
        raise ValueError("At least one example exceeds the model context window")
    generation = GenerationConfig(
        **DECODING, eos_token_id=list(stops), pad_token_id=tokenizer.pad_token_id,
        use_cache=True,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    fingerprints = {
        path.name: sha256(path) for path in sorted(args.model.iterdir())
        if path.is_file() and path.suffix in {".json", ".txt", ".safetensors"}
    }
    adapter_files = {
        path.name: sha256(path) for path in sorted(args.adapter.iterdir())
        if path.is_file() and path.suffix in {".json", ".safetensors"}
    } if args.adapter else None
    metadata = {
        "started": datetime.now().astimezone().isoformat(),
        "split": args.split,
        "expected_examples": len(examples),
        "limit": args.limit,
        "model": str(args.model.resolve()),
        "model_sha256": fingerprints,
        "adapter": str(args.adapter.resolve()) if args.adapter else None,
        "adapter_sha256": adapter_files,
        "benchmark_sha256": sources,
        "script_sha256": {
            name: sha256(Path(__file__).with_name(name)) for name in ("evaluate.py", "protocol.py")
        },
        "batch_size": args.batch_size,
        "device": args.device,
        "dtype": str(dtype),
        "attention": "sdpa",
        "environment": environment(),
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "stop_tokens": stops,
        "decoding": DECODING,
        "model_load_and_setup_seconds": round(time.perf_counter() - start, 3),
        "status": "running",
    }
    save_json(args.output / "run.json", metadata)
    inference_start = time.perf_counter()
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    rows = []
    examples.sort(key=lambda row: len(row["input_ids"]))
    with torch.inference_mode(), (args.output / "predictions.jsonl").open(
        "w", encoding="utf-8", newline="\n"
    ) as destination:
        for offset in range(0, len(examples), args.batch_size):
            batch = examples[offset:offset + args.batch_size]
            batch_inputs = tokenizer.pad(
                {"input_ids": [row["input_ids"] for row in batch]},
                padding=True, return_attention_mask=True, return_tensors="pt",
            ).to(args.device)
            input_width = batch_inputs.input_ids.shape[1]
            outputs = model.generate(**batch_inputs, generation_config=generation)
            for example, output in zip(batch, outputs[:, input_width:].tolist()):
                tokens, stop = generation_tail(output, stops)
                raw = tokenizer.decode(tokens, skip_special_tokens=False,
                                       clean_up_tokenization_spaces=False)
                verdict = score(raw, example["expected"])
                row = {
                    **{key: value for key, value in example.items() if key != "input_ids"},
                    "prompt_tokens": len(example["input_ids"]),
                    "generated_token_ids": tokens,
                    "stop_reason": stop,
                    "raw_output": raw,
                    **verdict,
                }
                destination.write(to_json(row) + "\n")
                rows.append(row)
            destination.flush()
            print(f"{len(rows)}/{len(examples)}", flush=True)

    save_json(args.output / "summary.json", summarize(rows))
    metadata.update({
        "status": "complete",
        "finished": datetime.now().astimezone().isoformat(),
        "inference_seconds": round(time.perf_counter() - inference_start, 3),
        "peak_cuda_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 2)
        if args.device == "cuda" else None,
        "peak_cuda_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 2)
        if args.device == "cuda" else None,
    })
    save_json(args.output / "run.json", metadata)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive number")
    return number


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=COURSE_ROOT / "benchmark")
    parser.add_argument("--model", type=Path, default=COURSE_ROOT / "models" / "Qwen2.5-0.5B")
    parser.add_argument("--adapter", type=Path, help="Optional locally trained PEFT adapter")
    parser.add_argument("--split", choices=["quick100", "dev", "test"], required=True)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--limit", type=positive_int, help="Use only for debugging")
    parser.add_argument("--batch-size", type=positive_int, default=16)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--cpu-threads", type=positive_int, default=6)
    evaluate(parser.parse_args())
