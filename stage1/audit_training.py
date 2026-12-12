"""Verify the course training exports and preserve one encoded training example."""

import argparse
import csv
import json
from itertools import zip_longest
from pathlib import Path

from transformers import AutoTokenizer

from evaluate import save_json, sha256
from protocol import COURSE_ROOT, TURN_END, read_jsonl, render_prompt, training_encoding


SPLITS = {"initial_train": 2000, "validation": 200, "extension_pool": 57758}


def audit_exports(train):
    splits = {}
    seen_rows = set()
    first_sample = None
    for split, expected_size in SPLITS.items():
        data_file = train / f"{split}.jsonl"
        ids_file = train / f"{split}_ids.csv"
        size = 0
        with data_file.open(encoding="utf-8-sig") as data, ids_file.open(
            encoding="utf-8-sig", newline=""
        ) as trace:
            for size, (line, row) in enumerate(zip_longest(data, csv.DictReader(trace)), 1):
                if not line or not row or int(row["line_1based"]) != size:
                    raise ValueError(f"Export-to-CSV alignment failed at {split}:{size}")
                source_row = int(row["row_index"])
                if source_row < 0 or source_row in seen_rows or not row["source_id"]:
                    raise ValueError(f"Invalid or duplicate source row at {split}:{size}")
                seen_rows.add(source_row)
                if split == "initial_train" and size == 1:
                    first_sample = {"source": row, **json.loads(line)}
        if size != expected_size:
            raise ValueError(f"{split} has {size} rows (expected {expected_size})")
        splits[split] = {
            "rows": size,
            "data_sha256": sha256(data_file),
            "ids_sha256": sha256(ids_file),
        }
    return splits, first_sample


def audit_token_lengths(tokenizer, train, split):
    lengths = []
    supervised = 0
    for index, row in enumerate(read_jsonl(train / f"{split}.jsonl"), 1):
        try:
            encoded = training_encoding(tokenizer, row["messages"])
        except ValueError as error:
            raise ValueError(f"Cannot encode {split}:{index}") from error
        lengths.append(len(encoded["input_ids"]))
        supervised += len(encoded["labels"]) - encoded["labels"].count(-100)
    return {
        "encoded_rows": len(lengths),
        "min_sequence_tokens": min(lengths),
        "max_sequence_tokens": max(lengths),
        "supervised_tokens": supervised,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=COURSE_ROOT / "train")
    parser.add_argument("--model", type=Path, default=COURSE_ROOT / "models" / "Qwen2.5-0.5B")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    splits, sample = audit_exports(args.train)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    encoding = training_encoding(tokenizer, sample["messages"])
    prefix_tokens = encoding["labels"].count(-100)
    target_ids = encoding["labels"][prefix_tokens:]
    target_text = tokenizer.decode(target_ids, clean_up_tokenization_spaces=False)
    system, user, assistant = (message["content"] for message in sample["messages"])
    assert tokenizer.decode(
        encoding["input_ids"][:prefix_tokens], clean_up_tokenization_spaces=False
    ) == render_prompt(system, user)
    assert target_text == assistant + TURN_END
    assert target_ids[-1] == tokenizer.convert_tokens_to_ids(TURN_END)
    for split in ("initial_train", "validation"):
        splits[split].update(audit_token_lengths(tokenizer, args.train, split))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, {
        "splits": splits,
        "disjoint_source_rows": True,
        "sample": {
            **sample,
            "masked_prefix_tokens": prefix_tokens,
            "supervised_tokens": len(target_ids),
            "end_token": TURN_END,
            "end_token_id": target_ids[-1],
            "decoded_supervision": target_text,
            "encoded": encoding,
        },
    })
    print(f"Verified {sum(value['rows'] for value in splits.values())} traceable rows")
    print(f"Sample: {prefix_tokens} masked tokens, {len(target_ids)} supervised tokens")


if __name__ == "__main__":
    main()
