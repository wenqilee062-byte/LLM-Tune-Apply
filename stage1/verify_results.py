"""Replay a completed run's judgments offline using the original course files."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from evaluate import by_id, load_examples, summarize
from protocol import COURSE_ROOT, DECODER, equal_json, read_jsonl, score, to_json


def inspect_objects(predictions, examples):
    """Read single-object prefixes for error analysis without changing any verdict."""
    groups = defaultdict(list)
    trailing = defaultdict(list)
    for sample_id, row in predictions.items():
        raw = row["raw_output"].lstrip()
        if not raw.startswith("{"):
            continue
        try:
            obj, end = DECODER.raw_decode(raw)
        except (ValueError, RecursionError):
            groups["unparseable"].append(sample_id)
            continue
        outcome = score(to_json([obj]), examples[sample_id]["expected"])["outcome"]
        groups[outcome].append(sample_id)
        tail = raw[end:].strip().removesuffix("<|endoftext|>").removesuffix("<|im_end|>")
        if tail.strip():
            trailing[outcome].append(sample_id)
    report = {
        "object_prefixes": sum(map(len, groups.values())),
        "counts": {key: len(ids) for key, ids in groups.items()},
        "first_object_ids": groups,
        "trailing_text_ids": trailing,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--inspect-objects", action="store_true", help="Dev-only diagnostic")
    parser.add_argument("--object-report", type=Path, help="Save dev diagnostics to a new JSON file")
    parser.add_argument("--benchmark", type=Path, default=COURSE_ROOT / "benchmark")
    args = parser.parse_args()
    directory = args.run_directory
    metadata = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    if metadata["status"] != "complete":
        raise ValueError("The run did not finish")
    examples, hashes = load_examples(args.benchmark, metadata["split"], metadata["limit"])
    if hashes != metadata["benchmark_sha256"]:
        raise ValueError("Course file checksums differ")
    examples = by_id(examples)
    predictions = by_id(read_jsonl(directory / "predictions.jsonl"))
    if examples.keys() != predictions.keys() or len(predictions) != metadata["expected_examples"]:
        raise ValueError("Predictions do not cover exactly the requested sample IDs")
    for sample_id, row in predictions.items():
        example = examples[sample_id]
        verdict = score(row["raw_output"], example["expected"])
        if metadata.get("export") == "predictions_only":
            example = {key: example[key] for key in ("id", "index", "category")}
        for key, value in (example | verdict).items():
            if not equal_json(row[key], value):
                raise ValueError(f"{sample_id}: saved {key} differs from replay")
    summary = summarize(list(predictions.values()))
    if summary != json.loads((directory / "summary.json").read_text(encoding="utf-8")):
        raise ValueError("Saved summary differs from replay")
    print(f"{len(predictions)} per-question judgments and the summary were reproduced.")
    if args.inspect_objects or args.object_report:
        if metadata["split"] != "dev":
            parser.error("Object inspection is limited to dev")
        report = inspect_objects(predictions, examples)
        if args.object_report:
            with args.object_report.open("x", encoding="utf-8", newline="\n") as output:
                json.dump(report, output, indent=2, sort_keys=True)
                output.write("\n")


if __name__ == "__main__":
    main()
