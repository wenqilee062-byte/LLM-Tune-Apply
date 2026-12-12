"""Shared prompt construction, training encoding, and offline course scoring."""

import json
import math
import re
from collections import Counter
from pathlib import Path


COURSE_ROOT = Path(__file__).resolve().parents[2]
CATEGORIES = ("simple", "multiple", "parallel", "parallel_multiple", "irrelevance")
OUTCOMES = ("correct", "format", "tool", "arguments", "count", "irrelevance")
SYSTEM_START = "<|im_start|>system\n"
USER_START = "<|im_start|>user\n"
ASSISTANT_START = "<|im_start|>assistant\n"
TURN_END = "<|im_end|>"
DECODING = {"do_sample": False, "num_beams": 1, "max_new_tokens": 256}


def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as source:
        return [json.loads(line) for line in source]


def to_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def render_prompt(system, user):
    return f"{SYSTEM_START}{system}{TURN_END}\n{USER_START}{user}{TURN_END}\n{ASSISTANT_START}"


def benchmark_prompt(question, system, user_format):
    [[message]] = question["question"]
    if message["role"] != "user":
        raise ValueError(f'{question["id"]} does not contain a single user message')
    replacements = {
        "<原始工具定义数组的紧凑JSON序列化>": to_json(question["function"]),
        "<原始query，不改写>": message["content"],
    }
    for marker in replacements:
        if user_format.count(marker) != 1:
            raise ValueError(f"Expected one {marker!r} in the course template")
    pattern = "|".join(re.escape(marker) for marker in replacements)
    user = re.sub(pattern, lambda match: replacements[match.group()], user_format)
    return render_prompt(system, user)


def training_encoding(tokenizer, messages):
    """Mask the whole prefix and supervise the assistant target and one end token."""
    if [message["role"] for message in messages] != ["system", "user", "assistant"]:
        raise ValueError("Expected system, user, and assistant roles in this order")
    system, user, answer = (message["content"] for message in messages)
    calls, issue = parse_prediction(answer)
    if issue or calls != json.loads(answer):
        raise ValueError(f"Invalid training target: {issue}")
    prompt = render_prompt(system, user)
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    target_ids = tokenizer.encode(answer + TURN_END, add_special_tokens=False)
    if (
        tokenizer.decode(target_ids, clean_up_tokenization_spaces=False) != answer + TURN_END
        or tokenizer.encode(prompt + answer + TURN_END, add_special_tokens=False)
        != prompt_ids + target_ids
    ):
        raise ValueError("Assistant target or token boundary failed round-trip")
    return {
        "input_ids": prompt_ids + target_ids,
        "labels": [-100] * len(prompt_ids) + target_ids,
        "attention_mask": [1] * (len(prompt_ids) + len(target_ids)),
    }


def reject_constant(value):
    raise ValueError(f"Non-JSON constant {value}")


def finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"JSON number outside finite float range: {value}")
    return number


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


DECODER = json.JSONDecoder(
    parse_constant=reject_constant, parse_float=finite_float, object_pairs_hook=unique_object
)


def parse_prediction(output):
    prefix = output.lstrip()
    if not prefix:
        return None, "empty_output"
    if not prefix.startswith("["):
        return None, "no_array_at_start"
    try:
        calls, _ = DECODER.raw_decode(prefix)
    except (ValueError, RecursionError):
        return None, "invalid_or_incomplete_array"
    for call in calls:
        if (
            not isinstance(call, dict)
            or not isinstance(call.get("name"), str)
            or not isinstance(call.get("arguments"), dict)
        ):
            return None, "invalid_call_schema"
    return calls, None


def equal_json(left, right):
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            equal_json(left[key], right[key]) for key in left
        )
    if isinstance(left, list):
        return len(left) == len(right) and all(
            equal_json(a, b) for a, b in zip(left, right)
        )
    return left == right


def reference_name(name, catalog):
    if name in catalog:
        return name
    matches = [offered for offered in catalog if offered.rsplit(".", 1)[-1] == name]
    if len(matches) != 1:
        raise ValueError(f"Reference tool {name!r} is ambiguous or missing in {list(catalog)}")
    return matches[0]


def expected_calls(question, ground_truth):
    catalog = {tool["name"]: tool for tool in question["function"]}
    calls = []
    for item in ground_truth:
        [(source_name, arguments)] = item.items()
        name = reference_name(source_name, catalog)
        required = sorted(catalog[name]["parameters"].get("required", []))
        if not all(isinstance(values, list) and values for values in arguments.values()):
            raise ValueError(f'{question["id"]} has malformed reference candidates')
        calls.append({"name": name, "arguments": arguments, "required": required})
    return calls


def matches_call(predicted, expected):
    if predicted["name"] != expected["name"]:
        return False
    actual = predicted["arguments"]
    candidates = expected["arguments"]
    if actual.keys() - candidates.keys():
        return False
    for key, values in candidates.items():
        if key in actual:
            if not any(equal_json(actual[key], value) for value in values):
                return False
        elif key in expected["required"] or "" not in values:
            return False
    return True


def matches_all(predicted, expected):
    """Find a full one-to-one match, including duplicates and overlapping alternatives."""
    edges = [
        [index for index, call in enumerate(expected) if matches_call(pred, call)]
        for pred in predicted
    ]
    assigned = {}

    def augment(prediction_index, seen):
        for reference_index in edges[prediction_index]:
            if reference_index in seen:
                continue
            seen.add(reference_index)
            if reference_index not in assigned or augment(assigned[reference_index], seen):
                assigned[reference_index] = prediction_index
                return True
        return False

    return all(augment(index, set()) for index in range(len(predicted)))


def score(output, expected):
    predicted, issue = parse_prediction(output)
    if issue:
        outcome, detail = "format", issue
    elif bool(predicted) != bool(expected):
        outcome, detail = "irrelevance", "unexpected_call" if predicted else "missed_call"
    elif len(predicted) != len(expected):
        outcome, detail = "count", "too_many_calls" if len(predicted) > len(expected) else "too_few_calls"
    elif Counter(call["name"] for call in predicted) != Counter(call["name"] for call in expected):
        outcome, detail = "tool", "wrong_tool_multiset"
    elif not matches_all(predicted, expected):
        outcome, detail = "arguments", "argument_mismatch"
    else:
        outcome, detail = "correct", None
    return {"prediction": predicted, "outcome": outcome, "detail": detail}
