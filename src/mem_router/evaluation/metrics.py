#!/usr/bin/env python3
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Compute portable metrics and routing statistics from generation JSONL."""

from __future__ import annotations

import argparse
import collections
import json
import re
import string
from pathlib import Path
from typing import Any

from mem_router.evaluation.tables import table_qa_correct


def normalize(text: str) -> str:
    value = text.casefold()
    value = "".join(character for character in value if character not in string.punctuation)
    value = re.sub(r"\b(a|an|the)\b", " ", value)
    return " ".join(value.split())


def token_f1(prediction: str, gold: str) -> float:
    left, right = normalize(prediction).split(), normalize(gold).split()
    overlap = collections.Counter(left) & collections.Counter(right)
    shared = sum(overlap.values())
    if not left or not right:
        return float(left == right)
    if not shared:
        return 0.0
    precision, recall = shared / len(left), shared / len(right)
    return 2 * precision * recall / (precision + recall)


def obvious_abstention(value: str, reference_answer: str = "") -> bool:
    """Reject explicit non-answers unless the reference is itself invalid."""
    normalized = " ".join(str(value).strip().casefold().split()).rstrip(".!?")
    exact_abstentions = {
        "i don't know",
        "i do not know",
        "unknown",
        "cannot determine",
        "insufficient information",
        "not enough information",
        "unavailable",
    }
    reference = " ".join(
        str(reference_answer).strip().casefold().split()
    ).rstrip(".!?")
    if reference in exact_abstentions | {"invalid question"}:
        return False
    if normalized in exact_abstentions:
        return True
    if not reference or reference in normalized:
        return False
    return bool(
        re.search(
            r"\b(?:unavailable|i don(?:'|’)?t know|i do not know|unknown|"
            r"cannot determine|insufficient information|not enough "
            r"information|not (?:available|provided|contain(?:ed)?))\b",
            normalized,
        )
    )


def operation_counts(row: dict[str, Any]) -> collections.Counter[str]:
    counts: collections.Counter[str] = collections.Counter()
    for item in row.get("trace", []):
        action = item.get("action", {})
        name = str(action.get("action", "UNKNOWN"))
        if name == "CALL_PRIMITIVE":
            name += ":" + str(action.get("primitive", "unknown"))
        elif name == "SYNTHESIZE":
            name += ":" + str(action.get("level", "code"))
        counts[name] += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    operations: collections.Counter[str] = collections.Counter()
    exact, f1, turns, errors = [], [], [], 0
    native_by_benchmark: dict[str, list[float]] = collections.defaultdict(list)
    details = []
    for row in rows:
        prediction, gold = str(row.get("prediction", "")), str(row.get("golden_answer", ""))
        is_exact = float(normalize(prediction) == normalize(gold))
        score = token_f1(prediction, gold)
        native_correct = table_qa_correct(
            benchmark=str(row.get("benchmark", "")),
            prediction=prediction,
            reference=gold,
            question_type=str(row.get("question_type", "")),
        )
        if native_correct is not None:
            native_by_benchmark[str(row.get("benchmark", "unknown"))].append(
                float(native_correct)
            )
        counts = operation_counts(row)
        operations.update(counts)
        exact.append(is_exact)
        f1.append(score)
        turns.append(int(row.get("router_turns", 0)))
        errors += int(bool(row.get("error")))
        details.append({
            "uid": row.get("uid"),
            "exact_match": is_exact,
            "token_f1": score,
            "native_correct": native_correct,
            "router_turns": row.get("router_turns", 0),
            "operations": dict(counts),
            "error": row.get("error"),
        })
    total = len(rows)
    summary = {
        "total_examples": total,
        "exact_match": sum(exact) / total if total else None,
        "token_f1": sum(f1) / total if total else None,
        "average_router_turns": sum(turns) / total if total else None,
        "runtime_error_rate": errors / total if total else None,
        "native_accuracy": (
            sum(sum(values) for values in native_by_benchmark.values())
            / sum(len(values) for values in native_by_benchmark.values())
            if native_by_benchmark
            else None
        ),
        "native_accuracy_by_benchmark": {
            benchmark: sum(values) / len(values)
            for benchmark, values in sorted(native_by_benchmark.items())
        },
        "operation_counts": dict(sorted(operations.items())),
    }
    print(json.dumps(summary, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps({"summary": summary, "examples": details}, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
