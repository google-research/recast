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

"""Build a frozen manifest of test questions whose reference run used code."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from mem_router.evaluation.benchmarks import benchmark_family


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_aligned(
    result_path: Path, parquet_path: Path
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    rows = read_jsonl(result_path)
    frame = pd.read_parquet(parquet_path, columns=["extra_info"])
    if len(rows) != len(frame):
        raise ValueError(
            f"{result_path} has {len(rows)} rows but {parquet_path} has "
            f"{len(frame)} rows"
        )
    aligned = []
    for index, (row, info) in enumerate(
        zip(rows, frame["extra_info"], strict=True)
    ):
        example = json.loads(info["trajectory_example"])
        expected = str(example.get("golden_answer", ""))
        if str(row.get("gts", "")) != expected:
            raise ValueError(
                f"result/parquet mismatch at row {index}: "
                f"{result_path} versus {parquet_path}"
            )
        uid = str(info.get("uid", example.get("uid", ""))).strip()
        if not uid or uid != str(example.get("uid", uid)):
            raise ValueError(f"invalid UID at row {index} in {parquet_path}")
        aligned.append((row, example))
    return aligned


def build(
    result_paths: list[Path],
    parquet_paths: list[Path],
    output: Path,
    summary_output: Path,
) -> dict[str, Any]:
    if len(result_paths) != len(parquet_paths):
        raise ValueError("provide one --test-parquet per --reference-results")
    selected: list[dict[str, Any]] = []
    selected_reference: dict[str, dict[str, Any]] = {}
    seen: set[str] = set()
    input_rows = 0
    for result_path, parquet_path in zip(
        result_paths, parquet_paths, strict=True
    ):
        for row, example in load_aligned(result_path, parquet_path):
            input_rows += 1
            uid = str(example["uid"])
            if uid in seen:
                raise ValueError(f"duplicate UID across inputs: {uid}")
            seen.add(uid)
            if float(row.get("synthesize_code_actions", 0.0) or 0.0) <= 0:
                continue
            selected.append(example)
            selected_reference[uid] = row

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for example in selected:
            handle.write(json.dumps(example, ensure_ascii=False) + "\n")

    family_counts: Counter[str] = Counter()
    family_correct: Counter[str] = Counter()
    total_correct = 0
    total_code_calls = 0
    for example in selected:
        uid = str(example["uid"])
        family = benchmark_family(str(example.get("benchmark", "unknown")))
        correct = int(
            float(selected_reference[uid].get("accuracy", 0.0) or 0.0) > 0
        )
        family_counts[family] += 1
        family_correct[family] += correct
        total_correct += correct
        total_code_calls += int(
            float(
                selected_reference[uid].get("synthesize_code_actions", 0.0)
                or 0.0
            )
        )
    families = {
        family: {
            "examples": count,
            "reference_correct": family_correct[family],
            "reference_accuracy": family_correct[family] / count,
        }
        for family, count in sorted(family_counts.items())
    }
    summary = {
        "selection_rule": "reference synthesize_code_actions > 0",
        "input_examples": input_rows,
        "selected_examples": len(selected),
        "selected_fraction": len(selected) / input_rows if input_rows else None,
        "reference_correct": total_correct,
        "reference_accuracy": (
            total_correct / len(selected) if selected else None
        ),
        "reference_code_calls": total_code_calls,
        "families": families,
        "output_manifest": str(output.resolve()),
        "output_manifest_sha256": sha256(output),
        "inputs": [
            {
                "reference_results": str(result.resolve()),
                "reference_results_sha256": sha256(result),
                "test_parquet": str(parquet.resolve()),
                "test_parquet_sha256": sha256(parquet),
            }
            for result, parquet in zip(
                result_paths, parquet_paths, strict=True
            )
        ],
    }
    summary_output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference-results", type=Path, action="append", required=True
    )
    parser.add_argument(
        "--test-parquet", type=Path, action="append", required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, required=True)
    args = parser.parse_args()
    summary = build(
        args.reference_results,
        args.test_parquet,
        args.output,
        args.summary_output,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
