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

"""Merge resumable trajectory-evaluation shards into one canonical result."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from mem_router.baselines.evaluate import (
    BASELINES,
    summarize as summarize_baseline,
)
from mem_router.evaluation.policy import summarize
from mem_router.data.io import atomic_json, atomic_jsonl


def merge(
    *,
    inputs: list[Path],
    output: Path,
    summary_output: Path,
) -> dict[str, Any]:
    by_key: dict[tuple[str, int], dict[str, Any]] = {}
    duplicates = 0
    for path in inputs:
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not row.get("uid"):
                    raise ValueError(f"{path}:{line_number} has no UID")
                key = (str(row["uid"]), int(row.get("sample_index", 0)))
                if key in by_key:
                    duplicates += 1
                by_key[key] = row
    rows = sorted(
        by_key.values(),
        key=lambda row: (str(row["uid"]), int(row.get("sample_index", 0))),
    )
    atomic_jsonl(rows, output)
    frameworks = {str(row.get("framework", "")) for row in rows}
    if len(frameworks) == 1 and next(iter(frameworks), "") in BASELINES:
        baseline = next(iter(frameworks))
        summary = summarize_baseline(rows, baseline)
    else:
        summary = summarize(rows)
    summary["merge"] = {
        "input_files": [str(path.resolve()) for path in inputs],
        "duplicate_rows_replaced": duplicates,
    }
    atomic_json(summary, summary_output)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = merge(
        inputs=args.input,
        output=args.output,
        summary_output=args.summary_output,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
