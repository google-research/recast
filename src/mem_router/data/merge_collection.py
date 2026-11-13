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

"""Strictly merge collection files without silently replacing trajectories."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from mem_router.data.io import atomic_json, atomic_jsonl


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    rewards = [float(row.get("reward", 0.0) or 0.0) for row in rows]
    action_counts: Counter[str] = Counter()
    usage: dict[str, Counter[str]] = {}
    for row in rows:
        for item in row.get("trace", []):
            action = item.get("action", {})
            action_counts[str(action.get("action", "UNKNOWN"))] += 1
        for role, values in row.get("usage", {}).items():
            usage.setdefault(str(role), Counter()).update({
                str(name): int(value or 0) for name, value in values.items()
            })
    return {
        "trajectories": len(rows),
        "unique_examples": len({str(row["uid"]) for row in rows}),
        "llm_judge_accuracy": sum(rewards) / len(rows) if rows else None,
        "pipeline_error_rate": (
            sum(bool(row.get("error")) for row in rows) / len(rows)
            if rows else None
        ),
        "judge_error_rate": (
            sum(bool(row.get("judge_error")) for row in rows) / len(rows)
            if rows else None
        ),
        "actions": dict(sorted(action_counts.items())),
        "usage": {role: dict(values) for role, values in sorted(usage.items())},
    }


def merge(
    inputs: list[Path], output: Path, summary_output: Path,
    expected_manifest: Path | None = None, require_all_uids: bool = False,
) -> dict[str, Any]:
    by_key: dict[tuple[str, int], dict[str, Any]] = {}
    exact_duplicates = 0
    for path in inputs:
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                uid = str(row.get("uid", ""))
                if not uid:
                    raise ValueError(f"{path}:{line_number} has no UID")
                key = (uid, int(row.get("sample_index", 0)))
                previous = by_key.get(key)
                if previous is not None:
                    if previous != row:
                        raise ValueError(
                            f"Conflicting duplicate trajectory {key} in {path}:{line_number}"
                        )
                    exact_duplicates += 1
                    continue
                by_key[key] = row

    expected_uids: set[str] | None = None
    if expected_manifest is not None:
        with expected_manifest.open(encoding="utf-8") as handle:
            expected_rows = [json.loads(line) for line in handle if line.strip()]
        expected_uids = {str(row.get("uid", "")) for row in expected_rows}
        if "" in expected_uids or len(expected_uids) != len(expected_rows):
            raise ValueError("Expected manifest has missing or duplicate UIDs")
        actual_uids = {key[0] for key in by_key}
        extra = actual_uids - expected_uids
        if extra:
            raise ValueError(f"Merged files contain {len(extra)} unexpected UIDs")
        if require_all_uids and expected_uids - actual_uids:
            raise ValueError(
                f"Merged files are missing {len(expected_uids - actual_uids)} expected UIDs"
            )

    rows = sorted(by_key.values(), key=lambda row: (
        str(row["uid"]), int(row.get("sample_index", 0))
    ))
    atomic_jsonl(rows, output)
    summary = summarize(rows)
    per_uid = Counter(str(row["uid"]) for row in rows)
    summary["merge"] = {
        "inputs": [str(path.resolve()) for path in inputs],
        "exact_duplicates_ignored": exact_duplicates,
        "candidate_count_distribution": dict(sorted(Counter(per_uid.values()).items())),
        "expected_manifest": str(expected_manifest.resolve()) if expected_manifest else None,
        "expected_uids": len(expected_uids) if expected_uids is not None else None,
    }
    atomic_json(summary, summary_output)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, required=True)
    parser.add_argument("--expected-manifest", type=Path)
    parser.add_argument("--require-all-uids", action="store_true")
    args = parser.parse_args()
    summary = merge(args.input, args.output, args.summary_output,
                    args.expected_manifest, args.require_all_uids)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
