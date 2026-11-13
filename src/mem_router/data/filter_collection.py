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

"""Retain manifest rows that have no successful collected candidate yet."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from mem_router.data.io import atomic_json, atomic_jsonl


def successful(row: dict[str, Any]) -> bool:
    """Use only terminal correctness and infrastructure health at this stage."""
    return (
        float(row.get("reward", 0.0) or 0.0) > 0.0
        and not row.get("error")
        and not row.get("judge_error")
    )


def filter_unresolved(
    source_manifest: Path,
    trajectories: list[Path],
    output_manifest: Path,
    summary_output: Path,
) -> dict[str, Any]:
    with source_manifest.open(encoding="utf-8") as handle:
        source = [json.loads(line) for line in handle if line.strip()]
    if any(not str(row.get("uid", "")) for row in source):
        raise ValueError("Source manifest contains a row without a UID")
    source_by_uid = {str(row["uid"]): row for row in source}
    if len(source_by_uid) != len(source):
        raise ValueError("Source manifest contains duplicate UIDs")

    attempts: Counter[str] = Counter()
    resolved: set[str] = set()
    seen_keys: set[tuple[str, int]] = set()
    for path in trajectories:
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                uid = str(row.get("uid", ""))
                if uid not in source_by_uid:
                    raise ValueError(f"{path}:{line_number} has unknown UID {uid!r}")
                key = (uid, int(row.get("sample_index", 0)))
                if key in seen_keys:
                    raise ValueError(f"Duplicate trajectory key {key}")
                seen_keys.add(key)
                attempts[uid] += 1
                if successful(row):
                    resolved.add(uid)

    unresolved = [row for row in source if str(row["uid"]) not in resolved]
    atomic_jsonl(unresolved, output_manifest)
    summary = {
        "source_examples": len(source),
        "examples_with_attempts": len(attempts),
        "trajectory_attempts": sum(attempts.values()),
        "resolved_examples": len(resolved),
        "unresolved_examples": len(unresolved),
        "resolved_fraction": len(resolved) / len(source) if source else None,
        "success_definition": "reward > 0 and no pipeline or judge error",
        "output_manifest": str(output_manifest.resolve()),
    }
    atomic_json(summary, summary_output)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--trajectories", type=Path, nargs="+", required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, required=True)
    args = parser.parse_args()
    summary = filter_unresolved(
        args.source_manifest, args.trajectories,
        args.output_manifest, args.summary_output,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
