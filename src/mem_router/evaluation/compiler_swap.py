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

"""Compare alternate compiler runs against a frozen reference code cohort."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def family(row: dict[str, Any]) -> str:
    value = str(row.get("benchmark", "unknown")).strip().lower()
    return "lamp" if value.startswith("lamp") else value


def load_candidate(path: Path) -> dict[str, dict[str, Any]]:
    result = {}
    for row in read_jsonl(path):
        uid = str(row.get("uid", ""))
        if not uid or uid in result:
            raise ValueError(f"missing or duplicate UID {uid!r} in {path}")
        result[uid] = row
    return result


def load_reference(
    result_path: Path, parquet_path: Path
) -> dict[str, dict[str, Any]]:
    from mem_router.data.compiler_cohort import load_aligned

    result = {}
    for row, example in load_aligned(result_path, parquet_path):
        if float(row.get("synthesize_code_actions", 0.0) or 0.0) <= 0:
            continue
        uid = str(example["uid"])
        result[uid] = {
            "uid": uid,
            "benchmark": example.get("benchmark", "unknown"),
            "reward": float(row.get("accuracy", 0.0) or 0.0),
            "error": bool(row.get("rollout_exception", 0.0)),
        }
    return result


def summarize(
    reference: dict[str, dict[str, Any]],
    candidates: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    expected = set(reference)
    if not expected:
        raise ValueError("reference contains no code-used examples")
    for name, values in candidates.items():
        if set(values) != expected:
            raise ValueError(
                f"{name} UID coverage differs: missing={len(expected-set(values))}, "
                f"extra={len(set(values)-expected)}"
            )
    groups: dict[str, list[str]] = defaultdict(list)
    for uid, row in reference.items():
        groups[family(row)].append(uid)
    groups["overall"] = sorted(expected)
    output: dict[str, Any] = {}
    for group, uids in sorted(groups.items()):
        ref_correct = {uid: bool(reference[uid]["reward"]) for uid in uids}
        group_result: dict[str, Any] = {
            "examples": len(uids),
            "reference": {
                "correct": sum(ref_correct.values()),
                "accuracy": sum(ref_correct.values()) / len(uids),
            },
        }
        for name, values in candidates.items():
            candidate_correct = {
                uid: bool(float(values[uid].get("reward", 0.0) or 0.0))
                for uid in uids
            }
            wins = sum(
                not ref_correct[uid] and candidate_correct[uid] for uid in uids
            )
            losses = sum(
                ref_correct[uid] and not candidate_correct[uid] for uid in uids
            )
            group_result[name] = {
                "correct": sum(candidate_correct.values()),
                "accuracy": sum(candidate_correct.values()) / len(uids),
                "pipeline_errors": sum(
                    bool(values[uid].get("error")) for uid in uids
                ),
                "judge_errors": sum(
                    bool(values[uid].get("judge_error")) for uid in uids
                ),
                "paired_wins": wins,
                "paired_losses": losses,
            }
        output[group] = group_result
    return output


def markdown(groups: dict[str, Any], candidates: list[str]) -> str:
    headers = ["Family", "n", "Gemini Flash reference"] + candidates
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] + ["---:"] * (len(headers) - 1)) + " |",
    ]
    ordered = [name for name in sorted(groups) if name != "overall"] + ["overall"]
    for name in ordered:
        values = groups[name]
        cells = [
            name,
            str(values["examples"]),
            f"{100*values['reference']['accuracy']:.1f}%",
        ]
        for candidate in candidates:
            result = values[candidate]
            cells.append(
                f"{100*result['accuracy']:.1f}% "
                f"(W{result['paired_wins']}/L{result['paired_losses']})"
            )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-results", type=Path, required=True)
    parser.add_argument("--test-parquet", type=Path, required=True)
    parser.add_argument(
        "--candidate", action="append", required=True, help="NAME=JSONL"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    reference = load_reference(args.reference_results, args.test_parquet)
    candidates = {}
    for raw in args.candidate:
        name, separator, path = raw.partition("=")
        if not separator or not name or name in candidates:
            raise ValueError("--candidate must be unique NAME=JSONL")
        candidates[name] = load_candidate(Path(path))
    groups = summarize(reference, candidates)
    result = {
        "reference_results": str(args.reference_results.resolve()),
        "test_parquet": str(args.test_parquet.resolve()),
        "groups": groups,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(markdown(groups, list(candidates)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
