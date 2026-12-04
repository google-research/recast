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

"""Summarize saved GRPO validation success by benchmark family and step."""

from __future__ import annotations

import argparse
import csv
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd


def family_key(extra_info: dict[str, Any]) -> str:
    family = str(extra_info.get("benchmark_family", "")).strip().lower()
    task = str(extra_info.get("benchmark", "unknown")).strip().lower()
    if family:
        return "lamp" if family.startswith("lamp") else family.replace("_", "")
    return "lamp" if task.startswith("lamp") else task.replace("_", "")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_validation_metadata(path: Path) -> list[dict[str, Any]]:
    frame = pd.read_parquet(path, columns=["extra_info"])
    metadata: list[dict[str, Any]] = []
    for extra_info in frame["extra_info"]:
        trajectory = json.loads(extra_info["trajectory_example"])
        metadata.append(
            {
                "uid": str(extra_info["uid"]),
                "task": str(extra_info["benchmark"]),
                "family": family_key(extra_info),
                "golden_answer": str(trajectory.get("golden_answer", "")),
            }
        )
    return metadata


def candidate_validation_parquets(path: Path) -> list[Path]:
    candidates = [path.resolve()]
    if path.name == "validation.parquet" and path.parent.name.startswith("stage_"):
        candidates.extend(
            candidate.resolve()
            for candidate in path.parent.parent.glob("stage_*/validation.parquet")
        )
    return sorted(set(candidates), key=lambda candidate: str(candidate))


def summarize(
    validation_dir: Path, validation_parquet: Path, metric: str
) -> dict[str, Any]:
    parquet_candidates = candidate_validation_parquets(validation_parquet)
    metadata_by_parquet = {
        path: load_validation_metadata(path) for path in parquet_candidates
    }
    metadata = metadata_by_parquet[validation_parquet.resolve()]
    reference_uids = {item["uid"] for item in metadata}
    reference_family_counts = Counter(item["family"] for item in metadata)
    for path, candidate_metadata in metadata_by_parquet.items():
        if {item["uid"] for item in candidate_metadata} != reference_uids:
            raise ValueError(f"Validation UID membership differs in {path}")
        if Counter(item["family"] for item in candidate_metadata) != reference_family_counts:
            raise ValueError(f"Validation family counts differ in {path}")
    step_files = sorted(
        (path for path in validation_dir.glob("*.jsonl") if path.stem.isdigit()),
        key=lambda path: int(path.stem),
    )
    if not step_files:
        raise FileNotFoundError(f"No numeric JSONL files under {validation_dir}")

    family_counts = reference_family_counts
    task_counts = Counter(item["task"] for item in metadata)
    parquet_by_step: dict[int, str] = {}
    results: list[dict[str, Any]] = []
    for path in step_files:
        rows = read_jsonl(path)
        if len(rows) != len(metadata):
            raise ValueError(
                f"{path} has {len(rows)} rows; expected {len(metadata)} from {validation_parquet}"
            )
        aligned = [
            (candidate_path, candidate_metadata)
            for candidate_path, candidate_metadata in metadata_by_parquet.items()
            if len(candidate_metadata) == len(rows)
            and all(
                str(row.get("gts", "")) == item["golden_answer"]
                for row, item in zip(rows, candidate_metadata, strict=True)
            )
        ]
        if not aligned:
            raise ValueError(
                f"{path} does not align with any validation parquet under "
                f"{validation_parquet.parent.parent}"
            )
        selected_parquet, step_metadata = aligned[0]
        parquet_by_step[int(path.stem)] = str(selected_parquet)

        by_family: dict[str, list[float]] = defaultdict(list)
        values: list[float] = []
        for row, item in zip(rows, step_metadata, strict=True):
            if metric not in row:
                raise KeyError(f"{path} row is missing metric {metric!r}")
            value = float(row[metric])
            values.append(value)
            by_family[item["family"]].append(value)
        family_rates = {
            family: sum(family_values) / len(family_values)
            for family, family_values in sorted(by_family.items())
        }
        results.append(
            {
                "step": int(path.stem),
                "stage": selected_parquet.parent.name,
                "overall": sum(values) / len(values),
                "macro": sum(family_rates.values()) / len(family_rates),
                "families": family_rates,
            }
        )

    best = max(results, key=lambda result: (result["macro"], result["overall"], result["step"]))
    return {
        "metric": metric,
        "validation_dir": str(validation_dir.resolve()),
        "validation_parquet": str(validation_parquet.resolve()),
        "validation_parquets": [str(path) for path in parquet_candidates],
        "validation_parquet_by_step": parquet_by_step,
        "rows_per_step": len(metadata),
        "family_counts": dict(sorted(family_counts.items())),
        "task_counts": dict(sorted(task_counts.items())),
        "results": results,
        "best_step_by_macro": best["step"],
        "best_macro": best["macro"],
        "best_overall_at_that_step": best["overall"],
    }


def percentage(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def render_markdown(summary: dict[str, Any]) -> str:
    families = sorted(summary["family_counts"])
    labels = {
        "crag": "CRAG",
        "dacode": "DAcode",
        "finqa": "FinQA",
        "hotpotqa": "HotpotQA",
        "lamp": "LaMP",
        "multihiertt": "MultiHiertT",
        "oolongsynth": "OolongSynth",
    }
    headers = ["Step", "Stage", "Overall", "Macro"] + [
        f"{labels.get(family, family)} (n={summary['family_counts'][family]})"
        for family in families
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---:"] * len(headers)) + " |",
    ]
    for result in summary["results"]:
        cells = [
            str(result["step"]),
            result["stage"].replace("stage_", "").upper(),
            percentage(result["overall"]),
            percentage(result["macro"]),
        ] + [percentage(result["families"][family]) for family in families]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(
        f"Best macro {summary['metric']}: step {summary['best_step_by_macro']} "
        f"({percentage(summary['best_macro'])}; overall "
        f"{percentage(summary['best_overall_at_that_step'])})."
    )
    return "\n".join(lines)


def render_csv(summary: dict[str, Any]) -> str:
    families = sorted(summary["family_counts"])
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["step", "stage", "overall", "macro", *families])
    for result in summary["results"]:
        writer.writerow(
            [result["step"], result["stage"], result["overall"], result["macro"]]
            + [result["families"][family] for family in families]
        )
    return buffer.getvalue()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-dir", type=Path, required=True)
    parser.add_argument("--validation-parquet", type=Path, required=True)
    parser.add_argument("--metric", default="accuracy")
    parser.add_argument("--format", choices=("markdown", "csv", "json"), default="markdown")
    args = parser.parse_args()
    summary = summarize(args.validation_dir, args.validation_parquet, args.metric)
    if args.format == "markdown":
        print(render_markdown(summary))
    elif args.format == "csv":
        print(render_csv(summary), end="")
    else:
        print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
