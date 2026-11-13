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

"""Prepare a balanced no-CRAG direct-GRPO bootstrap set without SFT."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from mem_router.data import manifest
from mem_router.evaluation.benchmarks import benchmark_family
from mem_router.data.io import atomic_json, atomic_jsonl
from mem_router.training.grpo_dataset import (
    atomic_parquet,
    row_for_example,
)


def stable(seed: int, salt: str, uid: str) -> int:
    return int.from_bytes(
        hashlib.sha256(f"{seed}:{salt}:{uid}".encode()).digest()[:8],
        "big",
    )


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def select_balanced(
    rows: list[dict[str, Any]],
    *,
    limit: int,
    seed: int,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[benchmark_family(row["benchmark"])].append(row)
    if not grouped:
        raise ValueError("no eligible no-SFT GRPO questions")
    for family, values in grouped.items():
        values.sort(
            key=lambda row: stable(seed, f"family:{family}", row["uid"])
        )
    target = max(1, limit // len(grouped))
    selected: list[dict[str, Any]] = []
    leftovers: list[dict[str, Any]] = []
    for family, values in sorted(grouped.items()):
        selected.extend(values[:target])
        leftovers.extend(values[target:])
    leftovers.sort(key=lambda row: stable(seed, "fill", row["uid"]))
    selected.extend(leftovers[: max(0, limit - len(selected))])
    selected = selected[:limit]
    selected.sort(key=lambda row: stable(seed, "order", row["uid"]))
    return selected


def prepare(
    *,
    source_manifests: list[Path],
    question_stats: Path,
    external_validation: Path,
    output_dir: Path,
    train_limit: int,
    seed: int,
) -> dict[str, Any]:
    source_rows = [
        row
        for path in source_manifests
        for row in manifest.load(path)
        if benchmark_family(row["benchmark"]) != "crag"
    ]
    source = {str(row["uid"]): row for row in source_rows}
    if len(source) != len(source_rows):
        raise ValueError("source manifests contain duplicate UIDs")

    stats = load_jsonl(question_stats)
    stages = {"stage_a", "stage_b"}
    eligible = [
        source[str(row["uid"])]
        for row in stats
        if str(row.get("reward_stage")) in stages
        and str(row["uid"]) in source
    ]
    train = select_balanced(eligible, limit=train_limit, seed=seed)
    validation = [
        row
        for row in manifest.load(external_validation)
        if benchmark_family(row["benchmark"]) != "crag"
    ]
    train_uids = {str(row["uid"]) for row in train}
    validation_uids = {str(row["uid"]) for row in validation}
    if train_uids & validation_uids:
        raise ValueError("no-SFT GRPO train overlaps external validation")

    output_dir.mkdir(parents=True, exist_ok=True)
    train_questions = output_dir / "train.questions.jsonl"
    validation_questions = output_dir / "validation.questions.jsonl"
    atomic_jsonl(train, train_questions)
    atomic_jsonl(validation, validation_questions)
    grpo_dir = output_dir / "grpo"
    train_parquet = grpo_dir / "train.parquet"
    validation_parquet = grpo_dir / "validation.parquet"
    atomic_parquet(
        [
            row_for_example(row, split="train", index=index)
            for index, row in enumerate(train)
        ],
        train_parquet,
    )
    atomic_parquet(
        [
            row_for_example(row, split="validation", index=index)
            for index, row in enumerate(validation)
        ],
        validation_parquet,
    )

    stat_by_uid = {str(row["uid"]): row for row in stats}
    summary = {
        "schema_version": 1,
        "method": "no_sft_direct_grpo_collection_mixed_sixbench_v1",
        "framework": "direct-compose-minimal",
        "initialization": "raw_qwen3.5-9b",
        "excluded_families": ["crag"],
        "selection_stages": sorted(stages),
        "seed": seed,
        "train": {
            "rows": len(train),
            "unique_uids": len(train_uids),
            "families": dict(sorted(Counter(
                benchmark_family(row["benchmark"]) for row in train
            ).items())),
            "difficulty": dict(sorted(Counter(
                str(stat_by_uid[row["uid"]]["reward_stage"])
                for row in train
            ).items())),
            "steps_batch_8": len(train) // 8,
            "dropped_rows_batch_8": len(train) % 8,
        },
        "validation": {
            "rows": len(validation),
            "unique_uids": len(validation_uids),
            "families": dict(sorted(Counter(
                benchmark_family(row["benchmark"]) for row in validation
            ).items())),
            "train_uid_overlap": len(train_uids & validation_uids),
        },
        "eligible_before_limit": {
            "rows": len(eligible),
            "families": dict(sorted(Counter(
                benchmark_family(row["benchmark"]) for row in eligible
            ).items())),
        },
        "paths": {
            "train_questions": str(train_questions.resolve()),
            "validation_questions": str(validation_questions.resolve()),
            "train_parquet": str(train_parquet.resolve()),
            "validation_parquet": str(validation_parquet.resolve()),
        },
    }
    atomic_json(summary, output_dir / "summary.json")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-manifest", type=Path, action="append", required=True
    )
    parser.add_argument("--question-stats", type=Path, required=True)
    parser.add_argument("--external-validation", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-limit", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summary = prepare(
        source_manifests=args.source_manifest,
        question_stats=args.question_stats,
        external_validation=args.external_validation,
        output_dir=args.output_dir,
        train_limit=args.train_limit,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
