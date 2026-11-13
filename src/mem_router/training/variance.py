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

"""Prepare and select a pass@k zero-variance-filtered neutral-direct GRPO pool."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from mem_router.data import manifest
from mem_router.evaluation.benchmarks import benchmark_family
from mem_router.data.io import atomic_json, atomic_jsonl
from mem_router.training.grpo_dataset import atomic_parquet, row_for_example


def stable(seed: int, salt: str, value: str) -> int:
    digest = hashlib.sha256(f"{seed}:{salt}:{value}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def unique_by_uid(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    unique: dict[str, dict[str, Any]] = {}
    for row in rows:
        uid = str(row["uid"])
        previous = unique.get(uid)
        if previous is not None and previous != row:
            raise ValueError(f"UID {uid!r} has conflicting source rows")
        unique[uid] = row
    return list(unique.values())


def family_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    return dict(
        sorted(Counter(benchmark_family(str(row["benchmark"])) for row in rows).items())
    )


def benchmark_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    return dict(sorted(Counter(str(row["benchmark"]) for row in rows).items()))


def prepare_screen(
    *,
    source_questions: Path,
    output_dir: Path,
    seed: int,
) -> dict[str, Any]:
    source = manifest.load(source_questions)
    unique = unique_by_uid(source)
    unique.sort(key=lambda row: stable(seed, "screen-order", str(row["uid"])))

    output_dir.mkdir(parents=True, exist_ok=True)
    grpo_dir = output_dir / "grpo"
    questions_out = output_dir / "screen.questions.jsonl"
    train_parquet = grpo_dir / "train.parquet"
    validation_parquet = grpo_dir / "validation.parquet"

    atomic_jsonl(unique, questions_out)
    atomic_parquet(
        [row_for_example(row, split="train", index=index) for index, row in enumerate(unique)],
        train_parquet,
    )
    atomic_parquet(
        [
            row_for_example(row, split="variance_screen", index=index)
            for index, row in enumerate(unique)
        ],
        validation_parquet,
    )

    summary = {
        "schema_version": 1,
        "method": "neutral_direct_sft_policy_pass4_variance_screen_v1",
        "framework": "direct-compose-minimal",
        "seed": seed,
        "source_rows": len(source),
        "unique_questions": len(unique),
        "removed_repetitions": len(source) - len(unique),
        "families": family_counts(unique),
        "benchmarks": benchmark_counts(unique),
        "paths": {
            "questions": str(questions_out.resolve()),
            "train_parquet": str(train_parquet.resolve()),
            "validation_parquet": str(validation_parquet.resolve()),
        },
    }
    atomic_json(summary, output_dir / "summary.json")
    return summary


def load_screen_metadata(path: Path) -> list[dict[str, str]]:
    frame = pd.read_parquet(path, columns=["extra_info"])
    metadata: list[dict[str, str]] = []
    for extra_info in frame["extra_info"]:
        trajectory = json.loads(extra_info["trajectory_example"])
        benchmark = str(extra_info.get("benchmark", "unknown"))
        metadata.append(
            {
                "uid": str(extra_info["uid"]),
                "benchmark": benchmark,
                "family": benchmark_family(benchmark),
                "golden_answer": str(trajectory.get("golden_answer", "")),
            }
        )
    return metadata


def load_stage_labels(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    return {
        str(row["uid"]): str(row.get("expert_stage", "unknown"))
        for row in read_jsonl(path)
    }


def soft_balance_mixed(
    rows: list[dict[str, Any]], *, seed: int, batch_size: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not rows:
        raise ValueError("No nonzero-variance questions were retained")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[benchmark_family(str(row["benchmark"]))].append(row)
    natural_counts = {family: len(values) for family, values in grouped.items()}
    target = int(statistics.median(natural_counts.values()))

    balanced = list(rows)
    repeats: Counter[str] = Counter()
    repeat_offsets: Counter[str] = Counter()
    for family, values in sorted(grouped.items()):
        ordered = sorted(
            values,
            key=lambda row: stable(seed, f"family-repeat:{family}", str(row["uid"])),
        )
        while natural_counts[family] + repeats[family] < target:
            offset = repeat_offsets[family]
            balanced.append(ordered[offset % len(ordered)])
            repeat_offsets[family] += 1
            repeats[family] += 1

    # Avoid dropping informative rows: add at most batch_size - 1 deterministic
    # repeats from currently underrepresented families to form complete batches.
    while len(balanced) % batch_size:
        counts = Counter(benchmark_family(str(row["benchmark"])) for row in balanced)
        family = min(counts, key=lambda value: (counts[value], value))
        values = sorted(
            grouped[family],
            key=lambda row: stable(seed, f"batch-pad:{family}", str(row["uid"])),
        )
        offset = repeat_offsets[family]
        balanced.append(values[offset % len(values)])
        repeat_offsets[family] += 1
        repeats[family] += 1

    indexed = list(enumerate(balanced))
    indexed.sort(
        key=lambda item: stable(
            seed, "balanced-order", f"{item[1]['uid']}:{item[0]}"
        )
    )
    balanced = [row for _, row in indexed]
    return balanced, {
        "method": "repeat_families_below_natural_median_then_pad_batch",
        "target_median": target,
        "natural_rows": dict(sorted(natural_counts.items())),
        "repeated_rows": dict(sorted(repeats.items())),
        "balanced_rows": family_counts(balanced),
        "batch_size": batch_size,
        "complete_batches": len(balanced) // batch_size,
    }


def select(
    *,
    screening_jsonl: Path,
    screening_parquet: Path,
    screen_questions: Path,
    validation_questions: Path,
    output_dir: Path,
    question_stats: Path | None,
    k: int,
    metric: str,
    threshold: float,
    batch_size: int,
    seed: int,
) -> dict[str, Any]:
    results = read_jsonl(screening_jsonl)
    metadata = load_screen_metadata(screening_parquet)
    questions = manifest.load(screen_questions)
    question_by_uid = {str(row["uid"]): row for row in questions}
    stages = load_stage_labels(question_stats)

    expected = len(metadata) * k
    if len(results) != expected:
        raise ValueError(
            f"Screening JSONL has {len(results)} rows; expected {len(metadata)} * {k} = {expected}"
        )
    if len(question_by_uid) != len(questions):
        raise ValueError("Screening questions contain duplicate UIDs")

    annotations: list[dict[str, Any]] = []
    pools: dict[str, list[dict[str, Any]]] = {
        "mixed": [],
        "all_success": [],
        "all_failure": [],
    }
    for index, item in enumerate(metadata):
        group = results[index * k : (index + 1) * k]
        for row in group:
            if str(row.get("gts", "")) != item["golden_answer"]:
                raise ValueError(
                    f"JSONL/parquet alignment failed for UID {item['uid']} at row {index}"
                )
            if metric not in row:
                raise KeyError(f"Screening row is missing metric {metric!r}")
        values = [float(row[metric]) for row in group]
        successes = sum(value >= threshold for value in values)
        success_rate = successes / k
        if successes == 0:
            bucket = "all_failure"
        elif successes == k:
            bucket = "all_success"
        else:
            bucket = "mixed"
        question = question_by_uid.get(item["uid"])
        if question is None:
            raise ValueError(f"Missing source question for UID {item['uid']}")
        pools[bucket].append(question)
        annotations.append(
            {
                "uid": item["uid"],
                "benchmark": item["benchmark"],
                "family": item["family"],
                "expert_stage": stages.get(item["uid"], "unknown"),
                "successes": successes,
                "attempts": k,
                "success_rate": success_rate,
                "reward_variance": success_rate * (1.0 - success_rate),
                "bucket": bucket,
                "scores": values,
            }
        )

    validation = manifest.load(validation_questions)
    mixed_uids = {str(row["uid"]) for row in pools["mixed"]}
    validation_uids = {str(row["uid"]) for row in validation}
    if mixed_uids & validation_uids:
        raise ValueError("Filtered GRPO questions overlap held-out validation")

    balanced, balancing = soft_balance_mixed(
        pools["mixed"], seed=seed, batch_size=batch_size
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    grpo_dir = output_dir / "grpo"
    paths = {
        "annotations": output_dir / "screening.annotations.jsonl",
        "mixed_questions": output_dir / "train.mixed.unique.questions.jsonl",
        "balanced_questions": output_dir / "train.mixed.soft_family.questions.jsonl",
        "all_success_questions": output_dir / "reserve.all_success.questions.jsonl",
        "all_failure_questions": output_dir / "reserve.all_failure.questions.jsonl",
        "validation_questions": output_dir / "validation.questions.jsonl",
        "train_parquet": grpo_dir / "train.parquet",
        "validation_parquet": grpo_dir / "validation.parquet",
    }
    annotations.sort(key=lambda row: stable(seed, "annotation-order", row["uid"]))
    for bucket in pools:
        pools[bucket].sort(key=lambda row: stable(seed, bucket, str(row["uid"])))
    atomic_jsonl(annotations, paths["annotations"])
    atomic_jsonl(pools["mixed"], paths["mixed_questions"])
    atomic_jsonl(balanced, paths["balanced_questions"])
    atomic_jsonl(pools["all_success"], paths["all_success_questions"])
    atomic_jsonl(pools["all_failure"], paths["all_failure_questions"])
    atomic_jsonl(validation, paths["validation_questions"])
    atomic_parquet(
        [row_for_example(row, split="train", index=index) for index, row in enumerate(balanced)],
        paths["train_parquet"],
    )
    atomic_parquet(
        [
            row_for_example(row, split="validation", index=index)
            for index, row in enumerate(validation)
        ],
        paths["validation_parquet"],
    )

    annotation_counts = Counter(row["bucket"] for row in annotations)
    success_histogram = Counter(str(row["successes"]) for row in annotations)
    bucket_family_counts = {
        bucket: family_counts(values) for bucket, values in pools.items()
    }
    mixed_stage_counts = dict(
        sorted(
            Counter(
                row["expert_stage"]
                for row in annotations
                if row["bucket"] == "mixed"
            ).items()
        )
    )
    summary = {
        "schema_version": 1,
        "method": "neutral_direct_sft_policy_nonzero_variance_grpo_v1",
        "framework": "direct-compose-minimal",
        "seed": seed,
        "screening": {
            "questions": len(metadata),
            "trajectories": len(results),
            "k": k,
            "metric": metric,
            "threshold": threshold,
            "bucket_counts": dict(sorted(annotation_counts.items())),
            "success_count_histogram": dict(sorted(success_histogram.items())),
            "bucket_family_counts": bucket_family_counts,
            "mixed_expert_stages": mixed_stage_counts,
        },
        "train": {
            "unique_mixed_questions": len(pools["mixed"]),
            "balanced_rows": len(balanced),
            "unique_uids": len(mixed_uids),
            "action_balancing": "off",
            "family_balancing": balancing,
        },
        "validation": {
            "rows": len(validation),
            "unique_uids": len(validation_uids),
            "train_uid_overlap": len(mixed_uids & validation_uids),
            "families": family_counts(validation),
        },
        "paths": {key: str(value.resolve()) for key, value in paths.items()},
    }
    atomic_json(summary, output_dir / "summary.json")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    screen_parser = subparsers.add_parser("screen", help="deduplicate and prepare pass@k data")
    screen_parser.add_argument("--source-questions", type=Path, required=True)
    screen_parser.add_argument("--output-dir", type=Path, required=True)
    screen_parser.add_argument("--seed", type=int, default=42)

    select_parser = subparsers.add_parser("select", help="select nonzero-variance questions")
    select_parser.add_argument("--screening-jsonl", type=Path, required=True)
    select_parser.add_argument("--screening-parquet", type=Path, required=True)
    select_parser.add_argument("--screen-questions", type=Path, required=True)
    select_parser.add_argument("--validation-questions", type=Path, required=True)
    select_parser.add_argument("--output-dir", type=Path, required=True)
    select_parser.add_argument("--question-stats", type=Path)
    select_parser.add_argument("--k", type=int, default=4)
    select_parser.add_argument("--metric", default="accuracy")
    select_parser.add_argument("--threshold", type=float, default=0.5)
    select_parser.add_argument("--batch-size", type=int, default=8)
    select_parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    if args.command == "screen":
        summary = prepare_screen(
            source_questions=args.source_questions,
            output_dir=args.output_dir,
            seed=args.seed,
        )
    else:
        if args.k < 2:
            parser.error("--k must be at least 2")
        if args.batch_size < 1:
            parser.error("--batch-size must be positive")
        summary = select(
            screening_jsonl=args.screening_jsonl,
            screening_parquet=args.screening_parquet,
            screen_questions=args.screen_questions,
            validation_questions=args.validation_questions,
            output_dir=args.output_dir,
            question_stats=args.question_stats,
            k=args.k,
            metric=args.metric,
            threshold=args.threshold,
            batch_size=args.batch_size,
            seed=args.seed,
        )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
