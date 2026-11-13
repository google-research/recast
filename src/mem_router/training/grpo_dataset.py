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

"""Prepare benchmark-mixed closed-loop GRPO parquet files."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from mem_router.data import manifest
from mem_router.evaluation.benchmarks import benchmark_family, benchmark_key


DATA_SOURCE = "mem_router/multibench_trajectory_gemini_judge"


def split_value(uid: str, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{uid}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def split_for_uid(uid: str, seed: int, validation_fraction: float) -> str:
    return (
        "validation"
        if split_value(uid, seed) < validation_fraction
        else "train"
    )


def load_many(paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for path in paths:
        for row in manifest.load(path):
            uid = str(row["uid"])
            if uid in seen:
                raise ValueError(
                    f"duplicate UID {uid!r}; namespace UIDs across benchmarks"
                )
            seen.add(uid)
            rows.append(row)
    return rows


def row_for_example(
    example: dict[str, Any], *, split: str, index: int
) -> dict[str, Any]:
    private_example = {
        "uid": str(example["uid"]),
        "benchmark": str(example["benchmark"]),
        "question_type": str(example["question_type"]),
        "task": str(example["task"]),
        "golden_answer": str(example["golden_answer"]),
        "source_description": str(
            example.get("source_description", "")
        ),
        "source_schema": dict(example.get("source_schema", {})),
        "records": list(example["records"]),
    }
    return {
        "data_source": DATA_SOURCE,
        "agent_name": "multibench_trajectory",
        "prompt": [
            {
                "role": "system",
                "content": (
                    "Closed-loop benchmark-neutral router trajectory "
                    "environment."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Run private {example['benchmark']} trajectory "
                    f"{example['uid']}."
                ),
            },
        ],
        "ability": f"router_trajectory/{benchmark_key(example['benchmark'])}",
        "reward_model": {
            "style": "gemini_semantic_correctness",
            "ground_truth": str(example["golden_answer"]),
        },
        "extra_info": {
            "split": split,
            "index": index,
            "uid": str(example["uid"]),
            "benchmark": str(example["benchmark"]),
            "benchmark_family": benchmark_family(example["benchmark"]),
            "trajectory_example": json.dumps(
                private_example,
                ensure_ascii=False,
                separators=(",", ":"),
            ),
        },
    }


def atomic_parquet(rows: list[dict[str, Any]], path: Path) -> None:
    from datasets import Dataset

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(fd)
    temporary_path = Path(temporary)
    temporary_path.unlink()
    try:
        Dataset.from_list(rows).to_parquet(str(temporary_path))
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export(
    *,
    train_manifests: list[Path],
    validation_manifests: list[Path],
    output_dir: Path,
    validation_fraction: float,
    seed: int,
    train_limit: int,
    validation_limit: int,
) -> dict[str, Any]:
    train_rows = load_many(train_manifests)
    if validation_manifests:
        validation_rows = load_many(validation_manifests)
        overlap = {row["uid"] for row in train_rows} & {
            row["uid"] for row in validation_rows
        }
        if overlap:
            raise ValueError(
                f"train and validation overlap on {len(overlap)} UIDs"
            )
    else:
        split_rows = {"train": [], "validation": []}
        for row in train_rows:
            split_rows[
                split_for_uid(
                    str(row["uid"]), seed, validation_fraction
                )
            ].append(row)
        if len(train_rows) >= 2 and not split_rows["validation"]:
            held_out = min(
                split_rows["train"],
                key=lambda row: split_value(str(row["uid"]), seed),
            )
            split_rows["train"].remove(held_out)
            split_rows["validation"].append(held_out)
        if len(train_rows) >= 2 and not split_rows["train"]:
            retained = max(
                split_rows["validation"],
                key=lambda row: split_value(str(row["uid"]), seed),
            )
            split_rows["validation"].remove(retained)
            split_rows["train"].append(retained)
        train_rows = split_rows["train"]
        validation_rows = split_rows["validation"]
    rng = random.Random(seed)
    rng.shuffle(train_rows)
    rng.shuffle(validation_rows)
    if train_limit:
        train_rows = train_rows[:train_limit]
    if validation_limit:
        validation_rows = validation_rows[:validation_limit]
    if not train_rows or not validation_rows:
        raise ValueError("both GRPO splits must be nonempty")

    split_examples = {
        "train": train_rows,
        "validation": validation_rows,
    }
    summary: dict[str, Any] = {
        "schema_version": 1,
        "data_source": DATA_SOURCE,
        "reward_design": "gemini_semantic_correctness",
        "judge_model": "gemini-3.5-flash",
        "seed": seed,
        "splits": {},
    }
    for split, examples in split_examples.items():
        path = output_dir / f"{split}.parquet"
        rows = [
            row_for_example(example, split=split, index=index)
            for index, example in enumerate(examples)
        ]
        atomic_parquet(rows, path)
        summary["splits"][split] = {
            "rows": len(rows),
            "unique_uids": len({row["extra_info"]["uid"] for row in rows}),
            "families": dict(
                Counter(
                    row["extra_info"]["benchmark_family"] for row in rows
                )
            ),
            "tasks": dict(
                Counter(row["extra_info"]["benchmark"] for row in rows)
            ),
            "path": str(path.resolve()),
            "sha256": sha256(path),
        }
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.json"
    fd, temporary = tempfile.mkstemp(
        prefix=".summary.", suffix=".tmp", dir=output_dir
    )
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, summary_path)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-manifest", type=Path, nargs="+", required=True
    )
    parser.add_argument(
        "--validation-manifest", type=Path, nargs="*", default=[]
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--validation-fraction", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--validation-limit", type=int, default=0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = export(
        train_manifests=args.train_manifest,
        validation_manifests=args.validation_manifest,
        output_dir=args.output_dir,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
        train_limit=args.train_limit,
        validation_limit=args.validation_limit,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
