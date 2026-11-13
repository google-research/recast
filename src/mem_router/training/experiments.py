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

"""Build final code-only GRPO variants and a sealed fresh test manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from mem_router.data import manifest
from mem_router.evaluation.benchmarks import benchmark_family
from mem_router.data.io import atomic_json, atomic_jsonl
from mem_router.training.grpo_dataset import atomic_parquet, row_for_example

FRAMEWORK = "direct-code-minimal"
VARIANTS = {
    "filtered_binary": "binary",
    "filtered_shaped": "light_shaped",
    "unfiltered_binary": "binary",
    "no_sft_binary": "binary",
}


def stable(seed: int, salt: str, value: str) -> int:
    digest = hashlib.sha256(f"{seed}:{salt}:{value}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def uid_set(rows: list[Mapping[str, Any]]) -> set[str]:
    return {str(row["uid"]) for row in rows}


def jsonl_uid_set(path: Path) -> set[str]:
    """Read UIDs from either question manifests or trajectory JSONL files."""
    values: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if not line.strip():
                continue
            row = json.loads(line)
            uid = str(row.get("uid", "")).strip()
            if not uid:
                raise ValueError(f"{path} row {index} has no UID")
            values.add(uid)
    return values


def family_counts(rows: list[Mapping[str, Any]]) -> dict[str, int]:
    return dict(sorted(Counter(
        benchmark_family(str(row["benchmark"])) for row in rows
    ).items()))


def benchmark_counts(rows: list[Mapping[str, Any]]) -> dict[str, int]:
    return dict(sorted(Counter(str(row["benchmark"]) for row in rows).items()))


def assert_unique(rows: list[Mapping[str, Any]], label: str) -> None:
    if len(rows) != len(uid_set(rows)):
        raise ValueError(f"{label} contains duplicate UIDs")


def write_variant(
    *,
    name: str,
    reward_mode: str,
    train: list[dict[str, Any]],
    validation: list[dict[str, Any]],
    output_root: Path,
) -> dict[str, Any]:
    if len(train) % 8:
        raise ValueError(f"{name} has {len(train)} rows, not a complete batch-8 set")
    train_uids = uid_set(train)
    validation_uids = uid_set(validation)
    if train_uids & validation_uids:
        raise ValueError(f"{name} overlaps development validation")
    root = output_root / name
    train_questions = root / "train.questions.jsonl"
    validation_questions = root / "validation.questions.jsonl"
    train_parquet = root / "grpo" / "train.parquet"
    validation_parquet = root / "grpo" / "validation.parquet"
    atomic_jsonl(train, train_questions)
    atomic_jsonl(validation, validation_questions)
    atomic_parquet(
        [row_for_example(row, split="train", index=index) for index, row in enumerate(train)],
        train_parquet,
    )
    atomic_parquet(
        [
            row_for_example(row, split="validation", index=index)
            for index, row in enumerate(validation)
        ],
        validation_parquet,
    )
    return {
        "framework": FRAMEWORK,
        "reward_mode": reward_mode,
        "initialization": "raw_qwen3.5-9b" if name == "no_sft_binary" else "code_only_sft_checkpoint_212",
        "train": {
            "rows": len(train),
            "unique_uids": len(train_uids),
            "families": family_counts(train),
            "benchmarks": benchmark_counts(train),
            "steps_batch_8": len(train) // 8,
        },
        "validation": {
            "rows": len(validation),
            "unique_uids": len(validation_uids),
            "families": family_counts(validation),
            "uid_overlap": len(train_uids & validation_uids),
        },
        "paths": {
            "root": str(root.resolve()),
            "train_questions": str(train_questions.resolve()),
            "validation_questions": str(validation_questions.resolve()),
            "train_parquet": str(train_parquet.resolve()),
            "validation_parquet": str(validation_parquet.resolve()),
        },
        "sha256": {
            "train_questions": sha256(train_questions),
            "validation_questions": sha256(validation_questions),
            "train_parquet": sha256(train_parquet),
            "validation_parquet": sha256(validation_parquet),
        },
    }


def prepare_variants(
    *, screen_root: Path, filtered_root: Path, output_root: Path, seed: int
) -> dict[str, Any]:
    screen_summary = json.loads((screen_root / "summary.json").read_text())
    filtered_summary = json.loads((filtered_root / "summary.json").read_text())
    if screen_summary.get("framework") != FRAMEWORK:
        raise ValueError("screen was not produced by direct-code-minimal")
    if filtered_summary.get("framework") != FRAMEWORK:
        raise ValueError("filtered pool was not produced by direct-code-minimal")
    if int(screen_summary["candidates"]["rows"]) != 1200:
        raise ValueError("expected the final 1,200-question screen")
    if int(filtered_summary["screening"]["trajectories"]) != 4800:
        raise ValueError("expected all 4,800 final screen trajectories")
    if int(filtered_summary["screening"]["collection_retry_attempts"]) != 0:
        raise ValueError("final screen contains infrastructure failures")

    filtered = manifest.load(filtered_root / "train.mixed.soft_family.questions.jsonl")
    unfiltered = manifest.load(screen_root / "candidates.questions.jsonl")
    validation = manifest.load(filtered_root / "validation.questions.jsonl")
    assert_unique(unfiltered, "unfiltered candidates")
    assert_unique(validation, "development validation")
    if uid_set(unfiltered) & uid_set(validation):
        raise ValueError("unfiltered candidates overlap development validation")

    output_root.mkdir(parents=True, exist_ok=True)
    variants = {}
    for name, reward_mode in VARIANTS.items():
        rows = unfiltered if name == "unfiltered_binary" else filtered
        variants[name] = write_variant(
            name=name,
            reward_mode=reward_mode,
            train=rows,
            validation=validation,
            output_root=output_root,
        )
        atomic_json(variants[name], output_root / name / "summary.json")
    summary = {
        "schema_version": 1,
        "method": "final_code_only_three_machine_grpo_matrix_v1",
        "framework": FRAMEWORK,
        "seed": seed,
        "source_screen": str(screen_root.resolve()),
        "source_filtered": str(filtered_root.resolve()),
        "screen_candidate_sha256": sha256(screen_root / "candidates.questions.jsonl"),
        "development_validation_sha256": sha256(filtered_root / "validation.questions.jsonl"),
        "variants": variants,
    }
    atomic_json(summary, output_root / "summary.json")
    return summary


def source_group(row: Mapping[str, Any]) -> str | None:
    benchmark = str(row.get("benchmark", ""))
    metadata = row.get("metadata")
    metadata = metadata if isinstance(metadata, Mapping) else {}
    if benchmark == "databench":
        value = metadata.get("dataset")
    elif benchmark == "hitab":
        value = metadata.get("table_id")
    elif benchmark == "finqa":
        value = str(row.get("uid", "")).split(":", 1)[-1].rsplit("-", 1)[0]
    else:
        value = None
    return f"{benchmark}:{value}" if value not in {None, ""} else None


def select_lamp(rows: list[dict[str, Any]], *, limit: int, seed: int) -> list[dict[str, Any]]:
    by_variant: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_variant[str(row["benchmark"])].append(row)
    selected: list[dict[str, Any]] = []
    variants = sorted(by_variant)
    for index, variant in enumerate(variants):
        quota = limit // len(variants) + int(index < limit % len(variants))
        ordered = sorted(
            by_variant[variant],
            key=lambda row: stable(seed, f"fresh-test:{variant}", str(row["uid"])),
        )
        if len(ordered) < quota:
            raise ValueError(f"{variant} has only {len(ordered)} fresh rows; need {quota}")
        selected.extend(ordered[:quota])
    return selected


def prepare_fresh_test(
    *,
    source_manifest: Path,
    exclude_jsonls: list[Path],
    group_reference_manifests: list[Path],
    output_dir: Path,
    per_family: int,
    seed: int,
) -> dict[str, Any]:
    source = [
        row for row in manifest.load(source_manifest)
        if benchmark_family(str(row["benchmark"])) != "crag"
    ]
    assert_unique(source, "fresh-test source")
    excluded: set[str] = set()
    exclusion_counts = {}
    for path in exclude_jsonls:
        values = jsonl_uid_set(path)
        excluded.update(values)
        exclusion_counts[str(path.resolve())] = len(values)
    eligible = [row for row in source if str(row["uid"]) not in excluded]
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in eligible:
        by_family[benchmark_family(str(row["benchmark"]))].append(row)
    expected_families = {"databench", "finqa", "hitab", "hotpotqa", "lamp", "multihiertt"}
    if set(by_family) != expected_families:
        raise ValueError(f"fresh-test families differ: {sorted(by_family)}")

    selected: list[dict[str, Any]] = []
    for family in sorted(by_family):
        if family == "lamp":
            selected.extend(select_lamp(by_family[family], limit=per_family, seed=seed))
            continue
        ordered = sorted(
            by_family[family],
            key=lambda row: stable(seed, f"fresh-test:{family}", str(row["uid"])),
        )
        if len(ordered) < per_family:
            raise ValueError(f"{family} has only {len(ordered)} fresh rows")
        selected.extend(ordered[:per_family])
    selected.sort(key=lambda row: stable(seed, "fresh-test:order", str(row["uid"])))
    assert_unique(selected, "fresh test")
    selected_uids = uid_set(selected)
    if selected_uids & excluded:
        raise ValueError("fresh test overlaps an excluded manifest")

    reference_rows = [
        row for path in group_reference_manifests for row in manifest.load(path)
    ]
    reference_groups = {
        group for row in reference_rows if (group := source_group(row)) is not None
    }
    selected_groups: dict[str, set[str]] = defaultdict(set)
    overlapping_groups: dict[str, set[str]] = defaultdict(set)
    for row in selected:
        group = source_group(row)
        if group is None:
            continue
        family = benchmark_family(str(row["benchmark"]))
        selected_groups[family].add(group)
        if group in reference_groups:
            overlapping_groups[family].add(group)

    output_dir.mkdir(parents=True, exist_ok=True)
    questions = output_dir / "fresh_test.questions.jsonl"
    atomic_jsonl(selected, questions)
    summary = {
        "schema_version": 1,
        "method": "sealed_instance_held_out_six_family_test_v1",
        "seed": seed,
        "framework": FRAMEWORK,
        "selection": "random deterministic, equal family quota, LaMP variant stratified",
        "source_manifest": str(source_manifest.resolve()),
        "source_rows": len(source),
        "excluded_uid_union": len(excluded),
        "exclusion_manifest_uid_counts": exclusion_counts,
        "eligible_rows": len(eligible),
        "rows": len(selected),
        "unique_uids": len(selected_uids),
        "families": family_counts(selected),
        "benchmarks": benchmark_counts(selected),
        "excluded_uid_overlap": len(selected_uids & excluded),
        "source_group_audit": {
            "definition": "DataBench dataset, HiTab table_id, FinQA document; other families UID-only",
            "selected_unique_groups": {
                key: len(value) for key, value in sorted(selected_groups.items())
            },
            "groups_seen_in_sft_source": {
                key: len(value) for key, value in sorted(overlapping_groups.items())
            },
            "interpretation": "instance-held-out; group overlap is reported and not claimed absent",
        },
        "sealed_policy": "Do not evaluate checkpoints on this manifest; use once after final development selection.",
        "paths": {"questions": str(questions.resolve())},
        "sha256": {"questions": sha256(questions)},
    }
    atomic_json(summary, output_dir / "summary.json")
    return summary


def audit_runtime_paths(data_root: Path) -> dict[str, Any]:
    missing: set[str] = set()
    checked: set[str] = set()
    rows = 0
    for split in ("train", "validation"):
        parquet = data_root / "grpo" / f"{split}.parquet"
        if not parquet.is_file():
            raise FileNotFoundError(parquet)
        frame = pd.read_parquet(parquet, columns=["extra_info"])
        rows += len(frame)
        for extra_info in frame["extra_info"]:
            example = json.loads(extra_info["trajectory_example"])
            for record in example.get("records", []) or []:
                metadata = record.get("metadata") if isinstance(record, Mapping) else None
                metadata = metadata if isinstance(metadata, Mapping) else {}
                value = metadata.get("absolute_path")
                if not value:
                    continue
                path = Path(str(value))
                checked.add(str(path))
                if not path.is_file():
                    missing.add(str(path))
    result = {
        "data_root": str(data_root.resolve()),
        "rows_checked": rows,
        "runtime_paths_checked": len(checked),
        "missing_runtime_paths": sorted(missing),
    }
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} runtime source files are missing; first: {sorted(missing)[0]}"
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    variants = subparsers.add_parser("variants")
    variants.add_argument("--screen-root", type=Path, required=True)
    variants.add_argument("--filtered-root", type=Path, required=True)
    variants.add_argument("--output-root", type=Path, required=True)
    variants.add_argument("--seed", type=int, default=42)

    fresh = subparsers.add_parser("fresh-test")
    fresh.add_argument("--source-manifest", type=Path, required=True)
    fresh.add_argument("--exclude-jsonl", type=Path, action="append", default=[])
    fresh.add_argument("--group-reference-manifest", type=Path, action="append", default=[])
    fresh.add_argument("--output-dir", type=Path, required=True)
    fresh.add_argument("--per-family", type=int, default=50)
    fresh.add_argument("--seed", type=int, default=20260816)

    audit = subparsers.add_parser("audit")
    audit.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "variants":
        summary = prepare_variants(
            screen_root=args.screen_root,
            filtered_root=args.filtered_root,
            output_root=args.output_root,
            seed=args.seed,
        )
    elif args.command == "fresh-test":
        summary = prepare_fresh_test(
            source_manifest=args.source_manifest,
            exclude_jsonls=args.exclude_jsonl,
            group_reference_manifests=args.group_reference_manifest,
            output_dir=args.output_dir,
            per_family=args.per_family,
            seed=args.seed,
        )
    else:
        summary = audit_runtime_paths(args.data_root)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
