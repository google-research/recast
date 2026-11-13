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

"""Prepare leakage-free pilot/full manifests for neutral direct-compose collection."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from mem_router.data.io import atomic_json, atomic_jsonl


FAMILIES = (
    "databench",
    "finqa",
    "hitab",
    "hotpotqa",
    "lamp",
    "multihiertt",
)


def family(row: dict[str, Any]) -> str:
    benchmark = str(row.get("benchmark", "")).casefold()
    return "lamp" if benchmark.startswith("lamp") else benchmark


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} is not an object")
            yield row


def rank(seed: int, namespace: str, uid: str) -> str:
    return hashlib.sha256(f"{seed}:{namespace}:{uid}".encode()).hexdigest()


def select(
    rows: Iterable[dict[str, Any]],
    count: int,
    *,
    seed: int,
    namespace: str,
    excluded_uids: set[str] | None = None,
) -> list[dict[str, Any]]:
    excluded = excluded_uids or set()
    candidates: list[tuple[str, str, dict[str, Any]]] = []
    seen: set[str] = set()
    for row in rows:
        uid = str(row.get("uid", ""))
        if not uid or uid in seen:
            raise ValueError(f"missing or duplicate UID in {namespace}: {uid!r}")
        seen.add(uid)
        if uid in excluded:
            continue
        candidates.append((rank(seed, namespace, uid), uid, row))
    if len(candidates) < count:
        raise ValueError(
            f"{namespace}: requested {count} rows but only "
            f"{len(candidates)} are available"
        )
    candidates.sort(key=lambda value: (value[0], value[1]))
    return [value[2] for value in candidates[:count]]


def validate_unique(rows: Iterable[dict[str, Any]], label: str) -> set[str]:
    seen: set[str] = set()
    for row in rows:
        uid = str(row.get("uid", ""))
        if not uid or uid in seen:
            raise ValueError(f"{label} has missing or duplicate UID: {uid!r}")
        seen.add(uid)
    return seen


def select_grouped_validation(rows: list[dict[str, Any]], count: int, *, groups: int, seed: int) -> tuple[list[dict[str, Any]], set[str], list[str]]:
    """Randomly choose DataBench tables, then questions within those tables."""
    if count % groups:
        raise ValueError("DataBench validation count must divide its group count")
    quota = count // groups
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        name = str((row.get("metadata") or {}).get("dataset", ""))
        if not name:
            raise ValueError("DataBench row has no metadata.dataset")
        grouped[name].append(row)
    eligible = [name for name, values in grouped.items() if len(values) >= quota]
    eligible.sort(key=lambda name: (rank(seed, "validation:databench:group", name), name))
    selected_groups = eligible[:groups]
    if len(selected_groups) != groups:
        raise ValueError("not enough DataBench groups for validation")
    selected, reserved = [], set()
    for name in selected_groups:
        reserved.update(str(row["uid"]) for row in grouped[name])
        selected.extend(select(grouped[name], quota, seed=seed, namespace=f"validation:databench:{name}"))
    return selected, reserved, selected_groups


def select_pilot(
    full_path: Path, per_family: int, seed: int
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(full_path):
        grouped[family(row)].append(row)
    if set(grouped) != set(FAMILIES):
        raise ValueError(
            f"full pool families are {sorted(grouped)}; expected {list(FAMILIES)}"
        )

    output: list[dict[str, Any]] = []
    for name in FAMILIES:
        if name != "lamp":
            output.extend(select(
                grouped[name], per_family, seed=seed,
                namespace=f"pilot:{name}",
            ))
            continue
        by_variant: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in grouped[name]:
            by_variant[str(row["benchmark"])].append(row)
        variants = sorted(by_variant)
        quotient, remainder = divmod(per_family, len(variants))
        for index, variant in enumerate(variants):
            quota = quotient + int(index < remainder)
            output.extend(select(
                by_variant[variant], quota, seed=seed,
                namespace=f"pilot:{variant}",
            ))
    output.sort(key=lambda row: rank(seed, "pilot-order", str(row["uid"])))
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-train", type=Path,
        default=Path("data/prepared/fourbench_train.jsonl"),
    )
    parser.add_argument(
        "--hitab-train", type=Path,
        default=Path("data/manifests/hitab_train.jsonl"),
    )
    parser.add_argument(
        "--hitab-validation", type=Path,
        default=Path("data/manifests/hitab_dev.jsonl"),
    )
    parser.add_argument(
        "--databench", type=Path,
        default=Path("data/manifests/databench_lite.jsonl"),
    )
    parser.add_argument("--core-validation", type=Path, required=True)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("data/collection/sixbench"),
    )
    parser.add_argument("--pilot-per-family", type=int, default=120)
    parser.add_argument("--hitab-full", type=int, default=1750)
    parser.add_argument("--databench-full", type=int, default=1750)
    parser.add_argument("--extra-validation-per-family", type=int, default=25)
    parser.add_argument("--seed", type=int, default=314159)
    args = parser.parse_args()
    if min(
        args.pilot_per_family,
        args.hitab_full,
        args.databench_full,
        args.extra_validation_per_family,
    ) < 1:
        parser.error("all collection sizes must be positive")

    core_validation = list(read_jsonl(args.core_validation))
    core_uids = validate_unique(core_validation, "core validation")
    expected_core = Counter(family(row) for row in core_validation)
    expected_families = {"finqa", "hotpotqa", "lamp", "multihiertt"}
    if set(expected_core) != expected_families:
        raise ValueError(
            "core validation must contain the four non-table benchmark families: "
            f"{dict(expected_core)}"
        )

    hitab_validation = select(
        read_jsonl(args.hitab_validation),
        args.extra_validation_per_family,
        seed=args.seed,
        namespace="validation:hitab",
        excluded_uids=core_uids,
    )
    databench_rows = list(read_jsonl(args.databench))
    databench_validation, databench_reserved, databench_validation_groups = (
        select_grouped_validation(
            databench_rows,
            args.extra_validation_per_family,
            groups=5,
            seed=args.seed,
        )
    )
    validation_extra = hitab_validation + databench_validation
    validation_uids = (
        core_uids
        | validate_unique(validation_extra, "supplementary validation")
        | databench_reserved
    )

    hitab_train = select(
        read_jsonl(args.hitab_train), args.hitab_full,
        seed=args.seed, namespace="full:hitab",
        excluded_uids=validation_uids,
    )
    databench_train = select(
        databench_rows, args.databench_full,
        seed=args.seed, namespace="full:databench",
        excluded_uids=validation_uids,
    )

    base_counts: Counter[str] = Counter()
    validation_excluded_counts: Counter[str] = Counter()
    base_seen: set[str] = set()

    def full_rows() -> Iterable[dict[str, Any]]:
        for row in read_jsonl(args.base_train):
            uid = str(row.get("uid", ""))
            name = family(row)
            if name not in FAMILIES or name in {"hitab", "databench"}:
                raise ValueError(f"unexpected base benchmark family: {name!r}")
            if not uid or uid in base_seen:
                raise ValueError(f"base train has missing or duplicate UID: {uid!r}")
            if uid in validation_uids:
                validation_excluded_counts[str(row.get("benchmark", ""))] += 1
                continue
            base_seen.add(uid)
            base_counts[str(row.get("benchmark", ""))] += 1
            yield row
        for row in hitab_train + databench_train:
            uid = str(row["uid"])
            if uid in base_seen or uid in validation_uids:
                raise ValueError(f"table training UID collision: {uid}")
            base_seen.add(uid)
            yield row

    args.output_dir.mkdir(parents=True, exist_ok=True)
    full_path = args.output_dir / "full.jsonl"
    atomic_jsonl(full_rows(), full_path)
    pilot = select_pilot(full_path, args.pilot_per_family, args.seed)
    pilot_uids = validate_unique(pilot, "pilot")
    atomic_jsonl(pilot, args.output_dir / "pilot720.jsonl")
    atomic_jsonl(
        (row for row in read_jsonl(full_path) if str(row["uid"]) not in pilot_uids),
        args.output_dir / "full.remainder_after_pilot.jsonl",
    )
    atomic_jsonl(core_validation, args.output_dir / "validation.core200.jsonl")
    atomic_jsonl(
        core_validation + validation_extra,
        args.output_dir / "validation.extended250.jsonl",
    )

    full_counts = Counter(family(row) for row in read_jsonl(full_path))
    pilot_counts = Counter(family(row) for row in pilot)
    pilot_benchmarks = Counter(str(row["benchmark"]) for row in pilot)
    summary = {
        "schema_version": 1,
        "seed": args.seed,
        "framework": "direct-compose-minimal",
        "collection_policy": {
            "initial_attempts": [0, 1],
            "attempt_2": "only if attempts 0 and 1 have no success",
            "attempt_3": "only if attempts 0 through 2 have no success",
            "max_attempts": 4,
            "router_max_repairs": 1,
        },
        "full_questions": sum(full_counts.values()),
        "full_counts_by_family": dict(sorted(full_counts.items())),
        "base_counts_by_benchmark": dict(sorted(base_counts.items())),
        "source_rows_reserved_for_validation": dict(
            sorted(validation_excluded_counts.items())
        ),
        "pilot_questions": len(pilot),
        "pilot_counts_by_family": dict(sorted(pilot_counts.items())),
        "pilot_counts_by_benchmark": dict(sorted(pilot_benchmarks.items())),
        "remainder_questions": sum(full_counts.values()) - len(pilot),
        "validation": {
            "core_questions": len(core_validation),
            "core_counts_by_family": dict(sorted(expected_core.items())),
            "core_provenance": str(args.core_validation.resolve()),
            "extended_questions": len(core_validation) + len(validation_extra),
            "supplement_counts_by_family": dict(sorted(Counter(
                family(row) for row in validation_extra
            ).items())),
            "databench_held_out_tables": databench_validation_groups,
            "databench_reserved_questions": len(databench_reserved),
            "training_uid_overlap": 0,
        },
        "paths": {
            "full": str(full_path.resolve()),
            "pilot": str((args.output_dir / "pilot720.jsonl").resolve()),
            "remainder": str(
                (args.output_dir / "full.remainder_after_pilot.jsonl").resolve()
            ),
            "validation_core": str(
                (args.output_dir / "validation.core200.jsonl").resolve()
            ),
            "validation_extended": str(
                (args.output_dir / "validation.extended250.jsonl").resolve()
            ),
        },
    }
    atomic_json(summary, args.output_dir / "summary.json")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
