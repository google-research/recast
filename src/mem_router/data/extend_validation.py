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

"""Extend a frozen six-family development manifest to equal family quotas."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mem_router.data import manifest
from mem_router.evaluation.benchmarks import benchmark_family
from mem_router.data.io import atomic_json, atomic_jsonl


EXPECTED_FAMILIES = {
    "databench",
    "finqa",
    "hitab",
    "hotpotqa",
    "lamp",
    "multihiertt",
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


def counts(rows: list[Mapping[str, Any]]) -> dict[str, int]:
    return dict(sorted(Counter(
        benchmark_family(str(row["benchmark"])) for row in rows
    ).items()))


def load_uids(path: Path) -> set[str]:
    values: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            uid = str(row.get("uid", "")).strip()
            if not uid:
                raise ValueError(f"{path}:{line_number} has no UID")
            values.add(uid)
    return values


def extend(
    *,
    base_validation: Path,
    source_manifest: Path,
    exclude_manifests: list[Path],
    output_dir: Path,
    per_family: int,
    seed: int,
) -> dict[str, Any]:
    base = manifest.load(base_validation)
    source = manifest.load(source_manifest)
    base_uids = {str(row["uid"]) for row in base}
    if len(base_uids) != len(base):
        raise ValueError("base validation contains duplicate UIDs")
    base_counts = counts(base)
    if set(base_counts) != EXPECTED_FAMILIES:
        raise ValueError(f"unexpected base families: {sorted(base_counts)}")
    if any(value > per_family for value in base_counts.values()):
        raise ValueError("base validation already exceeds a family quota")

    excluded = set(base_uids)
    exclusion_counts: dict[str, int] = {}
    for path in exclude_manifests:
        values = load_uids(path)
        excluded.update(values)
        exclusion_counts[str(path.resolve())] = len(values)

    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    source_seen: set[str] = set()
    for row in source:
        uid = str(row["uid"])
        if uid in source_seen:
            raise ValueError(f"source contains duplicate UID {uid}")
        source_seen.add(uid)
        family = benchmark_family(str(row["benchmark"]))
        if family in EXPECTED_FAMILIES and uid not in excluded:
            by_family[family].append(row)

    additions: list[dict[str, Any]] = []
    addition_counts: dict[str, int] = {}
    for family in sorted(EXPECTED_FAMILIES):
        needed = per_family - base_counts.get(family, 0)
        ordered = sorted(
            by_family[family],
            key=lambda row: stable(
                seed,
                f"validation-extension:{family}",
                str(row["uid"]),
            ),
        )
        if len(ordered) < needed:
            raise ValueError(
                f"{family} has {len(ordered)} eligible rows; need {needed}"
            )
        selected = ordered[:needed]
        additions.extend(selected)
        addition_counts[family] = len(selected)

    additions.sort(
        key=lambda row: stable(seed, "validation-extension-order", str(row["uid"]))
    )
    combined = [*base, *additions]
    combined_uids = {str(row["uid"]) for row in combined}
    if len(combined_uids) != len(combined):
        raise ValueError("extended validation contains duplicate UIDs")
    final_counts = counts(combined)
    if final_counts != {family: per_family for family in sorted(EXPECTED_FAMILIES)}:
        raise ValueError(f"validation is not balanced: {final_counts}")
    addition_uids = {str(row["uid"]) for row in additions}
    leaked = addition_uids & (excluded - base_uids)
    if leaked:
        raise ValueError(f"new validation additions overlap exclusions: {len(leaked)}")

    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "validation.questions.jsonl"
    atomic_jsonl(combined, output)
    summary = {
        "schema_version": 1,
        "method": "sixbench_balanced_development_extension_v1",
        "seed": seed,
        "per_family": per_family,
        "rows": len(combined),
        "unique_uids": len(combined_uids),
        "families": final_counts,
        "base": {
            "path": str(base_validation.resolve()),
            "sha256": sha256(base_validation),
            "rows": len(base),
            "families": base_counts,
        },
        "source_manifest": str(source_manifest.resolve()),
        "exclusion_manifest_uid_counts": exclusion_counts,
        "additions": {
            "rows": len(additions),
            "families": addition_counts,
            "excluded_uid_overlap": len(leaked),
        },
        "paths": {"validation": str(output.resolve())},
        "sha256": {"validation": sha256(output)},
    }
    atomic_json(summary, output_dir / "summary.json")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-validation", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--exclude-manifest", type=Path, action="append", default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--per-family", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20260818)
    args = parser.parse_args()
    summary = extend(
        base_validation=args.base_validation,
        source_manifest=args.source_manifest,
        exclude_manifests=args.exclude_manifest,
        output_dir=args.output_dir,
        per_family=args.per_family,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
