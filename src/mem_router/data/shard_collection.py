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

"""Deterministically repartition an existing collection train manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


SEED = 1729


def _seed(name: str, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{name}".encode()).digest()
    return int.from_bytes(digest[:8], "big")

from mem_router.data.io import atomic_json, atomic_jsonl


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            rows.append(value)
    return rows


def benchmark_family(row: dict[str, Any]) -> str:
    benchmark = str(row.get("benchmark", ""))
    return "lamp" if benchmark.startswith("lamp") else benchmark


def reshard(
    source: Path,
    output_dir: Path,
    *,
    machines: int,
    seed: int = SEED,
) -> dict[str, Any]:
    if machines < 1:
        raise ValueError("machines must be positive")
    rows = load_jsonl(source)
    if not rows:
        raise ValueError(f"source manifest is empty: {source}")

    seen: set[str] = set()
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        uid = str(row.get("uid", ""))
        if not uid or uid in seen:
            raise ValueError(f"source manifest has missing or duplicate UID: {uid!r}")
        seen.add(uid)
        by_family[benchmark_family(row)].append(row)

    shards: dict[int, list[dict[str, Any]]] = {
        machine: [] for machine in range(1, machines + 1)
    }
    for family, family_rows in sorted(by_family.items()):
        family_rows = list(family_rows)
        random.Random(_seed(f"machine-{family}", seed)).shuffle(family_rows)
        for machine in shards:
            shards[machine].extend(family_rows[machine - 1 :: machines])

    counts: dict[str, Any] = {}
    for machine, shard_rows in shards.items():
        random.Random(_seed(f"machine-order-{machine}", seed)).shuffle(shard_rows)
        path = output_dir / f"train.{machines}-shards.machine-{machine}.jsonl"
        atomic_jsonl(shard_rows, path)
        family_counts: dict[str, int] = defaultdict(int)
        for row in shard_rows:
            family_counts[benchmark_family(row)] += 1
        counts[str(machine)] = {
            "total": len(shard_rows),
            "by_benchmark": dict(sorted(family_counts.items())),
            "manifest": str(path.resolve()),
        }

    if sum(item["total"] for item in counts.values()) != len(rows):
        raise AssertionError("re-sharding did not preserve the source row count")
    summary = {
        "source_manifest": str(source.resolve()),
        "total": len(rows),
        "machines": machines,
        "seed": seed,
        "machine_counts": counts,
    }
    atomic_json(summary, output_dir / f"train.{machines}-shards.summary.json")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--machines", type=int, required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    summary = reshard(
        args.source,
        args.output_dir,
        machines=args.machines,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
