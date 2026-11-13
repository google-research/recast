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

"""Build an equal-data, compact-prompt GRPO reward-screen matrix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from mem_router.data import manifest
from mem_router.training.experiments import (
    FRAMEWORK,
    atomic_json,
    family_counts,
    sha256,
    uid_set,
    write_variant,
)

VARIANT_SPECS = {
    "filtered_binary": ("binary", "filtered", "sft"),
    "filtered_shaped": ("light_shaped", "filtered", "sft"),
    "filtered_evidence_aware": ("evidence_aware", "filtered", "sft"),
    "unfiltered_shaped": ("light_shaped", "unfiltered", "sft"),
    "no_sft_filtered_shaped": ("light_shaped", "filtered", "raw"),
    "no_sft_unfiltered_shaped": ("light_shaped", "unfiltered", "raw"),
}


def _load_summary(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} is not a JSON object")
    return value


def prepare(
    *,
    screen_root: Path,
    filtered_root: Path,
    output_root: Path,
    seed: int,
) -> dict[str, Any]:
    screen_summary = _load_summary(screen_root / "summary.json")
    filtered_summary = _load_summary(filtered_root / "summary.json")
    for label, summary in (
        ("screen", screen_summary),
        ("filtered pool", filtered_summary),
    ):
        if summary.get("framework") != FRAMEWORK:
            raise ValueError(f"{label} is not {FRAMEWORK}")
        policy = summary.get("policy")
        if not isinstance(policy, dict) or policy.get("compact_router_state") is not True:
            raise ValueError(f"{label} was not produced by the compact SFT policy")
    if screen_summary.get("policy") != filtered_summary.get("policy"):
        raise ValueError("screen and filtered pool policy fingerprints differ")
    if int(screen_summary["candidates"]["rows"]) != 1200:
        raise ValueError("expected the 1,200-question compact-policy screen")
    screening = filtered_summary.get("screening", {})
    if int(screening.get("trajectories", 0)) != 4800:
        raise ValueError("expected all 4,800 compact-policy trajectories")
    if int(screening.get("collection_retry_attempts", -1)) != 0:
        raise ValueError("compact-policy screen contains infrastructure failures")

    train = manifest.load(
        filtered_root / "train.mixed.soft_family.questions.jsonl"
    )
    unfiltered = manifest.load(screen_root / "candidates.questions.jsonl")
    validation = manifest.load(filtered_root / "validation.questions.jsonl")
    if len(train) % 8:
        raise ValueError("filtered training rows are not batch-8 complete")
    if len(uid_set(train)) != int(filtered_summary["train"]["unique_uids"]):
        raise ValueError("filtered training UID count differs from summary")
    if len(unfiltered) != 1200 or len(uid_set(unfiltered)) != 1200:
        raise ValueError("unfiltered pool must contain 1,200 unique questions")
    if len(unfiltered) % 8:
        raise ValueError("unfiltered training rows are not batch-8 complete")
    if len(validation) != 300 or len(uid_set(validation)) != 300:
        raise ValueError("reward screen requires the balanced 300-example validation")
    expected_families = {
        "databench": 50,
        "finqa": 50,
        "hitab": 50,
        "hotpotqa": 50,
        "lamp": 50,
        "multihiertt": 50,
    }
    if family_counts(validation) != expected_families:
        raise ValueError("validation is not balanced at 50 examples per family")
    if uid_set(train) & uid_set(validation):
        raise ValueError("training and validation overlap")
    if uid_set(unfiltered) & uid_set(validation):
        raise ValueError("unfiltered training and validation overlap")

    output_root.mkdir(parents=True, exist_ok=True)
    variants: dict[str, Any] = {}
    for name, (reward_mode, pool, initialization) in VARIANT_SPECS.items():
        rows = train if pool == "filtered" else unfiltered
        value = write_variant(
            name=name,
            reward_mode=reward_mode,
            train=rows,
            validation=validation,
            output_root=output_root,
        )
        value["initialization"] = (
            "raw_qwen3.5_9b"
            if initialization == "raw"
            else "compact_router_state_sft_checkpoint_212"
        )
        value["compact_router_state"] = True
        value["pool"] = pool
        value["source_pool_sha256"] = (
            filtered_summary["sha256"]["train"]
            if pool == "filtered"
            else screen_summary["candidates"]["sha256"]
        )
        variants[name] = value
        atomic_json(value, output_root / name / "summary.json")

    filtered_names = [
        name for name, (_, pool, _) in VARIANT_SPECS.items()
        if pool == "filtered"
    ]
    for hash_key in ("train_questions", "train_parquet"):
        hashes = {
            variants[name]["sha256"][hash_key] for name in filtered_names
        }
        if len(hashes) != 1:
            raise RuntimeError(
                f"filtered variants do not share byte-identical {hash_key}"
            )
    unfiltered_names = [
        name for name, (_, pool, _) in VARIANT_SPECS.items()
        if pool == "unfiltered"
    ]
    for hash_key in ("train_questions", "train_parquet"):
        hashes = {
            variants[name]["sha256"][hash_key] for name in unfiltered_names
        }
        if len(hashes) != 1:
            raise RuntimeError(
                f"unfiltered variants do not share byte-identical {hash_key}"
            )
    validation_hashes = {
        value["sha256"]["validation_parquet"] for value in variants.values()
    }
    if len(validation_hashes) != 1:
        raise RuntimeError("all variants must share byte-identical validation")

    steps_per_epoch = len(train) // 8
    summary = {
        "schema_version": 1,
        "method": "compact_policy_equal_data_reward_screen_v1",
        "framework": FRAMEWORK,
        "compact_router_state": True,
        "seed": seed,
        "policy": filtered_summary["policy"],
        "source_screen": str(screen_root.resolve()),
        "source_filtered": str(filtered_root.resolve()),
        "source_screen_candidate_sha256": screen_summary["candidates"]["sha256"],
        "source_filtered_train_sha256": filtered_summary["sha256"]["train"],
        "development_validation_sha256": filtered_summary["sha256"]["validation"],
        "screening": {
            "questions": screening["questions"],
            "trajectories": screening["trajectories"],
            "bucket_counts": screening["bucket_counts"],
        },
        "schedule": {
            "global_batch_size": 8,
            "rows": len(train),
            "unique_uids": len(uid_set(train)),
            "steps_per_epoch": steps_per_epoch,
            "default_epochs": 3,
            "default_steps": 3 * steps_per_epoch,
            "checkpoint_and_validation_frequency": 10,
            "equal_compute_steps": 3 * steps_per_epoch,
            "unfiltered": {
                "rows": len(unfiltered),
                "unique_uids": len(uid_set(unfiltered)),
                "steps_per_epoch": len(unfiltered) // 8,
                "epochs_at_equal_compute": round((3 * steps_per_epoch) / (len(unfiltered) // 8), 4),
            },
        },
        "variants": variants,
    }
    atomic_json(summary, output_root / "summary.json")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen-root", type=Path, required=True)
    parser.add_argument("--filtered-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = prepare(
        screen_root=args.screen_root,
        filtered_root=args.filtered_root,
        output_root=args.output_root,
        seed=args.seed,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
