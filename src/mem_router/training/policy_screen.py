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

"""Prepare and finalize the distributed code-only pass@4 policy screen."""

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
from mem_router.training.grpo_dataset import atomic_parquet, row_for_example
from mem_router.training.variance import soft_balance_mixed
from mem_router.training.grpo_only_dataset import select_balanced


FRAMEWORK = "direct-code-minimal"


def stable(seed: int, salt: str, value: str) -> int:
    digest = hashlib.sha256(f"{seed}:{salt}:{value}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def family_counts(rows: list[Mapping[str, Any]]) -> dict[str, int]:
    return dict(sorted(Counter(
        benchmark_family(str(row["benchmark"])) for row in rows
    ).items()))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(
    *,
    source_manifests: list[Path],
    question_stats: Path,
    validation_questions: Path,
    output_dir: Path,
    candidate_limit: int,
    machines: int,
    seed: int,
    policy_name: str = "code_only_sft_checkpoint_212",
    compact_router_state: bool = False,
    checkpoint_adapter_sha256: str = "",
    checkpoint_config_sha256: str = "",
) -> dict[str, Any]:
    if machines < 1:
        raise ValueError("machines must be positive")
    source_rows = [
        row
        for path in source_manifests
        for row in manifest.load(path)
        if benchmark_family(str(row["benchmark"])) != "crag"
    ]
    source = {str(row["uid"]): row for row in source_rows}
    if len(source) != len(source_rows):
        raise ValueError("source manifests contain duplicate UIDs")

    stats = load_jsonl(question_stats)
    stat_by_uid = {str(row["uid"]): row for row in stats}
    eligible = [
        source[str(row["uid"])]
        for row in stats
        if str(row.get("reward_stage")) in {"stage_a", "stage_b"}
        and str(row["uid"]) in source
    ]
    candidates = select_balanced(eligible, limit=candidate_limit, seed=seed)
    validation = [
        row
        for row in manifest.load(validation_questions)
        if benchmark_family(str(row["benchmark"])) != "crag"
    ]
    candidate_uids = {str(row["uid"]) for row in candidates}
    validation_uids = {str(row["uid"]) for row in validation}
    if candidate_uids & validation_uids:
        raise ValueError("screen candidates overlap held-out validation")

    output_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = output_dir / "shards"
    grpo_dir = output_dir / "screen"
    candidates_path = output_dir / "candidates.questions.jsonl"
    validation_path = output_dir / "validation.questions.jsonl"
    screen_parquet = grpo_dir / "validation.parquet"
    atomic_jsonl(candidates, candidates_path)
    atomic_jsonl(validation, validation_path)
    atomic_parquet(
        [
            row_for_example(row, split="policy_screen", index=index)
            for index, row in enumerate(candidates)
        ],
        screen_parquet,
    )

    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        by_family[benchmark_family(str(row["benchmark"]))].append(row)
    shards: list[list[dict[str, Any]]] = [[] for _ in range(machines)]
    for family_index, (family, rows) in enumerate(sorted(by_family.items())):
        ordered = sorted(
            rows,
            key=lambda row: stable(seed, f"shard:{family}", str(row["uid"])),
        )
        for index, row in enumerate(ordered):
            # Rotate each family's remainder across machines.
            shards[(index + family_index) % machines].append(row)
    shard_summaries: dict[str, Any] = {}
    for machine, rows in enumerate(shards, start=1):
        rows.sort(key=lambda row: stable(seed, f"machine:{machine}", str(row["uid"])))
        path = shards_dir / f"machine-{machine}.questions.jsonl"
        atomic_jsonl(rows, path)
        shard_summaries[str(machine)] = {
            "rows": len(rows),
            "families": family_counts(rows),
            "path": str(path.resolve()),
            "sha256": sha256(path),
        }
    if sum(item["rows"] for item in shard_summaries.values()) != len(candidates):
        raise AssertionError("sharding did not preserve every candidate")

    summary = {
        "schema_version": 2,
        "method": "final_code_only_distributed_pass4_screen_v2",
        "framework": FRAMEWORK,
        "seed": seed,
        "candidate_limit": candidate_limit,
        "policy": {
            "name": policy_name,
            "compact_router_state": bool(compact_router_state),
            "checkpoint_adapter_sha256": checkpoint_adapter_sha256,
            "checkpoint_config_sha256": checkpoint_config_sha256,
        },
        "candidates": {
            "rows": len(candidates),
            "unique_uids": len(candidate_uids),
            "families": family_counts(candidates),
            "difficulty": dict(sorted(Counter(
                str(stat_by_uid[str(row["uid"])]["reward_stage"])
                for row in candidates
            ).items())),
            "path": str(candidates_path.resolve()),
            "sha256": sha256(candidates_path),
        },
        "eligible_before_limit": {
            "rows": len(eligible),
            "families": family_counts(eligible),
        },
        "validation": {
            "rows": len(validation),
            "families": family_counts(validation),
            "uid_overlap": len(candidate_uids & validation_uids),
            "path": str(validation_path.resolve()),
            "sha256": sha256(validation_path),
        },
        "machines": machines,
        "shards": shard_summaries,
        "screen_parquet": str(screen_parquet.resolve()),
    }
    atomic_json(summary, output_dir / "summary.json")
    return summary


def route_label(action: Mapping[str, Any]) -> str:
    kind = str(action.get("action", "")).upper()
    if kind == "CALL_PRIMITIVE":
        return "primitive"
    if kind == "SYNTHESIZE":
        return str(action.get("level", "unknown")).lower()
    if kind == "ACCEPT_CONTEXT":
        return "accept"
    return "unknown"


def trajectory_routes(row: Mapping[str, Any]) -> tuple[str, list[str]]:
    routes = [
        route_label(action)
        for turn in row.get("trace", []) or []
        if isinstance(turn, Mapping)
        and isinstance((action := turn.get("action")), Mapping)
        and route_label(action) not in {"accept", "unknown"}
    ]
    return (routes[0] if routes else "none", sorted(set(routes)))


def balanced_training_rows(
    rows: list[dict[str, Any]], *, seed: int, batch_size: int, max_rows: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cap = max_rows - (max_rows % batch_size)
    if cap < batch_size:
        raise ValueError("max rows must contain at least one complete batch")
    if len(rows) > cap:
        selected = select_balanced(rows, limit=cap, seed=seed)
        return selected, {
            "method": "family_balanced_unique_downsample",
            "max_rows": max_rows,
            "balanced_rows": family_counts(selected),
            "complete_batches": len(selected) // batch_size,
        }
    balanced, summary = soft_balance_mixed(rows, seed=seed, batch_size=batch_size)
    if len(balanced) > cap:
        balanced = balanced[:cap]
        summary = {
            "method": "truncate_soft_family_repeats_at_runtime_cap",
            "max_rows": max_rows,
            "balanced_rows": family_counts(balanced),
            "complete_batches": len(balanced) // batch_size,
        }
    return balanced, summary


def finalize(
    *,
    result_files: list[Path],
    candidates_path: Path,
    validation_path: Path,
    question_stats: Path,
    output_dir: Path,
    k: int,
    batch_size: int,
    max_train_rows: int,
    seed: int,
    screen_summary_path: Path | None = None,
) -> dict[str, Any]:
    candidates = manifest.load(candidates_path)
    candidate_by_uid = {str(row["uid"]): row for row in candidates}
    if len(candidate_by_uid) != len(candidates):
        raise ValueError("candidate manifest contains duplicate UIDs")
    policy: dict[str, Any] = {
        "name": "legacy_code_only_sft_checkpoint_212",
        "compact_router_state": False,
        "checkpoint_adapter_sha256": "",
        "checkpoint_config_sha256": "",
    }
    if screen_summary_path is not None:
        screen_summary = json.loads(screen_summary_path.read_text(encoding="utf-8"))
        if str(screen_summary.get("framework")) != FRAMEWORK:
            raise ValueError("screen summary framework does not match")
        recorded_candidates = str(
            screen_summary.get("candidates", {}).get("sha256", "")
        )
        recorded_validation = str(
            screen_summary.get("validation", {}).get("sha256", "")
        )
        if recorded_candidates and recorded_candidates != sha256(candidates_path):
            raise ValueError("candidate manifest does not match screen summary")
        if recorded_validation and recorded_validation != sha256(validation_path):
            raise ValueError("validation manifest does not match screen summary")
        recorded_policy = screen_summary.get("policy")
        if isinstance(recorded_policy, Mapping):
            policy = dict(recorded_policy)
    stage_by_uid = {
        str(row["uid"]): str(row.get("reward_stage", "unknown"))
        for row in load_jsonl(question_stats)
    }

    by_key: dict[tuple[str, int], dict[str, Any]] = {}
    for path in result_files:
        for row in load_jsonl(path):
            uid = str(row.get("uid", ""))
            sample = int(row.get("sample_index", -1))
            if uid not in candidate_by_uid:
                raise ValueError(f"unexpected result UID {uid!r} in {path}")
            if sample < 0 or sample >= k:
                raise ValueError(f"invalid sample index for {uid}: {sample}")
            key = (uid, sample)
            previous = by_key.get(key)
            if previous is not None and previous != row:
                raise ValueError(f"conflicting duplicate trajectory {key}")
            by_key[key] = row
    expected = {(uid, sample) for uid in candidate_by_uid for sample in range(k)}
    missing = expected - set(by_key)
    if missing:
        raise ValueError(f"screen is missing {len(missing)} UID/sample trajectories")

    pools: dict[str, list[dict[str, Any]]] = {
        "mixed": [],
        "all_success": [],
        "all_failure": [],
        "collection_retry": [],
    }
    annotations: list[dict[str, Any]] = []
    action_summary: dict[str, Counter[str]] = defaultdict(Counter)
    action_success_summary: dict[str, Counter[str]] = defaultdict(Counter)
    merged_rows: list[dict[str, Any]] = []
    for uid, question in candidate_by_uid.items():
        attempts = [by_key[(uid, sample)] for sample in range(k)]
        merged_rows.extend(attempts)
        infra = [
            row for row in attempts if row.get("error") or row.get("judge_error")
        ]
        successes = sum(float(row.get("reward", 0.0) or 0.0) >= 0.5 for row in attempts)
        if infra:
            bucket = "collection_retry"
        elif successes == 0:
            bucket = "all_failure"
        elif successes == k:
            bucket = "all_success"
        else:
            bucket = "mixed"
        pools[bucket].append(question)

        attempt_summaries = []
        family = benchmark_family(str(question["benchmark"]))
        for row in attempts:
            if str(row.get("framework", "")) != FRAMEWORK:
                raise ValueError(
                    f"trajectory {uid}/{row['sample_index']} used the wrong framework"
                )
            initial, used = trajectory_routes(row)
            if "compose" in used:
                raise ValueError(f"code-only trajectory {uid} used compose")
            action_summary[f"{family}:{bucket}:initial"][initial] += 1
            for action in used:
                action_summary[f"{family}:{bucket}:used"][action] += 1
            if float(row.get("reward", 0.0) or 0.0) >= 0.5:
                action_success_summary[f"{family}:{bucket}:initial"][initial] += 1
                for action in used:
                    action_success_summary[f"{family}:{bucket}:used"][action] += 1
            attempt_summaries.append({
                "sample_index": int(row["sample_index"]),
                "success": bool(float(row.get("reward", 0.0) or 0.0) >= 0.5),
                "initial_route": initial,
                "used_routes": used,
                "pipeline_error": row.get("error"),
                "judge_error": row.get("judge_error"),
            })
        rate = successes / k
        annotations.append({
            "uid": uid,
            "benchmark": question["benchmark"],
            "family": family,
            "collection_difficulty": stage_by_uid.get(uid, "unknown"),
            "successes": successes,
            "attempts": k,
            "success_rate": rate,
            "reward_variance": rate * (1.0 - rate),
            "bucket": bucket,
            "infrastructure_error_attempts": len(infra),
            "attempt_summaries": attempt_summaries,
        })

    validation = manifest.load(validation_path)
    mixed_uids = {str(row["uid"]) for row in pools["mixed"]}
    validation_uids = {str(row["uid"]) for row in validation}
    if mixed_uids & validation_uids:
        raise ValueError("mixed training pool overlaps validation")
    train, balancing = balanced_training_rows(
        pools["mixed"],
        seed=seed,
        batch_size=batch_size,
        max_rows=max_train_rows,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    grpo_dir = output_dir / "grpo"
    paths = {
        "merged_trajectories": output_dir / "screening.merged.jsonl",
        "annotations": output_dir / "screening.annotations.jsonl",
        "mixed": output_dir / "train.mixed.unique.questions.jsonl",
        "train": output_dir / "train.mixed.soft_family.questions.jsonl",
        "all_success": output_dir / "reserve.all_success.questions.jsonl",
        "all_failure": output_dir / "reserve.all_failure.questions.jsonl",
        "collection_retry": output_dir / "reserve.collection_retry.questions.jsonl",
        "validation": output_dir / "validation.questions.jsonl",
        "train_parquet": grpo_dir / "train.parquet",
        "validation_parquet": grpo_dir / "validation.parquet",
    }
    merged_rows.sort(key=lambda row: (str(row["uid"]), int(row["sample_index"])))
    annotations.sort(key=lambda row: stable(seed, "annotation", str(row["uid"])))
    atomic_jsonl(merged_rows, paths["merged_trajectories"])
    atomic_jsonl(annotations, paths["annotations"])
    atomic_jsonl(pools["mixed"], paths["mixed"])
    atomic_jsonl(train, paths["train"])
    atomic_jsonl(pools["all_success"], paths["all_success"])
    atomic_jsonl(pools["all_failure"], paths["all_failure"])
    atomic_jsonl(pools["collection_retry"], paths["collection_retry"])
    atomic_jsonl(validation, paths["validation"])
    atomic_parquet(
        [row_for_example(row, split="train", index=index) for index, row in enumerate(train)],
        paths["train_parquet"],
    )
    atomic_parquet(
        [
            row_for_example(row, split="validation", index=index)
            for index, row in enumerate(validation)
        ],
        paths["validation_parquet"],
    )

    bucket_counts = {bucket: len(rows) for bucket, rows in pools.items()}
    summary = {
        "schema_version": 2,
        "method": "final_code_only_nonzero_variance_grpo_v2",
        "framework": FRAMEWORK,
        "reward_mode": "binary",
        "seed": seed,
        "policy": policy,
        "compact_router_state": bool(policy.get("compact_router_state", False)),
        "screening": {
            "questions": len(candidates),
            "trajectories": len(merged_rows),
            "k": k,
            "bucket_counts": bucket_counts,
            "success_count_histogram": dict(sorted(Counter(
                str(row["successes"]) for row in annotations
                if row["bucket"] != "collection_retry"
            ).items())),
            "bucket_family_counts": {
                bucket: family_counts(rows) for bucket, rows in pools.items()
            },
            "collection_retry_attempts": sum(
                int(row["infrastructure_error_attempts"]) for row in annotations
            ),
            "family_bucket_action_counts": {
                key: dict(sorted(values.items()))
                for key, values in sorted(action_summary.items())
            },
            "family_bucket_action_successes": {
                key: dict(sorted(values.items()))
                for key, values in sorted(action_success_summary.items())
            },
        },
        "train": {
            "unique_mixed_questions": len(mixed_uids),
            "rows": len(train),
            "unique_uids": len({str(row["uid"]) for row in train}),
            "families": family_counts(train),
            "steps_batch_8": len(train) // batch_size,
            "action_balancing": "off",
            "family_balancing": balancing,
        },
        "validation": {
            "rows": len(validation),
            "families": family_counts(validation),
            "train_uid_overlap": len(mixed_uids & validation_uids),
        },
        "paths": {key: str(value.resolve()) for key, value in paths.items()},
        "sha256": {
            key: sha256(value)
            for key, value in paths.items()
            if value.is_file()
        },
    }
    atomic_json(summary, output_dir / "summary.json")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare_parser = subparsers.add_parser("prepare")
    prepare_parser.add_argument("--source-manifest", type=Path, action="append", required=True)
    prepare_parser.add_argument("--question-stats", type=Path, required=True)
    prepare_parser.add_argument("--validation-questions", type=Path, required=True)
    prepare_parser.add_argument("--output-dir", type=Path, required=True)
    prepare_parser.add_argument("--candidate-limit", type=int, default=1200)
    prepare_parser.add_argument("--machines", type=int, default=2)
    prepare_parser.add_argument("--seed", type=int, default=42)
    prepare_parser.add_argument(
        "--policy-name", default="code_only_sft_checkpoint_212"
    )
    prepare_parser.add_argument(
        "--compact-router-state", action="store_true"
    )
    prepare_parser.add_argument("--checkpoint-adapter-sha256", default="")
    prepare_parser.add_argument("--checkpoint-config-sha256", default="")

    finalize_parser = subparsers.add_parser("finalize")
    finalize_parser.add_argument("--result", type=Path, action="append", required=True)
    finalize_parser.add_argument("--candidates", type=Path, required=True)
    finalize_parser.add_argument("--validation-questions", type=Path, required=True)
    finalize_parser.add_argument("--question-stats", type=Path, required=True)
    finalize_parser.add_argument("--output-dir", type=Path, required=True)
    finalize_parser.add_argument("--k", type=int, default=4)
    finalize_parser.add_argument("--batch-size", type=int, default=8)
    finalize_parser.add_argument("--max-train-rows", type=int, default=1200)
    finalize_parser.add_argument("--seed", type=int, default=42)
    finalize_parser.add_argument("--screen-summary", type=Path)
    args = parser.parse_args()

    if args.command == "prepare":
        summary = prepare(
            source_manifests=args.source_manifest,
            question_stats=args.question_stats,
            validation_questions=args.validation_questions,
            output_dir=args.output_dir,
            candidate_limit=args.candidate_limit,
            machines=args.machines,
            seed=args.seed,
            policy_name=args.policy_name,
            compact_router_state=args.compact_router_state,
            checkpoint_adapter_sha256=args.checkpoint_adapter_sha256,
            checkpoint_config_sha256=args.checkpoint_config_sha256,
        )
    else:
        summary = finalize(
            result_files=args.result,
            candidates_path=args.candidates,
            validation_path=args.validation_questions,
            question_stats=args.question_stats,
            output_dir=args.output_dir,
            k=args.k,
            batch_size=args.batch_size,
            max_train_rows=args.max_train_rows,
            seed=args.seed,
            screen_summary_path=args.screen_summary,
        )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
