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

"""Build a clean, soft-family-balanced SFT pilot from neutral-direct data."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from mem_router.evaluation.benchmarks import native_outcome, structural_quality
from mem_router.data.llamafactory import convert_trajectory, export_dataset
from mem_router.data.io import atomic_json, atomic_jsonl


FAMILIES = (
    "crag",
    "databench",
    "finqa",
    "hitab",
    "hotpotqa",
    "lamp",
    "multihiertt",
)
ABSTENTION = re.compile(
    r"\b(?:unavailable|i don['’]?t know|i do not know|unknown|"
    r"cannot determine|insufficient information|not enough information|"
    r"not (?:available|provided|contain(?:ed)?))\b",
    flags=re.IGNORECASE,
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def family_of(row: Mapping[str, Any]) -> str:
    benchmark = str(row.get("benchmark", "")).casefold()
    return "lamp" if benchmark.startswith("lamp") else benchmark


def stable(seed: int, salt: str, value: str) -> int:
    digest = hashlib.sha256(f"{seed}:{salt}:{value}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def action_type(row: Mapping[str, Any]) -> str:
    levels = synthesis_levels(row)
    if "code" in levels:
        return "code"
    if "compose" in levels:
        return "compose"
    return "primitive"


def synthesis_levels(row: Mapping[str, Any]) -> list[str]:
    return [
        str(action.get("level", ""))
        for turn in row.get("trace", []) or []
        if isinstance(turn, Mapping)
        and isinstance((action := turn.get("action")), Mapping)
        and action.get("action") == "SYNTHESIZE"
    ]


def is_crag_abstention_conflict(
    row: Mapping[str, Any], reference: str
) -> bool:
    """Reject generic CRAG abstentions that conflict with a concrete gold."""
    if str(row.get("benchmark", "")).casefold() != "crag":
        return False
    if str(reference).strip().casefold() == "invalid question":
        return False
    prediction = str(row.get("prediction", ""))
    return bool(
        ABSTENTION.search(prediction)
        and float(row.get("answer_f1", 0.0) or 0.0) == 0.0
    )


def router_repairs(row: Mapping[str, Any]) -> int:
    return sum(
        int((event or {}).get("repair_count", 0) or 0)
        for event in row.get("router_validation_events", []) or []
        if isinstance(event, Mapping)
    )


def total_tokens(row: Mapping[str, Any]) -> int:
    usage = row.get("usage", {})
    if not isinstance(usage, Mapping):
        return 0
    aggregate = usage.get("all", {})
    if isinstance(aggregate, Mapping) and aggregate.get("total_tokens"):
        return int(aggregate["total_tokens"])
    return sum(
        int(value.get("total_tokens", 0) or 0)
        for role, value in usage.items()
        if role in {"router", "compiler", "executor", "judge"}
        and isinstance(value, Mapping)
    )


def assess(
    row: Mapping[str, Any], source: Mapping[str, Any]
) -> dict[str, Any]:
    reference = str(source.get("golden_answer", ""))
    judge = row.get("judge", {})
    judge_correct = bool(judge.get("correct")) if isinstance(judge, Mapping) else False
    abstention_conflict = is_crag_abstention_conflict(row, reference)
    structural = structural_quality(row)
    native = native_outcome(
        benchmark=str(row.get("benchmark", "")),
        prediction=str(row.get("prediction", "")),
        reference=reference,
        question_type=str(row.get("question_type", "")),
    )
    task_success = bool(
        judge_correct
        and not abstention_conflict
        and not row.get("error")
        and not row.get("judge_error")
    )
    expert = bool(
        task_success
        and str(row.get("framework", "")) == "direct-compose-minimal"
        and structural["hard_valid"]
    )
    return {
        "expert": expert,
        "task_success": task_success,
        "judge_correct": judge_correct,
        "crag_abstention_conflict": abstention_conflict,
        "native_pass": bool(native.get("native_pass")),
        "native_score": float(native.get("native_score", 0.0) or 0.0),
        "answer_exact": bool(row.get("answer_exact")),
        "answer_f1": float(row.get("answer_f1", 0.0) or 0.0),
        "support_recall": float(structural.get("support_recall") or 0.0),
        "operation_failures": int(structural["operation_failures"]),
        "zero_yield_calls": int(structural["zero_yield_calls"]),
        "accepted_evidence_count": int(structural["accepted_evidence_count"]),
        "accepted_normally": bool(structural["normal_accept"]),
        "router_turns": int(structural["router_turns"]),
        "router_repairs": router_repairs(row),
        "total_tokens": total_tokens(row),
        "quality_source": "gemini_correct_gold_abstention_and_runtime_gated_v1",
    }


def classify(
    candidates: Mapping[int, Mapping[str, Any]], field: str
) -> tuple[str, list[int]]:
    successes = sorted(
        index
        for index, row in candidates.items()
        if bool(row["selection_quality"].get(field))
    )
    initial = [index for index in successes if index < 2]
    if len(initial) == 2:
        return "sft_easy", successes
    if len(initial) == 1:
        return "stage_a", successes
    if any(index >= 2 for index in successes):
        return "stage_b", successes
    return "hard_reserve", successes


def classify_indices(successes: list[int]) -> tuple[str, list[int]]:
    ordered = sorted(successes)
    initial = [index for index in ordered if index < 2]
    if len(initial) == 2:
        return "sft_easy", ordered
    if len(initial) == 1:
        return "stage_a", ordered
    if any(index >= 2 for index in ordered):
        return "stage_b", ordered
    return "hard_reserve", ordered


def serialized_tokens(row: Mapping[str, Any], tokenizer: Any) -> int:
    converted = convert_trajectory(row)
    messages = [{"role": "system", "content": converted["system"]}]
    role_map = {"human": "user", "gpt": "assistant"}
    messages.extend(
        {"role": role_map[item["from"]], "content": item["value"]}
        for item in converted["conversations"]
    )
    values = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=False
    )
    if isinstance(values, Mapping):
        values = values["input_ids"]
    return len(values)


def candidate_rank(
    row: Mapping[str, Any],
    seed: int,
    *,
    use_family_action_reliability: bool = False,
) -> tuple[Any, ...]:
    """Rank valid experts without imposing an action quota.

    The v2 selector uses empirical family/action reliability only after
    native/exact correctness. It therefore makes successful targets more
    consistent when several actions solve the same question, while never
    replacing a successful candidate with an unsuccessful one.
    """
    quality = row["selection"]["quality"]
    action_reliability = (
        float(row["selection"].get("family_action_reliability", 0.0))
        if use_family_action_reliability
        else 0.0
    )
    return (
        int(bool(quality["native_pass"])),
        int(bool(quality["answer_exact"])),
        action_reliability,
        float(quality["answer_f1"]),
        -int(quality["zero_yield_calls"]),
        -int(quality["router_repairs"]),
        -int(quality["router_turns"]),
        -int(row["selection"]["serialized_tokens"]),
        -int(quality["total_tokens"]),
        -stable(
            seed,
            "candidate_tie",
            f"{row['uid']}:{row.get('sample_index', 0)}",
        ),
    )


def family_action_attempt_statistics(
    attempts: Mapping[str, Mapping[int, Mapping[str, Any]]],
    source: Mapping[str, Mapping[str, Any]],
    prior_strength: float,
) -> tuple[dict[str, dict[str, dict[str, Any]]], dict[tuple[str, str], float]]:
    """Summarize collected outcomes and estimate smoothed action reliability."""
    if prior_strength < 0:
        raise ValueError("family/action prior strength must be non-negative")
    counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    family_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for uid, values in attempts.items():
        family = family_of(source[uid])
        for row in values.values():
            action = action_type(row)
            quality = row["selection_quality"]
            counts[(family, action)]["attempts"] += 1
            family_counts[family]["attempts"] += 1
            for field in (
                "task_success",
                "expert",
                "judge_correct",
                "native_pass",
            ):
                if bool(quality[field]):
                    counts[(family, action)][field] += 1
                    family_counts[family][field] += 1
            if int(quality["operation_failures"]) > 0:
                counts[(family, action)]["operation_failure_attempts"] += 1
                family_counts[family]["operation_failure_attempts"] += 1
            if int(quality["zero_yield_calls"]) > 0:
                counts[(family, action)]["zero_yield_attempts"] += 1
                family_counts[family]["zero_yield_attempts"] += 1

    reliability: dict[tuple[str, str], float] = {}
    result: dict[str, dict[str, dict[str, Any]]] = {}
    for family in FAMILIES:
        family_total = int(family_counts[family]["attempts"])
        family_expert = int(family_counts[family]["expert"])
        family_rate = family_expert / family_total if family_total else 0.0
        result[family] = {}
        for action in ("primitive", "compose", "code"):
            values = counts[(family, action)]
            total = int(values["attempts"])
            expert = int(values["expert"])
            denominator = total + prior_strength
            smoothed = (
                (expert + prior_strength * family_rate) / denominator
                if denominator
                else family_rate
            )
            reliability[(family, action)] = smoothed
            result[family][action] = {
                "attempts": total,
                "task_success": int(values["task_success"]),
                "expert": expert,
                "judge_correct": int(values["judge_correct"]),
                "native_pass": int(values["native_pass"]),
                "operation_failure_attempts": int(
                    values["operation_failure_attempts"]
                ),
                "zero_yield_attempts": int(values["zero_yield_attempts"]),
                "task_success_rate": (
                    round(int(values["task_success"]) / total, 6)
                    if total
                    else None
                ),
                "expert_rate": round(expert / total, 6) if total else None,
                "smoothed_expert_reliability": round(smoothed, 6),
            }
    return result, reliability


def internal_holdout(
    rows: list[dict[str, Any]], fraction: float, seed: int
) -> set[str]:
    if not 0.0 <= fraction < 1.0:
        raise ValueError("internal validation fraction must be in [0, 1)")
    target = round(len(rows) * fraction)
    strata: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        strata[(family_of(row), str(row["selection"]["difficulty"]))].append(row)
    ranked: list[tuple[float, int, str]] = []
    selected: set[str] = set()
    for key, values in sorted(strata.items()):
        ordered = sorted(
            values,
            key=lambda row: stable(seed, f"internal:{key}", str(row["uid"])),
        )
        quota = min(len(values) - 1, int(math.floor(len(values) * fraction)))
        quota = max(0, quota)
        selected.update(str(row["uid"]) for row in ordered[:quota])
        for index, row in enumerate(ordered[quota:], start=quota):
            ranked.append((index / len(values), stable(seed, "internal_fill", str(row["uid"])), str(row["uid"])))
    for _, _, uid in sorted(ranked):
        if len(selected) >= target:
            break
        selected.add(uid)
    return selected


def repeat_stage_b(
    rows: list[dict[str, Any]], seed: int, total_repeats: int
) -> list[dict[str, Any]]:
    """Mildly emphasize Stage B without changing action proportions by fiat."""
    if total_repeats < 1:
        raise ValueError("stage B total repeats must be at least 1")
    repeated: list[dict[str, Any]] = []
    for row in rows:
        repeated.append(copy.deepcopy(row))
        if str(row.get("selection", {}).get("difficulty", "")) == "stage_b":
            repeated.extend(
                copy.deepcopy(row) for _ in range(total_repeats - 1)
            )
    random.Random(stable(seed, "stage-b-repeat", str(len(rows)))).shuffle(
        repeated
    )
    return repeated


def soft_family_balance(
    rows: list[dict[str, Any]], seed: int, max_repeat: int
) -> list[dict[str, Any]]:
    """Retain all examples and gently repeat smaller families, action-agnostically."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[family_of(row)].append(row)
    maximum = max(map(len, grouped.values()))
    balanced: list[dict[str, Any]] = []
    for family, values in sorted(grouped.items()):
        ordered = sorted(
            values, key=lambda row: stable(seed, f"family:{family}", str(row["uid"]))
        )
        target = min(
            math.ceil(math.sqrt(maximum * len(ordered))),
            len(ordered) * max_repeat,
        )
        balanced.extend(copy.deepcopy(row) for row in ordered)
        for index in range(target - len(ordered)):
            balanced.append(copy.deepcopy(ordered[index % len(ordered)]))
    random.Random(seed).shuffle(balanced)
    return balanced


def distribution(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    family_actions: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        family_actions[family_of(row)][action_type(row)] += 1
    return {
        "rows": len(rows),
        "unique_uids": len({str(row["uid"]) for row in rows}),
        "families": dict(sorted(Counter(family_of(row) for row in rows).items())),
        "benchmarks": dict(sorted(Counter(str(row["benchmark"]) for row in rows).items())),
        "difficulty": dict(sorted(Counter(str(row.get("selection", {}).get("difficulty", "")) for row in rows).items())),
        "actions": dict(sorted(Counter(action_type(row) for row in rows).items())),
        "family_actions": {
            family: dict(sorted(values.items()))
            for family, values in sorted(family_actions.items())
        },
    }


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    all_source_rows = [
        row
        for path in args.source_manifest
        for row in load_jsonl(path)
    ]
    excluded_families = {
        str(value).casefold() for value in args.exclude_family
    }
    unknown_exclusions = excluded_families - set(FAMILIES)
    if unknown_exclusions:
        raise ValueError(
            f"unknown excluded families: {sorted(unknown_exclusions)}"
        )
    source_rows = [
        row
        for row in all_source_rows
        if family_of(row) not in excluded_families
    ]
    all_source_uids = {str(row["uid"]) for row in all_source_rows}
    source = {str(row["uid"]): row for row in source_rows}
    if len(source) != len(source_rows):
        raise ValueError("source manifest contains duplicate UIDs")
    expected_families = set(FAMILIES) - excluded_families
    if {family_of(row) for row in source_rows} != expected_families:
        raise ValueError(
            "source manifest does not contain the expected families: "
            f"{sorted(expected_families)}"
        )

    attempts: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    rejected = Counter()
    raw_trajectories = [
        row
        for path in args.trajectories
        for row in load_jsonl(path)
    ]
    for raw in raw_trajectories:
        uid = str(raw.get("uid", ""))
        if uid not in source:
            if uid in all_source_uids:
                continue
            raise ValueError(f"unknown trajectory UID: {uid}")
        index = int(raw.get("sample_index", 0) or 0)
        if index in attempts[uid]:
            raise ValueError(f"duplicate trajectory: ({uid}, {index})")
        row = copy.deepcopy(raw)
        row["selection_quality"] = assess(row, source[uid])
        attempts[uid][index] = row
    missing = set(source) - set(attempts)
    if missing:
        raise ValueError(f"{len(missing)} source questions have no trajectories")

    attempt_action_outcomes, action_reliability = (
        family_action_attempt_statistics(
            attempts,
            source,
            args.family_action_prior_strength,
        )
    )

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer,
        trust_remote_code=True,
        local_files_only=args.local_files_only,
    )
    selected: list[dict[str, Any]] = []
    question_stats: list[dict[str, Any]] = []
    for source_row in source_rows:
        uid = str(source_row["uid"])
        excluded_levels = set(args.exclude_synthesis_level)
        eligible_indices = [
            index
            for index, row in attempts[uid].items()
            if not (set(synthesis_levels(row)) & excluded_levels)
        ]
        reward_stage, task_indices = classify_indices([
            index
            for index in eligible_indices
            if attempts[uid][index]["selection_quality"]["task_success"]
        ])
        expert_stage, expert_indices = classify_indices([
            index
            for index in eligible_indices
            if attempts[uid][index]["selection_quality"]["expert"]
        ])
        question_stats.append(
            {
                "uid": uid,
                "benchmark": source_row["benchmark"],
                "family": family_of(source_row),
                "reward_stage": reward_stage,
                "expert_stage": expert_stage,
                "task_success_indices": task_indices,
                "expert_indices": expert_indices,
                "attempt_count": len(attempts[uid]),
            }
        )
        candidates: list[dict[str, Any]] = []
        for index in expert_indices:
            row = copy.deepcopy(attempts[uid][index])
            quality = row.pop("selection_quality")
            row["source_framework"] = str(row.get("framework", ""))
            row["framework"] = args.output_framework
            collection = row.get("collection", {})
            collection = dict(collection) if isinstance(collection, Mapping) else {}
            collection["candidate_index"] = index
            row["collection"] = collection
            row["selection"] = {
                "selector": (
                    "neutral_direct_family_action_reliability_v2"
                    if args.candidate_selection == "family_action_reliability"
                    else "neutral_direct_quality_only_soft_family_v1"
                ),
                "candidate_index": index,
                "difficulty": expert_stage,
                "reward_difficulty": reward_stage,
                "quality": quality,
            }
            if args.candidate_selection == "family_action_reliability":
                row["selection"]["family_action_reliability"] = round(
                    action_reliability[(family_of(source_row), action_type(row))],
                    8,
                )
            try:
                count = serialized_tokens(row, tokenizer)
            except Exception:
                rejected["conversion_or_tokenization"] += 1
                continue
            if count > args.max_serialized_tokens:
                rejected["serialized_too_long"] += 1
                continue
            row["selection"]["serialized_tokens"] = count
            candidates.append(row)
        if candidates:
            selected.append(
                max(
                    candidates,
                    key=lambda row: candidate_rank(
                        row,
                        args.seed,
                        use_family_action_reliability=(
                            args.candidate_selection
                            == "family_action_reliability"
                        ),
                    ),
                )
            )
        elif expert_indices:
            rejected["uid_without_length_safe_expert"] += 1

    validation_uids = internal_holdout(
        selected, args.sft_validation_fraction, args.seed
    )
    validation = [row for row in selected if str(row["uid"]) in validation_uids]
    natural_train = [row for row in selected if str(row["uid"]) not in validation_uids]
    stage_b_train = repeat_stage_b(
        natural_train, args.seed, args.stage_b_total_repeats
    )
    balanced_train = soft_family_balance(
        stage_b_train, args.seed, args.max_family_repeat
    )
    if {str(row["uid"]) for row in validation} & {
        str(row["uid"]) for row in balanced_train
    }:
        raise AssertionError("internal SFT validation leaked into training")

    output = args.output_dir
    sft_dir = output / "sft"
    llama_dir = output / "llamafactory"
    output.mkdir(parents=True, exist_ok=True)
    atomic_jsonl(question_stats, output / "question_stats.jsonl")
    atomic_jsonl(selected, sft_dir / "all.selected.jsonl")
    atomic_jsonl(natural_train, sft_dir / "train.natural.selected.jsonl")
    atomic_jsonl(
        balanced_train, sft_dir / "train.soft_family_balanced.selected.jsonl"
    )
    atomic_jsonl(validation, sft_dir / "validation.selected.jsonl")

    train_conversion = export_dataset(
        input_path=sft_dir / "train.soft_family_balanced.selected.jsonl",
        output_dir=llama_dir,
        dataset_name=args.train_dataset_name,
        file_name=f"{args.train_dataset_name}.jsonl",
        summary_name="train_conversion.json",
        allow_duplicate_uids=True,
    )
    eval_conversion = export_dataset(
        input_path=sft_dir / "validation.selected.jsonl",
        output_dir=llama_dir,
        dataset_name=args.eval_dataset_name,
        file_name=f"{args.eval_dataset_name}.jsonl",
        summary_name="eval_conversion.json",
    )

    external = [
        row
        for row in load_jsonl(args.external_validation)
        if family_of(row) not in excluded_families
    ]
    external_uids = {str(row["uid"]) for row in external}
    source_uids = set(source)
    if source_uids & external_uids:
        raise ValueError("external validation overlaps collection source")
    atomic_jsonl(external, output / "external_validation.questions.jsonl")
    atomic_jsonl(
        external,
        output / f"external_validation_{len(external)}.questions.jsonl",
    )

    summary = {
        "schema_version": 1,
        "method": args.method_name,
        "framework": args.output_framework,
        "source_framework": "direct-compose-minimal",
        "excluded_families": sorted(excluded_families),
        "excluded_synthesis_levels": sorted(
            set(args.exclude_synthesis_level)
        ),
        "action_balancing": False,
        "candidate_selection": {
            "method": args.candidate_selection,
            "family_action_prior_strength": args.family_action_prior_strength,
            "action_quota": False,
        },
        "attempt_action_outcomes": attempt_action_outcomes,
        "family_balancing": {
            "method": "geometric_mean_upsampling",
            "max_repeat": args.max_family_repeat,
        },
        "difficulty_balancing": {
            "method": "repeat_stage_b_before_soft_family_balance",
            "stage_b_total_repeats": args.stage_b_total_repeats,
        },
        "source_questions": len(source),
        "source_trajectories": sum(len(values) for values in attempts.values()),
        "source_manifests": [
            str(path.resolve()) for path in args.source_manifest
        ],
        "trajectory_files": [
            str(path.resolve()) for path in args.trajectories
        ],
        "crag_abstention_predictions": sum(
            row["selection_quality"]["crag_abstention_conflict"]
            for values in attempts.values()
            for row in values.values()
        ),
        "judge_accepted_crag_abstention_conflicts": sum(
            row["selection_quality"]["crag_abstention_conflict"]
            and row["selection_quality"]["judge_correct"]
            for values in attempts.values()
            for row in values.values()
        ),
        "reward_classification": dict(
            sorted(Counter(row["reward_stage"] for row in question_stats).items())
        ),
        "expert_classification": dict(
            sorted(Counter(row["expert_stage"] for row in question_stats).items())
        ),
        "sft": {
            "selected_before_holdout": distribution(selected),
            "natural_train": distribution(natural_train),
            "stage_b_upsampled_train": distribution(stage_b_train),
            "soft_family_train": distribution(balanced_train),
            "internal_validation": distribution(validation),
            "validation_fraction": args.sft_validation_fraction,
            "max_serialized_tokens": args.max_serialized_tokens,
            "serialized_token_min": min(
                int(row["selection"]["serialized_tokens"]) for row in selected
            ),
            "serialized_token_max": max(
                int(row["selection"]["serialized_tokens"]) for row in selected
            ),
            "serialized_token_mean": round(
                sum(int(row["selection"]["serialized_tokens"]) for row in selected)
                / len(selected),
                2,
            ),
            "steps_per_epoch_global_batch_16": math.ceil(len(balanced_train) / 16),
            "rejected": dict(sorted(rejected.items())),
            "train_conversion": train_conversion,
            "eval_conversion": eval_conversion,
        },
        "external_validation": {
            "questions": len(external),
            "families": dict(sorted(Counter(family_of(row) for row in external).items())),
            "uid_overlap": len(source_uids & external_uids),
        },
    }
    atomic_json(summary, output / "summary.json")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-manifest", type=Path, action="append", required=True
    )
    parser.add_argument(
        "--trajectories", type=Path, action="append", required=True
    )
    parser.add_argument("--external-validation", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--sft-validation-fraction", type=float, default=0.10)
    parser.add_argument("--max-serialized-tokens", type=int, default=15500)
    parser.add_argument("--max-family-repeat", type=int, default=2)
    parser.add_argument("--stage-b-total-repeats", type=int, default=1)
    parser.add_argument(
        "--exclude-family",
        action="append",
        default=[],
        help="Exclude one benchmark family from source and external validation.",
    )
    parser.add_argument(
        "--exclude-synthesis-level",
        action="append",
        choices=("compose", "code"),
        default=[],
        help="Exclude trajectories containing this synthesis level.",
    )
    parser.add_argument(
        "--output-framework",
        choices=("direct-compose-minimal", "direct-code-minimal"),
        default="direct-compose-minimal",
    )
    parser.add_argument(
        "--candidate-selection",
        choices=("quality_only", "family_action_reliability"),
        default="quality_only",
    )
    parser.add_argument(
        "--family-action-prior-strength", type=float, default=20.0
    )
    parser.add_argument(
        "--method-name",
        default="neutral_direct_quality_only_soft_family_sft_v1",
    )
    parser.add_argument(
        "--train-dataset-name",
        default="neutral_direct_pilot_soft_family_train",
    )
    parser.add_argument(
        "--eval-dataset-name",
        default="neutral_direct_pilot_internal_eval",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    print(json.dumps(prepare(args), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
