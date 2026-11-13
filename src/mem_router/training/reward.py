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

"""Rule-based reward for one router-action GRPO rollout."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Mapping
from typing import Any


ACTION_CALL = "CALL_PRIMITIVE"
ACTION_SYNTHESIZE = "SYNTHESIZE"
ACTION_ACCEPT = "ACCEPT_CONTEXT"
ACTION_TYPES = {ACTION_CALL, ACTION_SYNTHESIZE, ACTION_ACCEPT}
PRIMITIVES = {"relational", "lexical", "semantic"}
SYNTHESIS_LEVELS = {"compose", "code"}


def tokens(value: Any) -> list[str]:
    return re.findall(r"[\w]+", str(value).casefold(), flags=re.UNICODE)


def token_f1(left: Any, right: Any) -> float:
    left_tokens, right_tokens = tokens(left), tokens(right)
    if not left_tokens or not right_tokens:
        return float(left_tokens == right_tokens)
    overlap = Counter(left_tokens) & Counter(right_tokens)
    shared = sum(overlap.values())
    if not shared:
        return 0.0
    precision = shared / len(left_tokens)
    recall = shared / len(right_tokens)
    return 2 * precision * recall / (precision + recall)


def extract_object(text: str) -> tuple[dict[str, Any] | None, bool]:
    value = str(text).strip()
    if len(value) > 65536:
        value = value[:65536]
    try:
        parsed = json.loads(value)
        return (dict(parsed), True) if isinstance(parsed, Mapping) else (None, False)
    except json.JSONDecodeError:
        pass

    fenced = re.fullmatch(r"\x60\x60\x60(?:json)?\s*(.*?)\s*\x60\x60\x60", value, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        try:
            parsed = json.loads(fenced.group(1))
            return (dict(parsed), False) if isinstance(parsed, Mapping) else (None, False)
        except json.JSONDecodeError:
            pass

    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", value):
        try:
            parsed, _ = decoder.raw_decode(value[match.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, Mapping):
            return dict(parsed), False
    return None, False


def nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def normalize_primitive_arguments(
    primitive: str, value: Any
) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("arguments must be an object")
    query = value.get("query")
    if not nonempty_string(query):
        raise ValueError("arguments.query must be a nonempty string")
    normalized: dict[str, Any] = {"query": str(query).strip()}
    if primitive != "relational":
        top_k = value.get("top_k")
        if isinstance(top_k, str) and top_k.strip().isdigit():
            top_k = int(top_k.strip())
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError(
                "lexical/semantic top_k must be a positive integer"
            )
        normalized["top_k"] = top_k
    scope = value.get("scope_record_ids")
    if scope:
        if not isinstance(scope, list) or not all(
            isinstance(item, str) and item for item in scope
        ):
            raise ValueError("scope_record_ids must be nonempty strings")
        normalized["scope_record_ids"] = list(dict.fromkeys(scope))
    return normalized


def normalize_compose_program(value: Any) -> dict[str, Any]:
    """Normalize the router-owned primitive DAG used by direct-compose."""
    if not isinstance(value, Mapping):
        raise ValueError("compose program must be an object")
    name = value.get("name")
    description = value.get("description")
    steps = value.get("steps")
    emit = value.get("emit")
    if not nonempty_string(name) or not nonempty_string(description):
        raise ValueError("compose program requires name and description")
    if not isinstance(steps, list) or not 1 <= len(steps) <= 6:
        raise ValueError("compose program requires one to six steps")

    available = {"source", "evidence"}
    completed: set[str] = set()
    normalized_steps = []
    for raw_step in steps:
        if not isinstance(raw_step, Mapping):
            raise ValueError("compose steps must be objects")
        step_id = str(raw_step.get("id", "")).strip()
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,39}", step_id):
            raise ValueError("compose step id is invalid")
        if step_id in available:
            raise ValueError("compose step id is duplicated")
        primitive = str(raw_step.get("primitive", "")).strip().lower()
        if primitive not in PRIMITIVES:
            raise ValueError("compose steps must call known primitives")

        raw_inputs = raw_step.get("inputs")
        if primitive == "relational" and raw_inputs is not None:
            if not (
                isinstance(raw_inputs, list)
                and raw_inputs
                and all(item in available for item in raw_inputs)
            ):
                raise ValueError("compose step references unavailable inputs")
            inputs = list(dict.fromkeys(str(item) for item in raw_inputs))
        else:
            input_name = raw_step.get("input", "source")
            if not isinstance(input_name, str) or input_name not in available:
                raise ValueError("compose step references unavailable input")
            inputs = [input_name]
        normalized_steps.append(
            {
                "id": step_id,
                "primitive": primitive,
                "inputs": inputs,
                "arguments": normalize_primitive_arguments(
                    primitive, raw_step.get("arguments")
                ),
            }
        )
        available.add(step_id)
        completed.add(step_id)

    if not (
        isinstance(emit, list)
        and emit
        and all(isinstance(item, str) and item in completed for item in emit)
    ):
        raise ValueError("emit must reference completed compose steps")
    return {
        "name": str(name).strip(),
        "description": str(description).strip(),
        "steps": normalized_steps,
        "emit": list(dict.fromkeys(emit)),
    }


def normalize_action(value: Mapping[str, Any]) -> dict[str, Any]:
    action = str(value.get("action", "")).strip().upper()
    if action not in ACTION_TYPES:
        raise ValueError(f"unsupported action {action!r}")
    if not nonempty_string(value.get("reason")):
        raise ValueError("reason must be a nonempty string")
    normalized: dict[str, Any] = {
        "action": action,
        "reason": str(value["reason"]).strip(),
    }
    if action == ACTION_ACCEPT:
        return normalized

    if action == ACTION_SYNTHESIZE:
        level = str(value.get("level", "")).strip().lower()
        if level not in SYNTHESIS_LEVELS:
            raise ValueError("level must be compose or code")
        if level == "compose" and value.get("program") is not None:
            if not nonempty_string(value.get("evidence_goal")):
                raise ValueError("evidence_goal must be a nonempty string")
            normalized.update(
                level=level,
                evidence_goal=str(value["evidence_goal"]).strip(),
                program=normalize_compose_program(value.get("program")),
            )
            return normalized
        if not nonempty_string(value.get("evidence_goal")):
            raise ValueError("evidence_goal must be a nonempty string")
        if not nonempty_string(value.get("required_output")):
            raise ValueError("required_output must be a nonempty string")
        normalized.update(
            level=level,
            evidence_goal=str(value["evidence_goal"]).strip(),
            required_output=str(value["required_output"]).strip(),
        )
        return normalized

    if not nonempty_string(value.get("evidence_goal")):
        raise ValueError("evidence_goal must be a nonempty string")
    normalized["evidence_goal"] = str(value["evidence_goal"]).strip()
    primitive = str(value.get("primitive", "")).strip().lower()
    if primitive not in PRIMITIVES:
        raise ValueError(f"unsupported primitive {primitive!r}")
    normalized.update(
        primitive=primitive,
        arguments=normalize_primitive_arguments(
            primitive, value.get("arguments")
        ),
    )
    return normalized


def mapping_similarity(left: Any, right: Any) -> float:
    if left == right:
        return 1.0
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        keys = set(left) | set(right)
        if not keys:
            return 1.0
        return sum(mapping_similarity(left.get(key), right.get(key)) for key in keys) / len(keys)
    if isinstance(left, list) and isinstance(right, list):
        return float(left == right)
    if isinstance(left, str) or isinstance(right, str):
        return token_f1(left, right)
    return float(left == right)


def text_alignment(candidate: Mapping[str, Any], target: Mapping[str, Any]) -> float:
    fields = ["reason"]
    action = target.get("action")
    if action in {ACTION_CALL, ACTION_SYNTHESIZE}:
        fields.append("evidence_goal")
    if action == ACTION_SYNTHESIZE:
        if "program" in target:
            fields = ["reason", "evidence_goal"]
        else:
            fields.append("required_output")
    return sum(token_f1(candidate.get(field, ""), target.get(field, "")) for field in fields) / len(fields)


def score_action(solution_str: str, ground_truth: str) -> dict[str, float]:
    candidate_raw, strict_json = extract_object(solution_str)
    try:
        target_raw = json.loads(ground_truth)
        if not isinstance(target_raw, Mapping):
            raise ValueError("ground truth is not an object")
        target = normalize_action(target_raw)
    except (json.JSONDecodeError, ValueError) as exc:
        raise RuntimeError(f"Invalid router reward ground truth: {exc}") from exc

    if candidate_raw is None:
        return {
            "score": 0.0,
            "json_valid": 0.0,
            "strict_json": 0.0,
            "schema_valid": 0.0,
            "action_match": 0.0,
            "core_match": 0.0,
            "text_alignment": 0.0,
            "exact_match": 0.0,
        }

    json_reward = 0.10 if strict_json else 0.04
    try:
        candidate = normalize_action(candidate_raw)
        schema_valid = 1.0
    except ValueError:
        return {
            "score": round(json_reward, 6),
            "json_valid": 1.0,
            "strict_json": float(strict_json),
            "schema_valid": 0.0,
            "action_match": 0.0,
            "core_match": 0.0,
            "text_alignment": 0.0,
            "exact_match": 0.0,
        }

    action_match = float(candidate["action"] == target["action"])
    core_match = 0.0
    if action_match:
        if target["action"] == ACTION_ACCEPT:
            core_match = 1.0
        elif target["action"] == ACTION_CALL:
            primitive = float(candidate.get("primitive") == target.get("primitive"))
            arguments = mapping_similarity(
                candidate.get("arguments", {}), target.get("arguments", {})
            )
            core_match = 0.4 * primitive + 0.6 * arguments
        else:
            level = float(candidate.get("level") == target.get("level"))
            if "program" in target:
                program = mapping_similarity(
                    candidate.get("program", {}), target.get("program", {})
                )
                core_match = 0.25 * level + 0.75 * program
            else:
                required = token_f1(
                    candidate.get("required_output", ""),
                    target.get("required_output", ""),
                )
                core_match = 0.4 * level + 0.6 * required

    alignment = text_alignment(candidate, target) if action_match else 0.0
    exact = float(candidate == target and strict_json)
    score = (
        json_reward
        + 0.15 * schema_valid
        + 0.25 * action_match
        + 0.25 * core_match
        + 0.10 * alignment
        + 0.15 * exact
    )
    return {
        "score": round(score, 6),
        "json_valid": 1.0,
        "strict_json": float(strict_json),
        "schema_valid": schema_valid,
        "action_match": action_match,
        "core_match": round(core_match, 6),
        "text_alignment": round(alignment, 6),
        "exact_match": exact,
    }


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict[str, Any] | None = None,
    **_: Any,
) -> dict[str, float]:
    if data_source != "mem_router/hotpotqa_router_action":
        raise ValueError(f"Unsupported data source: {data_source}")
    return score_action(solution_str, ground_truth)
