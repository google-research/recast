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

"""Grounded quality signals for selecting router trajectories."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from mem_router.evaluation.metrics import normalize, token_f1


def _result_contents(row: Mapping[str, Any]) -> Iterable[Mapping[str, Any]]:
    for trace_item in row.get("trace", []):
        if not isinstance(trace_item, Mapping):
            continue
        for wrapper in trace_item.get("results", []) or []:
            if not isinstance(wrapper, Mapping):
                continue
            content = wrapper.get("content", {})
            if isinstance(content, Mapping):
                yield content


def accepted_evidence_ids(row: Mapping[str, Any]) -> set[str]:
    """Return provenance IDs visible when the router accepted context."""
    trace = row.get("trace", [])
    if not isinstance(trace, list):
        return set()
    for trace_item in reversed(trace):
        if not isinstance(trace_item, Mapping):
            continue
        router_input = trace_item.get("router_input", {})
        if not isinstance(router_input, Mapping):
            continue
        evidence = router_input.get("accumulated_evidence")
        if not isinstance(evidence, list):
            continue
        result: set[str] = set()
        for item in evidence:
            if not isinstance(item, Mapping):
                continue
            source_ids = item.get("source_record_ids", [])
            if isinstance(source_ids, str):
                result.add(source_ids)
            elif isinstance(source_ids, list):
                result.update(str(value) for value in source_ids if value)
            content = item.get("content", {})
            if isinstance(content, Mapping) and content.get("record_id"):
                result.add(str(content["record_id"]))
        return result
    return set()


def score_trajectory(
    row: Mapping[str, Any],
    label: Mapping[str, Any],
    *,
    minimum_answer_f1: float = 0.5,
) -> dict[str, Any]:
    """Score one trajectory without exposing private labels to the router."""
    prediction = str(row.get("prediction", ""))
    gold = str(label.get("answer", row.get("golden_answer", "")))
    exact = normalize(prediction) == normalize(gold)
    answer_f1 = token_f1(prediction, gold)
    accepted_ids = accepted_evidence_ids(row)
    support_ids = {
        str(value)
        for value in label.get("supporting_record_ids", [])
        if value
    }
    support_hits = accepted_ids & support_ids
    support_recall = (
        len(support_hits) / len(support_ids) if support_ids else 0.0
    )

    trace = row.get("trace", [])
    trace = trace if isinstance(trace, list) else []
    empty_scope_calls = 0
    zero_yield_calls = 0
    for trace_item in trace:
        if not isinstance(trace_item, Mapping):
            continue
        action = trace_item.get("action", {})
        if not isinstance(action, Mapping):
            continue
        arguments = action.get("arguments", {})
        if (
            isinstance(arguments, Mapping)
            and arguments.get("scope_record_ids", object()) == []
        ):
            empty_scope_calls += 1
        if action.get("action") in {"CALL_PRIMITIVE", "SYNTHESIZE"}:
            contents = []
            for wrapper in trace_item.get("results", []) or []:
                if isinstance(wrapper, Mapping) and isinstance(
                    wrapper.get("content"), Mapping
                ):
                    contents.append(wrapper["content"])
            if contents and all(
                int(content.get("new_evidence_count", 0) or 0) == 0
                for content in contents
            ):
                zero_yield_calls += 1

    operation_failures = sum(
        str(content.get("status", "")).upper() == "FAILURE"
        for content in _result_contents(row)
    )
    last = trace[-1] if trace and isinstance(trace[-1], Mapping) else {}
    last_action = last.get("action", {})
    accepted_normally = (
        isinstance(last_action, Mapping)
        and last_action.get("action") == "ACCEPT_CONTEXT"
        and not bool(last.get("automatic_budget_termination"))
    )
    budget_termination = bool(last.get("automatic_budget_termination"))
    accepted_count = int(
        row.get("working_memory", {}).get("accepted_evidence_count", 0) or 0
    )
    if not accepted_count:
        accepted_count = len(accepted_ids)

    usage = row.get("usage", {})
    total_tokens = 0
    if isinstance(usage, Mapping):
        for role_usage in usage.values():
            if isinstance(role_usage, Mapping):
                total_tokens += int(role_usage.get("total_tokens", 0) or 0)

    support_complete = bool(support_ids) and support_recall == 1.0
    answer_acceptable = exact or answer_f1 >= minimum_answer_f1
    expert = bool(
        not row.get("error")
        and trace
        and accepted_normally
        and accepted_count > 0
        and support_complete
        and answer_acceptable
        and operation_failures == 0
        and empty_scope_calls == 0
    )
    return {
        "expert": expert,
        "answer_exact": exact,
        "answer_f1": round(answer_f1, 6),
        "answer_acceptable": answer_acceptable,
        "support_complete": support_complete,
        "support_recall": round(support_recall, 6),
        "supporting_record_ids": sorted(support_ids),
        "accepted_record_ids": sorted(accepted_ids),
        "accepted_evidence_count": accepted_count,
        "empty_scope_calls": empty_scope_calls,
        "zero_yield_calls": zero_yield_calls,
        "operation_failures": operation_failures,
        "budget_termination": budget_termination,
        "accepted_normally": accepted_normally,
        "router_turns": int(row.get("router_turns", len(trace)) or 0),
        "total_tokens": total_tokens,
    }


def selection_key(quality: Mapping[str, Any]) -> tuple[Any, ...]:
    """Sort better grounded trajectories before more expensive ones."""
    return (
        int(bool(quality.get("expert"))),
        int(bool(quality.get("answer_exact"))),
        float(quality.get("support_recall", 0.0)),
        float(quality.get("answer_f1", 0.0)),
        -int(quality.get("operation_failures", 0)),
        -int(quality.get("empty_scope_calls", 0)),
        -int(quality.get("zero_yield_calls", 0)),
        -int(bool(quality.get("budget_termination"))),
        -int(quality.get("router_turns", 0)),
        -int(quality.get("total_tokens", 0)),
    )
