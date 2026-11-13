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

"""Benchmark-native outcome proxies and structural trajectory validation.

The official benchmark evaluators remain authoritative for reported results.
These dependency-light scorers are deterministic selection and RL signals that
can run inside collection workers without importing benchmark repositories.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from mem_router.evaluation.metrics import normalize, token_f1
from mem_router.evaluation.tables import table_qa_correct
from mem_router.evaluation.trajectory import accepted_evidence_ids


LAMP_CLASSIFICATION = {"lamp1", "lamp2"}
LAMP_RATING = {"lamp3"}
LAMP_GENERATION = {"lamp4", "lamp5", "lamp6", "lamp7"}


def benchmark_key(value: str) -> str:
    """Normalize display variants such as LaMP-3 and LaMP_3 to lamp3."""
    return re.sub(r"[^a-z0-9]+", "", str(value).casefold())


def benchmark_family(value: str) -> str:
    key = benchmark_key(value)
    return "lamp" if key.startswith("lamp") else key


def _tokens(value: str) -> list[str]:
    return re.findall(r"\w+", str(value).casefold(), flags=re.UNICODE)


def rouge_1_f1(prediction: str, reference: str) -> float:
    predicted = Counter(_tokens(prediction))
    gold = Counter(_tokens(reference))
    if not predicted or not gold:
        return float(predicted == gold)
    overlap = sum((predicted & gold).values())
    precision = overlap / sum(predicted.values())
    recall = overlap / sum(gold.values())
    return 2 * precision * recall / (precision + recall) if overlap else 0.0


def rouge_l_f1(prediction: str, reference: str) -> float:
    predicted, gold = _tokens(prediction), _tokens(reference)
    if not predicted or not gold:
        return float(predicted == gold)
    previous = [0] * (len(gold) + 1)
    for token in predicted:
        current = [0]
        for index, gold_token in enumerate(gold, 1):
            current.append(
                previous[index - 1] + 1
                if token == gold_token
                else max(previous[index], current[-1])
            )
        previous = current
    lcs = previous[-1]
    precision, recall = lcs / len(predicted), lcs / len(gold)
    return 2 * precision * recall / (precision + recall) if lcs else 0.0


def _numeric_value(value: str) -> float | None:
    text = str(value).strip().replace(",", "")
    percent = "%" in text
    matches = re.findall(r"[-+]?\d+(?:\.\d+)?", text)
    if len(matches) != 1:
        return None
    try:
        number = float(matches[0])
    except ValueError:
        return None
    return number / 100.0 if percent else number


def _numeric_equivalent(prediction: str, reference: str) -> bool:
    left, right = _numeric_value(prediction), _numeric_value(reference)
    if left is None or right is None:
        return False
    candidates = (left, left * 100.0, left / 100.0)
    return any(
        math.isclose(value, right, rel_tol=1e-4, abs_tol=1e-6)
        for value in candidates
    )


def native_outcome(
    *,
    benchmark: str,
    prediction: str,
    reference: str,
    alternatives: Sequence[str] = (),
    question_type: str = "",
) -> dict[str, Any]:
    """Return normalized native metrics and a conservative pass decision."""
    key = benchmark_key(benchmark)
    references = [str(reference), *(str(value) for value in alternatives)]
    exact = max(
        normalize(prediction) == normalize(value) for value in references
    )
    f1 = max(token_f1(prediction, value) for value in references)
    result: dict[str, Any] = {
        "benchmark": key,
        "exact_match": bool(exact),
        "token_f1": round(float(f1), 6),
    }

    table_correct = table_qa_correct(
        benchmark=key,
        prediction=prediction,
        reference=reference,
        question_type=question_type,
    )
    if table_correct is not None:
        result.update(
            native_accuracy=float(table_correct),
            native_score=float(table_correct),
            native_pass=table_correct,
        )
    elif key in LAMP_CLASSIFICATION:
        result.update(native_score=float(exact), native_pass=bool(exact))
    elif key in LAMP_RATING:
        predicted, gold = _numeric_value(prediction), _numeric_value(reference)
        error = (
            abs(predicted - gold)
            if predicted is not None and gold is not None
            else math.inf
        )
        score = (
            max(0.0, 1.0 - error / 4.0) if math.isfinite(error) else 0.0
        )
        result.update(
            absolute_error=(
                round(error, 6) if math.isfinite(error) else None
            ),
            native_score=round(score, 6),
            native_pass=bool(error == 0),
        )
    elif key in LAMP_GENERATION:
        rouge1 = max(rouge_1_f1(prediction, value) for value in references)
        rouge_l = max(rouge_l_f1(prediction, value) for value in references)
        score = (rouge1 + rouge_l) / 2.0
        result.update(
            rouge_1=round(rouge1, 6),
            rouge_l=round(rouge_l, 6),
            native_score=round(score, 6),
            # This is only a proxy gate. Gemini may admit a semantically good
            # paraphrase that falls below it.
            native_pass=bool(rouge_l >= 0.15),
        )
    elif key == "finqa":
        equivalent = bool(
            exact or _numeric_equivalent(prediction, reference)
        )
        result.update(
            native_score=float(equivalent), native_pass=equivalent
        )
    elif key == "crag":
        passed = bool(exact or f1 >= 0.5)
        result.update(native_score=float(passed), native_pass=passed)
    else:
        passed = bool(exact or f1 >= 0.5)
        result.update(native_score=float(f1), native_pass=passed)
    return result


def _result_contents(row: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    result: list[Mapping[str, Any]] = []
    for item in row.get("trace", []) or []:
        if not isinstance(item, Mapping):
            continue
        for wrapper in item.get("results", []) or []:
            if (
                isinstance(wrapper, Mapping)
                and isinstance(wrapper.get("content"), Mapping)
            ):
                result.append(wrapper["content"])
    return result


def structural_quality(
    row: Mapping[str, Any],
    *,
    supporting_record_ids: Sequence[str] = (),
) -> dict[str, Any]:
    """Evaluate complete-route health without deciding answer correctness."""
    trace = row.get("trace", [])
    trace = trace if isinstance(trace, list) else []
    last = trace[-1] if trace and isinstance(trace[-1], Mapping) else {}
    last_action = last.get("action", {}) if isinstance(last, Mapping) else {}
    normal_accept = bool(
        isinstance(last_action, Mapping)
        and last_action.get("action") == "ACCEPT_CONTEXT"
        and not last.get("automatic_budget_termination")
    )
    accepted_ids = accepted_evidence_ids(row)
    support = {str(value) for value in supporting_record_ids if value}
    support_recall = (
        len(accepted_ids & support) / len(support) if support else None
    )
    contents = _result_contents(row)
    operation_failures = sum(
        str(content.get("status", "")).upper() == "FAILURE"
        for content in contents
    )
    zero_yield_calls = sum(
        str(content.get("status", "")).upper() in {"SUCCESS", "EMPTY"}
        and int(content.get("new_evidence_count", 0) or 0) == 0
        for content in contents
    )
    hard_valid = bool(
        not row.get("error")
        and trace
        and normal_accept
        and accepted_ids
        and operation_failures == 0
        and str(row.get("prediction", "")).strip()
    )
    return {
        "hard_valid": hard_valid,
        "normal_accept": normal_accept,
        "budget_termination": bool(
            last.get("automatic_budget_termination")
        ),
        "accepted_record_ids": sorted(accepted_ids),
        "accepted_evidence_count": len(accepted_ids),
        "support_recall": (
            round(support_recall, 6)
            if support_recall is not None
            else None
        ),
        "support_complete": bool(support and support_recall == 1.0),
        "operation_failures": operation_failures,
        "zero_yield_calls": zero_yield_calls,
        "router_turns": int(row.get("router_turns", len(trace)) or 0),
    }


def evidence_snapshot(
    row: Mapping[str, Any], *, max_chars: int = 12000
) -> list[dict[str, Any]]:
    """Extract a bounded final evidence view for the LLM quality judge."""
    trace = row.get("trace", [])
    if not isinstance(trace, list):
        return []
    evidence: Any = []
    for item in reversed(trace):
        if not isinstance(item, Mapping):
            continue
        router_input = item.get("router_input", {})
        if (
            isinstance(router_input, Mapping)
            and isinstance(router_input.get("accumulated_evidence"), list)
        ):
            evidence = router_input["accumulated_evidence"]
            break
    result: list[dict[str, Any]] = []
    remaining = max_chars
    for item in evidence:
        if not isinstance(item, Mapping) or remaining <= 0:
            continue
        content = str(item.get("content", ""))
        content = content[:remaining]
        remaining -= len(content)
        result.append(
            {
                "source_record_ids": item.get("source_record_ids", []),
                "origin": item.get("origin"),
                "content": content,
            }
        )
    return result
