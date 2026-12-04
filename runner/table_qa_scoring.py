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

"""Dependency-light answer comparison for HiTab and DataBench.

Official benchmark evaluators remain authoritative. These functions mirror
their denotation-oriented behavior closely enough for portable experiment
summaries and trajectory selection.
"""

from __future__ import annotations

import ast
import json
import math
import re
from collections.abc import Sequence
from datetime import date, datetime
from typing import Any


def _response_text(value: Any) -> str:
    text = str(value).strip()
    fenced = re.findall(r"```(?:json|python)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced[-1].strip()
    return re.sub(
        r"^\s*(?:answer|result)\s*:\s*",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()


def parse_value(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    text = _response_text(value)
    for parser in (json.loads, ast.literal_eval):
        try:
            return parser(text)
        except (SyntaxError, ValueError, json.JSONDecodeError):
            pass
    return text


def infer_databench_type(reference: Any) -> str:
    value = parse_value(reference)
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return (
            "list[number]"
            if all(isinstance(item, (int, float)) and not isinstance(item, bool)
                   for item in value)
            else "list[category]"
        )
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return "number"
    return "category"


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    cleaned = "".join(
        character
        for character in str(value)
        if character.isdigit() or character in {".", "-"}
    )
    try:
        return float(cleaned)
    except ValueError:
        return None


def _truncated_hundredths(value: Any) -> int | None:
    number = _number(value)
    return math.trunc(number * 100) if number is not None else None


def _date_value(value: Any) -> date | None:
    text = str(value).strip().replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(text).date()
    except ValueError:
        try:
            return date.fromisoformat(text)
        except ValueError:
            return None


def _list(value: Any) -> list[Any]:
    parsed = parse_value(value)
    if isinstance(parsed, Sequence) and not isinstance(parsed, (str, bytes)):
        return list(parsed)
    text = str(parsed).strip().strip("[]")
    if not text:
        return []
    return [item.strip().strip("'\"") for item in text.split(",")]


def databench_correct(
    prediction: Any,
    reference: Any,
    semantic: str = "",
) -> bool:
    """Match DataBench's type-aware, order-insensitive accuracy rules."""
    semantic = semantic.strip() or infer_databench_type(reference)
    predicted = parse_value(prediction)
    truth = parse_value(reference)
    if semantic == "boolean":
        true_values = {"true", "yes", "y"}
        false_values = {"false", "no", "n"}
        left = str(predicted).strip("[]'\" ").casefold()
        right = str(truth).strip("[]'\" ").casefold()
        return (
            left in true_values and right in true_values
        ) or (
            left in false_values and right in false_values
        )
    if semantic == "number":
        left = _truncated_hundredths(predicted)
        right = _truncated_hundredths(truth)
        return left is not None and left == right
    if semantic == "list[number]":
        left = [_truncated_hundredths(item) for item in _list(predicted)]
        right = [_truncated_hundredths(item) for item in _list(truth)]
        return (
            None not in left
            and None not in right
            and len(left) == len(right)
            and set(left) == set(right)
        )
    if semantic == "list[category]":
        left = [str(item).strip("[]'\" ") for item in _list(predicted)]
        right = [str(item).strip("[]'\" ") for item in _list(truth)]
        if len(left) != len(right):
            return False
        left_dates = [_date_value(item) for item in left]
        right_dates = [_date_value(item) for item in right]
        if all(value is not None for value in left_dates + right_dates):
            return set(left_dates) == set(right_dates)
        return set(left) == set(right)
    if semantic == "category":
        left = str(predicted).strip("[]'\" ")
        right = str(truth).strip("[]'\" ")
        if left == right:
            return True
        left_date, right_date = _date_value(left), _date_value(right)
        return (
            left_date is not None
            and right_date is not None
            and left_date == right_date
        )
    return False


def _hitab_item_equal(left: Any, right: Any) -> bool:
    numeric_pattern = r"\s*[-+]?\d[\d,]*(?:\.\d+)?\s*%?\s*"
    def normalized_number(value: Any) -> float | None:
        text = str(value).strip()
        if not re.fullmatch(numeric_pattern, text):
            return None
        number = _number(value)
        if number is not None and text.endswith("%"):
            number /= 100.0
        return number

    left_number = normalized_number(left)
    right_number = normalized_number(right)
    if left_number is not None and right_number is not None:
        return math.isclose(
            left_number, right_number, rel_tol=1e-5, abs_tol=1e-6
        )
    normalize = lambda value: " ".join(str(value).casefold().split())
    return normalize(left) == normalize(right)


def hitab_correct(prediction: Any, reference: Any) -> bool:
    """Compare HiTab answer denotations as unordered scalar lists."""
    predicted = _list(prediction)
    truth = _list(reference)
    if len(predicted) != len(truth):
        return False
    unmatched = list(truth)
    for item in predicted:
        match = next(
            (
                index
                for index, candidate in enumerate(unmatched)
                if _hitab_item_equal(item, candidate)
            ),
            None,
        )
        if match is None:
            return False
        unmatched.pop(match)
    return not unmatched


def table_qa_correct(
    *,
    benchmark: str,
    prediction: Any,
    reference: Any,
    question_type: str = "",
) -> bool | None:
    key = re.sub(r"[^a-z0-9]+", "", str(benchmark).casefold())
    if key == "hitab":
        return hitab_correct(prediction, reference)
    if key == "databench":
        return databench_correct(prediction, reference, question_type)
    return None
