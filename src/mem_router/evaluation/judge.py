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

"""Gemini trajectory judges and role-level token accounting."""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Callable

from mem_router.evaluation.metrics import normalize, token_f1


DEFAULT_GEMINI_MODEL = "gemini-3.5-flash"
DEFAULT_GEMINI_BASE_URL = (
    "https://generativelanguage.googleapis.com/v1beta/openai/"
)

JUDGE_SYSTEM_PROMPT = """
You are a strict answer-correctness evaluator. Determine whether a candidate
answer correctly answers the question when compared with the reference answer.
Accept semantically equivalent aliases, harmless formatting differences, and
equivalent dates or numbers. Reject answers that contradict the reference,
identify the wrong entity, omit a required part, or add a material false claim.

Return exactly one JSON object and no surrounding prose:
{"correct": true, "reason": "brief explanation"}
""".strip()


EVIDENCE_AWARE_JUDGE_SYSTEM_PROMPT = """
You are a strict trajectory evaluator. Make two independent decisions:

1. `correct`: whether the candidate answer correctly answers the question when
   compared with the reference answer. Accept semantically equivalent aliases,
   harmless formatting differences, and equivalent dates or numbers. Reject a
   wrong entity, missing required part, contradiction, or material false claim.
2. `evidence_sufficient`: whether the retained evidence itself contains enough
   factual and numerical support to derive the reference answer without using
   unretrieved information. Judge the evidence independently of the candidate
   answer. The question and reference answer describe what must be supported;
   they are not evidence. Evidence may be sufficient even when the candidate is
   wrong, and insufficient even when a candidate guessed correctly.

Return exactly one JSON object and no surrounding prose:
{
  "correct": true,
  "evidence_sufficient": true,
  "correctness_reason": "brief explanation",
  "evidence_reason": "brief explanation"
}
""".strip()


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def add(self, value: Mapping[str, Any] | None) -> None:
        self.calls += 1
        if not isinstance(value, Mapping):
            return
        self.input_tokens += int(value.get("input_tokens", 0) or 0)
        self.output_tokens += int(value.get("output_tokens", 0) or 0)

    def as_dict(self) -> dict[str, int]:
        return {
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
        }


class SharedRequestRateLimiter:
    """Process-local limiter shared by compiler, executor, and judge calls."""

    def __init__(self, requests_per_second: float) -> None:
        self.interval = 1.0 / requests_per_second if requests_per_second > 0 else 0.0
        self.lock = threading.Lock()
        self.next_request = 0.0

    def acquire(self) -> None:
        if not self.interval:
            return
        with self.lock:
            now = time.monotonic()
            scheduled = max(now, self.next_request)
            self.next_request = scheduled + self.interval
        if scheduled > now:
            time.sleep(scheduled - now)

    def defer(self, seconds: float) -> None:
        """Pause all callers until a shared provider cooldown has elapsed."""
        delay = max(0.0, float(seconds))
        with self.lock:
            self.next_request = max(
                self.next_request,
                time.monotonic() + delay,
            )


class TrackedModel:
    """Track provider-reported tokens around an existing ChatModel client."""

    def __init__(
        self,
        client: Any,
        *,
        role: str,
        before_request: Callable[[], None] | None = None,
        forced_temperature: float | None = None,
    ) -> None:
        self.client = client
        self.role = role
        self.before_request = before_request
        self.forced_temperature = forced_temperature
        self.usage_totals = Usage()

    def complete(self, **kwargs: Any) -> str:
        if self.before_request is not None:
            self.before_request()
        if self.forced_temperature is not None:
            kwargs["temperature"] = self.forced_temperature
        result = self.client.complete(**kwargs)
        self.usage_totals.add(getattr(self.client, "last_usage", None))
        return result

    @property
    def last_usage(self) -> Mapping[str, Any] | None:
        return getattr(self.client, "last_usage", None)

    def usage(self) -> dict[str, int]:
        return self.usage_totals.as_dict()


def extract_json_object(text: str) -> dict[str, Any]:
    """Parse a strict object, then tolerate one fenced/embedded object."""
    value = str(text).strip()
    try:
        parsed = json.loads(value)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    fenced = re.fullmatch(
        r"```(?:json)?\s*(.*?)\s*```", value, flags=re.DOTALL | re.IGNORECASE
    )
    if fenced:
        try:
            parsed = json.loads(fenced.group(1))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", value):
        try:
            parsed, _ = decoder.raw_decode(value[match.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("response did not contain a JSON object")


def parse_judgment(text: str) -> tuple[bool, str]:
    value = extract_json_object(text)
    correct = value.get("correct")
    if not isinstance(correct, bool):
        raise ValueError("judge response must contain boolean correct")
    reason = str(value.get("reason", "")).strip()
    return correct, reason


def parse_evidence_aware_judgment(
    text: str,
) -> tuple[bool, bool, str, str]:
    value = extract_json_object(text)
    correct = value.get("correct")
    evidence_sufficient = value.get("evidence_sufficient")
    if not isinstance(correct, bool):
        raise ValueError("judge response must contain boolean correct")
    if not isinstance(evidence_sufficient, bool):
        raise ValueError(
            "judge response must contain boolean evidence_sufficient"
        )
    correctness_reason = str(value.get("correctness_reason", "")).strip()
    evidence_reason = str(value.get("evidence_reason", "")).strip()
    return correct, evidence_sufficient, correctness_reason, evidence_reason


def judge_answer(
    model: Any,
    *,
    question: str,
    reference_answer: str,
    candidate_answer: str,
    response_retries: int = 3,
    max_tokens: int = 256,
    max_retry_tokens: int = 2048,
) -> dict[str, Any]:
    prompt = json.dumps(
        {
            "question": question,
            "reference_answer": reference_answer,
            "candidate_answer": candidate_answer,
        },
        ensure_ascii=False,
        indent=2,
    )
    attempts = max(0, response_retries) + 1
    initial_max_tokens = max(1, max_tokens)
    retry_cap = max(initial_max_tokens, max_retry_tokens)
    last_error: Exception | None = None
    last_raw = ""
    attempt_max_tokens = initial_max_tokens
    for attempt in range(1, attempts + 1):
        attempt_max_tokens = min(
            retry_cap,
            initial_max_tokens * (2 ** (attempt - 1)),
        )
        try:
            last_raw = model.complete(
                system_prompt=JUDGE_SYSTEM_PROMPT,
                user_prompt=prompt,
                temperature=0.0,
                max_tokens=attempt_max_tokens,
            )
        except RuntimeError as exc:
            # Gemini can occasionally return a successful envelope without
            # message content. Retry that provider-format failure, while
            # surfacing exhausted transport/auth failures immediately.
            if not str(exc).startswith("Unexpected LLM response:"):
                raise
            last_error = exc
            last_raw = ""
            continue
        try:
            correct, reason = parse_judgment(last_raw)
        except ValueError as exc:
            last_error = exc
            continue
        return {
            "correct": correct,
            "reason": reason,
            "raw": last_raw,
            "exact_match": (
                normalize(candidate_answer) == normalize(reference_answer)
            ),
            "answer_f1": token_f1(candidate_answer, reference_answer),
            "response_attempts": attempt,
            "response_max_tokens": attempt_max_tokens,
        }

    preview = repr(last_raw[:500])
    raise ValueError(
        f"terminal judge returned invalid JSON after {attempts} attempts "
        f"(last max_tokens={attempt_max_tokens}): {last_error}; "
        f"last response={preview}"
    ) from last_error


def judge_answer_with_evidence(
    model: Any,
    *,
    question: str,
    reference_answer: str,
    candidate_answer: str,
    retained_evidence: Any,
    response_retries: int = 3,
    max_tokens: int = 384,
    max_retry_tokens: int = 2048,
) -> dict[str, Any]:
    """Judge final correctness and retained-evidence sufficiency together."""
    prompt = json.dumps(
        {
            "question": question,
            "reference_answer": reference_answer,
            "candidate_answer": candidate_answer,
            "retained_evidence": retained_evidence,
        },
        ensure_ascii=False,
        indent=2,
    )
    attempts = max(0, response_retries) + 1
    initial_max_tokens = max(1, max_tokens)
    retry_cap = max(initial_max_tokens, max_retry_tokens)
    last_error: Exception | None = None
    last_raw = ""
    attempt_max_tokens = initial_max_tokens
    for attempt in range(1, attempts + 1):
        attempt_max_tokens = min(
            retry_cap,
            initial_max_tokens * (2 ** (attempt - 1)),
        )
        try:
            last_raw = model.complete(
                system_prompt=EVIDENCE_AWARE_JUDGE_SYSTEM_PROMPT,
                user_prompt=prompt,
                temperature=0.0,
                max_tokens=attempt_max_tokens,
            )
        except RuntimeError as exc:
            if not str(exc).startswith("Unexpected LLM response:"):
                raise
            last_error = exc
            last_raw = ""
            continue
        try:
            (
                correct,
                evidence_sufficient,
                correctness_reason,
                evidence_reason,
            ) = parse_evidence_aware_judgment(last_raw)
        except ValueError as exc:
            last_error = exc
            continue
        return {
            "correct": correct,
            "evidence_sufficient": evidence_sufficient,
            "reason": correctness_reason,
            "correctness_reason": correctness_reason,
            "evidence_reason": evidence_reason,
            "raw": last_raw,
            "exact_match": (
                normalize(candidate_answer) == normalize(reference_answer)
            ),
            "answer_f1": token_f1(candidate_answer, reference_answer),
            "response_attempts": attempt,
            "response_max_tokens": attempt_max_tokens,
        }

    preview = repr(last_raw[:500])
    raise ValueError(
        f"evidence-aware judge returned invalid JSON after {attempts} attempts "
        f"(last max_tokens={attempt_max_tokens}): {last_error}; "
        f"last response={preview}"
    ) from last_error


def usage_metrics(role_usage: Mapping[str, Mapping[str, Any]]) -> dict[str, float]:
    """Flatten per-role usage and add external/all-role totals."""
    metrics: dict[str, float] = {}
    for role in ("router", "compiler", "executor", "judge"):
        usage = role_usage.get(role, {})
        for name in ("calls", "input_tokens", "output_tokens", "total_tokens"):
            metrics[f"{role}_{name}"] = float(usage.get(name, 0) or 0)

    for prefix, roles in (
        ("external", ("compiler", "executor", "judge")),
        ("all", ("router", "compiler", "executor", "judge")),
    ):
        metrics[f"{prefix}_calls"] = sum(metrics[f"{role}_calls"] for role in roles)
        metrics[f"{prefix}_input_tokens"] = sum(
            metrics[f"{role}_input_tokens"] for role in roles
        )
        metrics[f"{prefix}_output_tokens"] = sum(
            metrics[f"{role}_output_tokens"] for role in roles
        )
        metrics[f"{prefix}_total_tokens"] = sum(
            metrics[f"{role}_total_tokens"] for role in roles
        )
    return metrics
