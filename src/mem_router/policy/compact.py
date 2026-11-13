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

"""Minimal direct router whose synthesis action supports generated code only.

This is an action-space ablation of direct-compose-minimal. It reuses the
same primitive, generated-code, executor, and validation runtime, but removes
compose from both the router prompt and accepted action schema.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from typing import Any

import mem_router.policy.collection_teacher as minimal
from mem_router.policy.collection_teacher import (  # noqa: F401
    AgentOutput,
    ContextRecord,
    OpenAICompatibleChatModel,
    OpenAICompatibleEmbeddingModel,
    Retriever,
    compact_trace,
    parent,
)


_CODE_ONLY_SYNTHESIS_CONTRACT = """Request one-shot code compilation:
{
  "action": "SYNTHESIZE",
  "level": "code",
  "evidence_goal": "the exact deterministic evidence operation",
  "required_output": "computed or selected evidence with source IDs",
  "reason": "why a single primitive is insufficient"
}"""

_COMPOSE_GUIDANCE = """Use compose only when two or more primitive calls must be connected. Compose
contains primitive calls only; it does not write code or infer a missing
operation. State the full operation in evidence_goal.

Use code when the requested operation requires parsing or an algorithm that
cannot be naturally expressed by one relational query or primitive
composition, such as schema normalization, a sliding window, graph traversal,
regex validation, or processing an irregular raw file."""

_CODE_ONLY_GUIDANCE = """Use code when the requested operation requires parsing or an algorithm that
cannot be naturally expressed by one available primitive, such as schema
normalization, a sliding window, graph traversal, regex validation, or
processing an irregular raw file."""

if minimal.ROUTER_PROMPT.count(minimal._DIRECT_SYNTHESIS_CONTRACT) != 1:
    raise RuntimeError("Direct synthesis contract changed unexpectedly.")
if minimal.ROUTER_PROMPT.count(_COMPOSE_GUIDANCE) != 1:
    raise RuntimeError("Direct compose guidance changed unexpectedly.")

ROUTER_PROMPT = minimal.ROUTER_PROMPT.replace(
    minimal._DIRECT_SYNTHESIS_CONTRACT,
    _CODE_ONLY_SYNTHESIS_CONTRACT,
).replace(
    _COMPOSE_GUIDANCE,
    _CODE_ONLY_GUIDANCE,
)

if "compose" in ROUTER_PROMPT.casefold():
    raise RuntimeError("Code-only router prompt still mentions compose.")


def compact_router_state_payload(
    *,
    round_index: int,
    evidence: list[dict[str, Any]],
    feedback_history: list[dict[str, Any]],
) -> dict[str, Any]:
    """Return the deterministic later-round delta shared by SFT and GRPO."""
    latest_feedback = feedback_history[-1:] if feedback_history else []
    new_evidence_count = 0
    if latest_feedback:
        result = latest_feedback[0].get("result", {})
        if isinstance(result, Mapping):
            try:
                new_evidence_count = max(
                    0,
                    int(result.get("new_evidence_count", 0)),
                )
            except (TypeError, ValueError):
                new_evidence_count = 0
    new_evidence = evidence[-new_evidence_count:] if new_evidence_count else []
    source_record_ids = sorted(
        {
            str(record_id)
            for item in evidence
            if isinstance(item, Mapping)
            for record_id in item.get("source_record_ids", [])
        }
    )
    return {
        "round": round_index,
        "state_mode": "compact_delta",
        "instruction": (
            "Use the unchanged task and metadata_profile from round 0 "
            "together with the complete preceding conversation. This "
            "message contains only the latest state update."
        ),
        "new_evidence": new_evidence,
        "retained_evidence_summary": {
            "count": len(evidence),
            "source_record_ids": source_record_ids,
        },
        "latest_execution_feedback": latest_feedback,
    }


class AdaptiveContextRouter(minimal.AdaptiveContextRouter):
    """Direct router restricted to primitives, generated code, and accept."""

    router_prompt = ROUTER_PROMPT

    def _router_input(self, task: str, round_index: int) -> str:
        """Optionally send only newly produced state after the first round."""
        raw = super()._router_input(task, round_index)
        compact = os.getenv("TRAJECTORY_COMPACT_ROUTER_STATE", "0").strip()
        if compact != "1" or round_index <= 0:
            return raw

        value = compact_router_state_payload(
            round_index=round_index,
            evidence=self._bounded_evidence(),
            feedback_history=self.feedback_history,
        )
        return json.dumps(value, ensure_ascii=False, indent=2)

    def _validate_router_action(self, value: Any) -> dict[str, Any]:
        if (
            isinstance(value, Mapping)
            and str(value.get("action", "")).strip().upper()
            == parent.base.ACTION_SYNTHESIZE
            and str(value.get("level", "")).strip().lower()
            != parent.SYNTHESIS_CODE
        ):
            raise ValueError("SYNTHESIZE level must be code.")
        action = super()._validate_router_action(value)
        if (
            action["action"] == parent.base.ACTION_SYNTHESIZE
            and action.get("level") != parent.SYNTHESIS_CODE
        ):
            raise ValueError("SYNTHESIZE level must be code.")
        return action
