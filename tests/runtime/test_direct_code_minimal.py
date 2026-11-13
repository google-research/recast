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

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest



import mem_router.policy.compact as framework


def test_code_only_prompt_has_no_compose_contract() -> None:
    assert "compose" not in framework.ROUTER_PROMPT.casefold()
    assert '"level": "code"' in framework.ROUTER_PROMPT
    assert "- lexical:" in framework.ROUTER_PROMPT
    assert "- semantic:" in framework.ROUTER_PROMPT
    assert "- relational:" in framework.ROUTER_PROMPT


def test_code_only_validator_rejects_compose_before_runtime() -> None:
    router = object.__new__(framework.AdaptiveContextRouter)
    with pytest.raises(ValueError, match="level must be code"):
        router._validate_router_action(
            {
                "action": "SYNTHESIZE",
                "level": "compose",
                "reason": "invalid for this ablation",
            }
        )


def _router_with_state() -> framework.AdaptiveContextRouter:
    router = object.__new__(framework.AdaptiveContextRouter)
    router.profile = {"available_primitives": ["lexical", "semantic", "relational"]}
    router.max_evidence_chars = 4000
    router.evidence = [
        {
            "origin": "semantic",
            "content": {"text": "first"},
            "source_record_ids": ["record-1"],
        },
        {
            "origin": "relational",
            "content": {"value": 42},
            "source_record_ids": ["record-2"],
        },
    ]
    router.feedback_history = [
        {
            "round": 0,
            "action": {"action": "CALL_FIXED", "tool": "semantic"},
            "result": {"status": "SUCCESS", "new_evidence_count": 1},
        },
        {
            "round": 1,
            "action": {"action": "CALL_FIXED", "tool": "relational"},
            "result": {"status": "SUCCESS", "new_evidence_count": 1},
        },
    ]
    return router


def test_compact_router_state_keeps_round_zero_full(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRAJECTORY_COMPACT_ROUTER_STATE", "1")
    value = json.loads(_router_with_state()._router_input("question", 0))
    assert value["task"] == "question"
    assert "metadata_profile" in value
    assert "accumulated_evidence" in value


def test_compact_router_state_emits_only_latest_delta(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRAJECTORY_COMPACT_ROUTER_STATE", "1")
    value = json.loads(_router_with_state()._router_input("question", 2))
    assert value["state_mode"] == "compact_delta"
    assert "task" not in value
    assert "metadata_profile" not in value
    assert value["new_evidence"] == [
        {
            "origin": "relational",
            "content": {"value": 42},
            "source_record_ids": ["record-2"],
        }
    ]
    assert value["retained_evidence_summary"] == {
        "count": 2,
        "source_record_ids": ["record-1", "record-2"],
    }
    assert value["latest_execution_feedback"][0]["round"] == 1


def test_compact_router_state_is_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TRAJECTORY_COMPACT_ROUTER_STATE", raising=False)
    value = json.loads(_router_with_state()._router_input("question", 2))
    assert value["task"] == "question"
    assert "accumulated_evidence" in value
