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

import sys
from pathlib import Path



from mem_router.data.sft_dataset import (
    candidate_rank,
    family_action_attempt_statistics,
    is_crag_abstention_conflict,
    soft_family_balance,
)


def row(uid: str, benchmark: str) -> dict:
    return {
        "uid": uid,
        "benchmark": benchmark,
        "trace": [],
        "selection": {"difficulty": "stage_a"},
    }


def test_crag_abstention_conflict_is_gold_aware() -> None:
    value = {
        "benchmark": "crag",
        "prediction": "The answer is unavailable.",
        "answer_f1": 0.0,
    }
    assert is_crag_abstention_conflict(value, "a concrete answer")
    assert not is_crag_abstention_conflict(value, "invalid question")
    assert not is_crag_abstention_conflict(
        {**value, "benchmark": "hotpotqa"}, "a concrete answer"
    )


def test_soft_family_balance_keeps_all_and_does_not_use_action() -> None:
    rows = [row(f"crag-{index}", "crag") for index in range(4)]
    rows += [row("finqa-0", "finqa")]
    balanced = soft_family_balance(rows, seed=42, max_repeat=2)
    assert {value["uid"] for value in balanced} == {value["uid"] for value in rows}
    counts = {}
    for value in balanced:
        counts[value["benchmark"]] = counts.get(value["benchmark"], 0) + 1
    assert counts == {"crag": 4, "finqa": 2}


def test_family_action_reliability_is_smoothed_toward_family_rate() -> None:
    source = {"q": {"benchmark": "finqa"}}
    successful = {
        "selection_quality": {
            "task_success": True,
            "expert": True,
            "judge_correct": True,
            "native_pass": True,
            "operation_failures": 0,
            "zero_yield_calls": 0,
        },
        "trace": [],
    }
    failed_code = {
        "selection_quality": {
            "task_success": False,
            "expert": False,
            "judge_correct": False,
            "native_pass": False,
            "operation_failures": 1,
            "zero_yield_calls": 0,
        },
        "trace": [{"action": {"action": "SYNTHESIZE", "level": "code"}}],
    }
    stats, reliability = family_action_attempt_statistics(
        {"q": {0: successful, 1: failed_code}},
        source,
        prior_strength=2,
    )
    assert stats["finqa"]["primitive"]["expert_rate"] == 1.0
    assert stats["finqa"]["code"]["expert_rate"] == 0.0
    assert reliability[("finqa", "primitive")] > reliability[("finqa", "code")]


def test_candidate_rank_uses_action_reliability_only_when_enabled() -> None:
    def candidate(uid: str, reliability: float, f1: float) -> dict:
        return {
            "uid": uid,
            "selection": {
                "family_action_reliability": reliability,
                "serialized_tokens": 100,
                "quality": {
                    "native_pass": False,
                    "answer_exact": False,
                    "answer_f1": f1,
                    "zero_yield_calls": 0,
                    "router_repairs": 0,
                    "router_turns": 2,
                    "total_tokens": 200,
                },
            },
        }

    reliable = candidate("reliable", 0.8, 0.5)
    higher_f1 = candidate("higher-f1", 0.2, 0.9)
    assert candidate_rank(higher_f1, 42) > candidate_rank(reliable, 42)
    assert candidate_rank(
        reliable, 42, use_family_action_reliability=True
    ) > candidate_rank(
        higher_f1, 42, use_family_action_reliability=True
    )
