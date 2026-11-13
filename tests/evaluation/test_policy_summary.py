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

from mem_router.evaluation.policy import summarize


def _row(uid: str, benchmark: str, reward: float) -> dict:
    return {
        "uid": uid,
        "benchmark": benchmark,
        "reward": reward,
        "answer_exact": reward,
        "answer_f1": reward,
        "router_turns": 0,
        "trace": [],
        "usage": {},
    }


def test_summary_reports_family_macro_accuracy() -> None:
    rows = [
        _row("h1", "hotpotqa", 1.0),
        _row("h2", "hotpotqa", 0.0),
        _row("l1", "LaMP-1", 1.0),
    ]
    value = summarize(rows)
    assert value["families"] == {
        "hotpotqa": {"correct": 1, "total": 2, "accuracy": 0.5},
        "lamp": {"correct": 1, "total": 1, "accuracy": 1.0},
    }
    assert value["macro_llm_judge_accuracy"] == 0.75
