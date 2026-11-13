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
import os
from pathlib import Path

import pandas as pd
import pytest

from mem_router.training.agent_loop import (
    _example_from_kwargs,
    compute_trajectory_reward,
)
from mem_router.training.retention import protect_best


def test_official_empty_reference_is_present_not_missing() -> None:
    example = {
        "uid": "finqa:empty-answer",
        "task": "question",
        "golden_answer": "",
        "records": [{"record_id": "r1", "text": "context"}],
    }
    resolved = _example_from_kwargs(
        {"extra_info": {"trajectory_example": json.dumps(example)}}
    )
    assert resolved["golden_answer"] == ""


def test_binary_and_light_shaped_rewards_are_controlled() -> None:
    reward, parts = compute_trajectory_reward(
        correct=True, answer_f1=0.25, trajectory_valid=True, mode="binary"
    )
    assert reward == 1.0
    assert parts == {
        "reward_accuracy_component": 1.0,
        "reward_evidence_component": 0.0,
        "reward_f1_component": 0.0,
        "reward_validity_component": 0.0,
    }
    reward, parts = compute_trajectory_reward(
        correct=False, answer_f1=0.5, trajectory_valid=True, mode="light_shaped"
    )
    assert reward == pytest.approx(0.06)
    assert parts["reward_accuracy_component"] == 0.0
    assert parts["reward_f1_component"] == pytest.approx(0.04)
    assert parts["reward_validity_component"] == pytest.approx(0.02)
    reward, _ = compute_trajectory_reward(
        correct=True, answer_f1=3.0, trajectory_valid=True, mode="light_shaped"
    )
    assert reward == 1.0
    reward, parts = compute_trajectory_reward(
        correct=False,
        evidence_sufficient=True,
        answer_f1=0.5,
        trajectory_valid=True,
        mode="evidence_aware",
    )
    assert reward == pytest.approx(0.135)
    assert parts == {
        "reward_accuracy_component": 0.0,
        "reward_evidence_component": pytest.approx(0.10),
        "reward_f1_component": pytest.approx(0.015),
        "reward_validity_component": pytest.approx(0.02),
    }
    reward, _ = compute_trajectory_reward(
        correct=True,
        evidence_sufficient=True,
        answer_f1=1.0,
        trajectory_valid=True,
        mode="evidence_aware",
    )
    assert reward == 1.0
    with pytest.raises(ValueError, match="TRAJECTORY_REWARD_MODE"):
        compute_trajectory_reward(
            correct=True, answer_f1=1.0, trajectory_valid=True, mode="unknown"
        )


def test_retention_hardlinks_best_two_by_binary_accuracy(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    validation_dir = run_dir / "validation"
    checkpoints = run_dir / "checkpoints"
    validation_dir.mkdir(parents=True)
    metadata = []
    for uid, benchmark, answer in [
        ("d1", "databench", "a"),
        ("f1", "finqa", "b"),
        ("h1", "hotpotqa", "c"),
    ]:
        metadata.append({
            "uid": uid,
            "benchmark": benchmark,
            "benchmark_family": benchmark,
            "trajectory_example": json.dumps({"golden_answer": answer}),
        })
    validation_parquet = tmp_path / "validation.parquet"
    pd.DataFrame({"extra_info": metadata}).to_parquet(validation_parquet)
    step_values = {
        10: [1.0, 0.0, 0.0],
        20: [1.0, 1.0, 0.0],
        30: [1.0, 1.0, 1.0],
    }
    for step, values in step_values.items():
        with (validation_dir / f"{step}.jsonl").open("w") as handle:
            for answer, value in zip(["a", "b", "c"], values, strict=True):
                handle.write(json.dumps({"gts": answer, "accuracy": value}) + "\n")
        checkpoint = checkpoints / f"global_step_{step}"
        checkpoint.mkdir(parents=True)
        (checkpoint / "weights.pt").write_bytes(f"step-{step}".encode())

    state = protect_best(
        run_dir=run_dir, validation_parquet=validation_parquet, best_count=2
    )
    assert [item["step"] for item in state["selected"]] == [30, 20]
    protected = run_dir / "protected_best"
    assert {path.name for path in protected.glob("global_step_*")} == {
        "global_step_20", "global_step_30"
    }
    assert os.stat(checkpoints / "global_step_30" / "weights.pt").st_ino == os.stat(
        protected / "global_step_30" / "weights.pt"
    ).st_ino
