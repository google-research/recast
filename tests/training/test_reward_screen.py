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
from pathlib import Path

from mem_router.training.reward_screen import prepare


def _question(uid: str, benchmark: str) -> dict:
    return {
        "uid": uid,
        "benchmark": benchmark,
        "task": f"question {uid}",
        "golden_answer": "answer",
        "records": [{
            "record_id": f"record-{uid}",
            "text": "answer",
            "metadata": {},
        }],
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_compact_reward_screen_uses_identical_data(tmp_path: Path) -> None:
    policy = {
        "name": "compact_router_state_sft",
        "compact_router_state": True,
        "checkpoint_adapter_sha256": "adapter",
        "checkpoint_config_sha256": "config",
    }
    screen_root = tmp_path / "screen"
    filtered_root = tmp_path / "filtered"
    output_root = tmp_path / "matrix"
    screen_root.mkdir()
    filtered_root.mkdir()
    (screen_root / "summary.json").write_text(
        json.dumps({
            "framework": "direct-code-minimal",
            "policy": policy,
            "candidates": {"rows": 1200, "sha256": "candidate-sha"},
        }),
        encoding="utf-8",
    )
    unfiltered = [
        _question(f"unfiltered-{index}", "finqa")
        for index in range(1200)
    ]
    _write_jsonl(screen_root / "candidates.questions.jsonl", unfiltered)
    train = [_question(f"train-{index}", "finqa") for index in range(8)]
    families = [
        "databench",
        "finqa",
        "hitab",
        "hotpotqa",
        "lamp1",
        "multihiertt",
    ]
    validation = [
        _question(f"{family}-validation-{index}", family)
        for family in families
        for index in range(50)
    ]
    _write_jsonl(
        filtered_root / "train.mixed.soft_family.questions.jsonl",
        train,
    )
    _write_jsonl(filtered_root / "validation.questions.jsonl", validation)
    (filtered_root / "summary.json").write_text(
        json.dumps({
            "framework": "direct-code-minimal",
            "policy": policy,
            "reward_mode": "binary",
            "screening": {
                "questions": 1200,
                "trajectories": 4800,
                "collection_retry_attempts": 0,
                "bucket_counts": {
                    "all_failure": 100,
                    "mixed": 800,
                    "all_success": 300,
                    "collection_retry": 0,
                },
            },
            "train": {"unique_uids": 8},
            "sha256": {"train": "train-sha", "validation": "validation-sha"},
        }),
        encoding="utf-8",
    )

    result = prepare(
        screen_root=screen_root,
        filtered_root=filtered_root,
        output_root=output_root,
        seed=42,
    )

    assert result["compact_router_state"] is True
    assert result["schedule"]["steps_per_epoch"] == 1
    assert result["schedule"]["default_steps"] == 3
    assert result["schedule"]["equal_compute_steps"] == 3
    assert result["schedule"]["unfiltered"]["steps_per_epoch"] == 150
    assert {
        name: value["reward_mode"]
        for name, value in result["variants"].items()
    } == {
        "filtered_binary": "binary",
        "filtered_shaped": "light_shaped",
        "filtered_evidence_aware": "evidence_aware",
        "unfiltered_shaped": "light_shaped",
        "no_sft_filtered_shaped": "light_shaped",
        "no_sft_unfiltered_shaped": "light_shaped",
    }
    filtered_names = (
        "filtered_binary",
        "filtered_shaped",
        "filtered_evidence_aware",
        "no_sft_filtered_shaped",
    )
    for key in ("train_questions", "train_parquet"):
        assert len({
            result["variants"][name]["sha256"][key]
            for name in filtered_names
        }) == 1
    assert len({
        value["sha256"]["validation_parquet"]
        for value in result["variants"].values()
    }) == 1
    assert result["variants"]["unfiltered_shaped"]["train"]["rows"] == 1200
    for key in ("train_questions", "train_parquet"):
        assert (
            result["variants"]["unfiltered_shaped"]["sha256"][key]
            == result["variants"]["no_sft_unfiltered_shaped"]["sha256"][key]
        )
    assert (
        result["variants"]["no_sft_filtered_shaped"]["initialization"]
        == "raw_qwen3.5_9b"
    )
    assert (
        result["variants"]["no_sft_unfiltered_shaped"]["initialization"]
        == "raw_qwen3.5_9b"
    )
    assert result["variants"]["no_sft_unfiltered_shaped"]["pool"] == "unfiltered"
