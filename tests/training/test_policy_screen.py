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

from mem_router.training.policy_screen import (
    balanced_training_rows,
    prepare,
    trajectory_routes,
)


def row(uid: str, benchmark: str) -> dict:
    return {"uid": uid, "benchmark": benchmark}


def test_balanced_training_rows_is_batch_complete() -> None:
    rows = [row(f"finqa-{index}", "finqa") for index in range(9)]
    rows += [row(f"lamp-{index}", "lamp1") for index in range(3)]
    balanced, summary = balanced_training_rows(
        rows, seed=42, batch_size=8, max_rows=24
    )
    assert len(balanced) % 8 == 0
    assert len(balanced) <= 24
    assert {value["uid"] for value in rows}.issubset(
        {value["uid"] for value in balanced}
    )
    assert summary["complete_batches"] == len(balanced) // 8


def test_trajectory_routes_tracks_late_code_escalation() -> None:
    value = {
        "trace": [
            {"action": {"action": "CALL_PRIMITIVE", "primitive": "semantic"}},
            {"action": {"action": "SYNTHESIZE", "level": "code"}},
            {"action": {"action": "ACCEPT_CONTEXT"}},
        ]
    }
    initial, used = trajectory_routes(value)
    assert initial == "primitive"
    assert used == ["code", "primitive"]


def test_prepare_records_compact_policy_and_builds_three_shards(
    tmp_path: Path,
) -> None:
    families = [
        "databench",
        "finqa",
        "hitab",
        "hotpotqa",
        "lamp1",
        "multihiertt",
    ]
    source_rows = []
    stats = []
    for family in families:
        for index in range(2):
            uid = f"{family}-{index}"
            source_rows.append({
                "uid": uid,
                "benchmark": family,
                "task": f"question {uid}",
                "golden_answer": "answer",
                "records": [{"record_id": uid, "text": "answer", "metadata": {}}],
            })
            stats.append({"uid": uid, "reward_stage": "stage_a"})
    validation = [{
        "uid": "validation",
        "benchmark": "hotpotqa",
        "task": "held out",
        "golden_answer": "answer",
        "records": [{"record_id": "v", "text": "answer", "metadata": {}}],
    }]

    source = tmp_path / "source.jsonl"
    question_stats = tmp_path / "stats.jsonl"
    validation_path = tmp_path / "validation.jsonl"
    for path, rows in (
        (source, source_rows),
        (question_stats, stats),
        (validation_path, validation),
    ):
        path.write_text("".join(json.dumps(item) + "\n" for item in rows))

    summary = prepare(
        source_manifests=[source],
        question_stats=question_stats,
        validation_questions=validation_path,
        output_dir=tmp_path / "screen",
        candidate_limit=12,
        machines=3,
        seed=42,
        policy_name="compact_router_state_sft",
        compact_router_state=True,
        checkpoint_adapter_sha256="adapter-hash",
        checkpoint_config_sha256="config-hash",
    )
    assert summary["machines"] == 3
    assert sum(item["rows"] for item in summary["shards"].values()) == 12
    assert summary["policy"]["compact_router_state"] is True
    assert summary["policy"]["checkpoint_adapter_sha256"] == "adapter-hash"
