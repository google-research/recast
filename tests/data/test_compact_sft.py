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

from mem_router.data.compact_sft import (
    compact_conversation,
    prepare,
)


def full_state(round_index: int) -> dict:
    return {
        "task": "question",
        "round": round_index,
        "metadata_profile": {"record_count": 2},
        "accumulated_evidence": [
            {
                "origin": "semantic",
                "content": {"text": "answer"},
                "source_record_ids": ["r1"],
            }
        ],
        "execution_feedback_history": [
            {
                "round": 0,
                "action": {"action": "CALL_PRIMITIVE"},
                "result": {
                    "status": "SUCCESS",
                    "new_evidence_count": 1,
                },
            }
        ],
    }


def sft_row(uid: str = "q1") -> dict:
    return {
        "system": "router prompt",
        "metadata": {"uid": uid, "framework": "direct-code-minimal"},
        "conversations": [
            {"from": "human", "value": json.dumps(full_state(0))},
            {
                "from": "gpt",
                "value": json.dumps({
                    "action": "CALL_PRIMITIVE",
                    "tool": "semantic",
                    "arguments": {"query": "answer", "top_k": 2},
                    "reason": "retrieve",
                }),
            },
            {"from": "human", "value": json.dumps(full_state(1))},
            {
                "from": "gpt",
                "value": json.dumps({
                    "action": "ACCEPT_CONTEXT",
                    "reason": "enough evidence",
                }),
            },
        ],
    }


def test_compact_conversation_keeps_round_zero_and_compacts_later_turns() -> None:
    converted, stats = compact_conversation(sft_row())
    first = json.loads(converted["conversations"][0]["value"])
    second = json.loads(converted["conversations"][2]["value"])
    assert first["task"] == "question"
    assert "metadata_profile" in first
    assert second["state_mode"] == "compact_delta"
    assert "task" not in second
    assert "metadata_profile" not in second
    assert second["new_evidence"][0]["source_record_ids"] == ["r1"]
    assert second["retained_evidence_summary"] == {
        "count": 1,
        "source_record_ids": ["r1"],
    }
    assert converted["metadata"]["compact_router_state"] is True
    assert stats["compact_turns"] == 1
    assert stats["original_human_chars"] > 0


def test_prepare_clones_train_eval_and_external_manifest(tmp_path: Path) -> None:
    source = tmp_path / "source"
    llama = source / "llamafactory"
    llama.mkdir(parents=True)
    registrations = {
        "neutral_direct_full_sixbench_code_only_train": {
            "file_name": "train.jsonl",
            "formatting": "sharegpt",
        },
        "neutral_direct_full_sixbench_code_only_internal_eval": {
            "file_name": "eval.jsonl",
            "formatting": "sharegpt",
        },
    }
    (llama / "dataset_info.json").write_text(json.dumps(registrations))
    for name in ("train.jsonl", "eval.jsonl"):
        (llama / name).write_text(json.dumps(sft_row(name)) + "\n")
    summary = {
        "framework": "direct-code-minimal",
        "method": "source",
        "sft": {
            "steps_per_epoch_global_batch_16": 1,
            "train_conversion": {},
            "eval_conversion": {},
        },
    }
    (source / "summary.json").write_text(json.dumps(summary))
    (source / "external_validation.questions.jsonl").write_text(
        json.dumps({"uid": "held-out"}) + "\n"
    )

    output = tmp_path / "compact"
    result = prepare(source_root=source, output_root=output)
    assert result["compact_router_state"] is True
    assert result["sft"]["steps_per_epoch_global_batch_16"] == 1
    output_info = json.loads(
        (output / "llamafactory" / "dataset_info.json").read_text()
    )
    assert set(output_info) == {
        "compact_direct_full_sixbench_code_only_train",
        "compact_direct_full_sixbench_code_only_internal_eval",
    }
    compact_train = (
        output
        / "llamafactory"
        / "compact_direct_full_sixbench_code_only_train.jsonl"
    )
    row = json.loads(compact_train.read_text())
    assert json.loads(row["conversations"][2]["value"])["state_mode"] == (
        "compact_delta"
    )
    assert (output / "external_validation.questions.jsonl").is_file()
