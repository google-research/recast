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
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mem_router.data.llamafactory import (
    convert_trajectory,
    dataset_description,
    export_dataset,
)


def selected_trajectory(uid: str = "q1") -> dict:
    return {
        "uid": uid,
        "benchmark": "hotpotqa",
        "question_type": "bridge",
        "framework": "direct-code-minimal",
        "trace": [
            {
                "router_input": {"task": "Question?", "round": 0},
                "action": {
                    "action": "CALL_PRIMITIVE",
                    "primitive": "lexical",
                    "arguments": {"query": "Question?", "top_k": 3},
                },
            },
            {
                "router_input": {
                    "task": "Question?",
                    "round": 1,
                    "accumulated_evidence": [{"record_id": "paragraph_0"}],
                },
                "action": {
                    "action": "ACCEPT_CONTEXT",
                    "reason": "The evidence is sufficient.",
                },
            },
        ],
        "collection": {"candidate_index": 2},
        "selection": {
            "quality": {
                "expert": True,
                "answer_exact": True,
                "answer_f1": 1.0,
                "support_recall": 1.0,
            }
        },
    }


class LlamaFactoryConversionTest(unittest.TestCase):
    @patch(
        "mem_router.data.llamafactory.router_system_prompt",
        return_value="router system",
    )
    def test_converts_to_alternating_multiturn_sharegpt(self, _) -> None:
        converted = convert_trajectory(selected_trajectory())
        self.assertEqual(converted["system"], "router system")
        self.assertEqual(
            [message["from"] for message in converted["conversations"]],
            ["human", "gpt", "human", "gpt"],
        )
        self.assertEqual(
            json.loads(converted["conversations"][1]["value"])["action"],
            "CALL_PRIMITIVE",
        )
        self.assertEqual(
            json.loads(converted["conversations"][-1]["value"])["action"],
            "ACCEPT_CONTEXT",
        )
        self.assertEqual(converted["metadata"]["candidate_index"], 2)

    @patch(
        "mem_router.data.llamafactory.router_system_prompt",
        return_value="router system",
    )
    def test_rejects_nonexpert_and_incomplete_trace(self, _) -> None:
        nonexpert = selected_trajectory()
        nonexpert["selection"]["quality"]["expert"] = False
        with self.assertRaisesRegex(ValueError, "not a strict expert"):
            convert_trajectory(nonexpert)

        incomplete = selected_trajectory()
        incomplete["trace"] = incomplete["trace"][:1]
        with self.assertRaisesRegex(ValueError, "exactly one ACCEPT_CONTEXT"):
            convert_trajectory(incomplete)

    @patch(
        "mem_router.data.llamafactory.router_system_prompt",
        return_value="router system",
    )
    def test_streaming_export_and_dataset_registration(self, _) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_path = root / "selected.jsonl"
            input_path.write_text(
                "\n".join(
                    json.dumps(selected_trajectory(uid))
                    for uid in ("q1", "q2")
                )
                + "\n",
                encoding="utf-8",
            )
            output_dir = root / "llamafactory"
            summary = export_dataset(
                input_path=input_path,
                output_dir=output_dir,
                dataset_name="router_sft",
                file_name="router_sft.jsonl",
            )
            rows = [
                json.loads(line)
                for line in (output_dir / "router_sft.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            info = json.loads(
                (output_dir / "dataset_info.json").read_text(encoding="utf-8")
            )
            self.assertEqual(len(rows), 2)
            self.assertEqual(summary["examples"], 2)
            self.assertEqual(summary["messages"], 8)
            self.assertEqual(
                info["router_sft"], dataset_description("router_sft.jsonl")
            )


if __name__ == "__main__":
    unittest.main()
