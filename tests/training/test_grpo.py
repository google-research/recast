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

import torch

from mem_router.training.checkpoints import resolve
from mem_router.training.reward import score_action




class GrpoRewardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.target = json.dumps(
            {
                "action": "CALL_PRIMITIVE",
                "evidence_goal": "find the relevant paragraph",
                "primitive": "lexical",
                "arguments": {"query": "relevant title", "top_k": 3},
                "reason": "retrieve the named page",
            }
        )

    def test_exact_action_has_unit_reward(self) -> None:
        score = score_action(self.target, self.target)
        self.assertEqual(score["score"], 1.0)
        self.assertEqual(score["exact_match"], 1.0)

    def test_invalid_json_has_zero_reward(self) -> None:
        score = score_action("not json", self.target)
        self.assertEqual(score["score"], 0.0)
        self.assertEqual(score["json_valid"], 0.0)

    def test_wrong_action_gets_only_format_and_schema_credit(self) -> None:
        candidate = json.dumps(
            {
                "action": "ACCEPT_CONTEXT",
                "reason": "done",
            }
        )
        score = score_action(candidate, self.target)
        self.assertEqual(score["action_match"], 0.0)
        self.assertAlmostEqual(score["score"], 0.25)


    def test_one_step_compose_uses_runtime_normalization(self) -> None:
        target = {
            "action": "SYNTHESIZE",
            "level": "compose",
            "evidence_goal": "retrieve the relevant paragraph",
            "program": {
                "name": "retrieve_one",
                "description": "Run one semantic retrieval.",
                "steps": [{
                    "id": "passage",
                    "primitive": "semantic",
                    "arguments": {"query": "relevant title", "top_k": 3},
                    "input": "source",
                }],
                "emit": ["passage"],
            },
            "reason": "semantic retrieval matches the paraphrase",
        }
        candidate = json.loads(json.dumps(target))
        candidate["program"]["steps"][0]["arguments"].update(
            top_k="3", scope_record_ids=[]
        )

        score = score_action(json.dumps(candidate), json.dumps(target))

        self.assertEqual(score["schema_valid"], 1.0)
        self.assertEqual(score["core_match"], 1.0)
        self.assertEqual(score["exact_match"], 1.0)

class CheckpointResolverTests(unittest.TestCase):
    def test_raw_qwen_initialization_uses_base_model_without_sft(self) -> None:
        result = resolve("qwen3.5-9b", "raw")

        self.assertEqual(result["selection"], "raw_base")
        self.assertEqual(result["model_path"], "Qwen/Qwen3.5-9B")
        self.assertEqual(result["tokenizer_path"], "Qwen/Qwen3.5-9B")
        self.assertEqual(result["adapter_path"], "")
        self.assertEqual(result["run_dir"], "")

    def test_raw_initialization_rejects_checkpoint_override(self) -> None:
        with self.assertRaisesRegex(ValueError, "does not accept a checkpoint"):
            resolve("qwen3.5-9b", "raw", Path("checkpoint-20"))

    def test_completed_qwen_lora_output_resolves(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            lora_run = Path(directory)
            (lora_run / "adapter_config.json").write_text(
                json.dumps({
                    "base_model_name_or_path": "Qwen/Qwen3.5-9B",
                    "r": 32,
                    "lora_alpha": 64,
                }),
                encoding="utf-8",
            )
            (lora_run / "adapter_model.safetensors").touch()
            (lora_run / "selected_checkpoint.json").write_text(
                json.dumps({"best_checkpoint": "checkpoint-100"}),
                encoding="utf-8",
            )
            result = resolve("qwen3.5-9b", "lora", lora_run)
            self.assertEqual(result["selection"], "promoted_best")
            self.assertEqual(result["lora_rank"], 32)
            self.assertTrue(Path(result["adapter_path"]).is_dir())



class AttentionFallbackTests(unittest.TestCase):
    def test_unpad_and_pad_round_trip_without_flash_attn(self) -> None:
        from verl.utils.attention_utils import pad_input, unpad_input

        values = torch.arange(12).reshape(2, 3, 2)
        mask = torch.tensor([[0, 1, 1], [1, 0, 1]])
        unpadded, indices, cumulative_lengths, max_length = unpad_input(values, mask)

        self.assertEqual(indices.tolist(), [1, 2, 3, 5])
        self.assertEqual(cumulative_lengths.tolist(), [0, 2, 4])
        self.assertEqual(max_length, 2)
        self.assertTrue(torch.equal(unpadded, values.reshape(6, 2)[indices]))

        restored = pad_input(unpadded, indices, batch_size=2, sequence_length=3)
        self.assertTrue(torch.equal(restored[mask.bool()], values[mask.bool()]))
        self.assertTrue(
            torch.equal(
                restored[~mask.bool()], torch.zeros_like(restored[~mask.bool()])
            )
        )


class VerlCompatibilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.patch = Path(
            "patches/verl-v0.8.0-router-grpo-compat.patch"
        ).read_text(encoding="utf-8")

    def test_old_log_prob_entropy_is_optional(self) -> None:
        self.assertIn(
            "calculate_entropy = actor_config.calculate_entropy or "
            "actor_config.entropy_coeff != 0.0",
            self.patch,
        )
        self.assertIn("if entropy is not None:", self.patch)

    def test_checkpoint_releases_cuda_cache_before_vllm_wake(self) -> None:
        checkpoint = self.patch.index("def save_checkpoint")
        update = self.patch.index("async def update_weights", checkpoint)
        self.assertIn(
            "aggressive_empty_cache(force_sync=True)",
            self.patch[checkpoint:update],
        )

    def test_actor_cache_is_released_before_vllm_weight_wake(self) -> None:
        update = self.patch.index("async def update_weights")
        excerpt = self.patch[update:]
        expandable = excerpt.index("set_expandable_segments(False)")
        empty_cache = excerpt.index("aggressive_empty_cache(force_sync=True)")
        resume = excerpt.index("resume rollout memory")
        self.assertLess(expandable, empty_cache)
        self.assertLess(empty_cache, resume)


if __name__ == "__main__":
    unittest.main()
