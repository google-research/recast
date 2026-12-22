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

"""Offline tests using synthetic records only."""

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import download_data
import prepare_data
import regenerate_sft
import benchmark_sources


class PreparationTest(unittest.TestCase):
    def test_cache_rejects_missing_or_changed_files_without_network(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            asset = {"path": "source.json", "sha256": "0" * 64, "url": "https://example.invalid/data"}
            with self.assertRaises(FileNotFoundError):
                download_data.download(asset, root, offline=True)
            (root / "source.json").write_text("changed")
            with self.assertRaises(ValueError):
                download_data.download(asset, root, offline=True)

    def test_lamp_profile_preserves_ids_order_and_content(self):
        row = prepare_data.lamp_example({"id": "123", "input": "Task", "profile": [
            {"id": "p2", "description": "Synthetic description", "tag": "fiction"},
            {"id": "p1", "description": "Second synthetic description", "tag": "history"},
        ]}, "fiction", 2)
        self.assertEqual(row["uid"], "lamp2:123")
        self.assertEqual([r["record_id"] for r in row["records"]], ["profile_p2", "profile_p1"])
        self.assertEqual(json.loads(row["records"][0]["text"]),
                         {"description": "Synthetic description", "tag": "fiction"})

    def test_databench_uses_sample_answer_and_complete_table_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "databench/data/001_Synthetic"
            folder.mkdir(parents=True)
            pq.write_table(pa.table({"value": [1, 2]}), folder / "sample.parquet")
            pq.write_table(pa.Table.from_pylist([{
                "question": "Which values?", "answer": "[9]", "sample_answer": "[1, 2]",
                "type": "list", "columns_used": "['value']", "column_types": "['number']",
            }]), folder / "qa.parquet")
            row = prepare_data.databench_example("databench_lite_001_Synthetic_0000", root)
            self.assertEqual(row["golden_answer"], "[1, 2]")
            self.assertEqual(row["records"][0]["metadata"]["row_count"], 2)
            self.assertEqual(row["metadata"]["columns_used"], ["value"])
            self.assertTrue(row["records"][0]["metadata"]["absolute_path"].startswith("data/sources/"))

    def test_reconstruction_hash_detects_changed_answer(self):
        example = prepare_data.lamp_example({"id": "123", "input": "Task", "profile": []}, "x", 2)
        with tempfile.TemporaryDirectory() as directory:
            recipes = Path(directory)
            prepare_data.write_jsonl(recipes / "test.jsonl", [{
                "source": example["uid"], "example_sha256": prepare_data.digest(example),
            }])
            with patch.object(prepare_data, "RECIPES", recipes):
                self.assertEqual(prepare_data.input_rows("test", {example["uid"]: example}), [example])
                example["golden_answer"] = "changed"
                with self.assertRaises(ValueError):
                    prepare_data.input_rows("test", {example["uid"]: example})

    def test_export_rejects_failed_or_automatically_terminated_routes(self):
        example = {"uid": "lamp2:123", "benchmark": "lamp2", "question_type": "test"}
        trace = [{"router_input": {"task": "Synthetic task"},
                  "action": {"action": "ACCEPT_CONTEXT", "reason": "Evidence ready"}, "results": []}]
        judgment = {"correct": True, "evidence_sufficient": True}
        row = regenerate_sft.convert(example, trace, judgment, 0, "fingerprint")
        self.assertEqual(row["metadata"]["preparation"], "regenerated")
        self.assertEqual([m["from"] for m in row["conversations"]], ["human", "gpt"])
        with self.assertRaises(ValueError):
            regenerate_sft.convert(example, trace, {"correct": False}, 0, "fingerprint")
        invalid = copy.deepcopy(trace)
        invalid[0]["automatic_budget_termination"] = True
        with self.assertRaises(ValueError):
            regenerate_sft.convert(example, invalid, judgment, 0, "fingerprint")

    def test_generation_runs_real_router_with_stubbed_models(self):
        class Model:
            def __init__(self, responses):
                self.responses = iter(responses)

            def complete(self, **kwargs):
                return next(self.responses)

        example = prepare_data.lamp_example({
            "id": "123", "input": "Which genre?",
            "profile": [{"id": "p1", "description": "A synthetic fiction story", "tag": "fiction"}],
        }, "fiction", 2)
        models = {
            "ROUTER": Model([
                json.dumps({"action": "CALL_PRIMITIVE", "primitive": "lexical", "evidence_goal": "Find the genre preference",
                            "arguments": {"query": "fiction", "top_k": 1}, "reason": "Find a preference"}),
                json.dumps({"action": "ACCEPT_CONTEXT", "reason": "Evidence is sufficient"}),
            ]),
            "COMPILER": Model([]), "EXECUTOR": Model(["fiction"]),
            "JUDGE": Model([json.dumps({"correct": True, "evidence_sufficient": True,
                                       "correctness_reason": "Matches", "evidence_reason": "Supported"})]),
        }
        args = SimpleNamespace(attempts=1, temperature=0.8, max_rounds=6)
        row = regenerate_sft.generate(example, models, None, args, "fingerprint")
        self.assertEqual(row["metadata"]["router_turns"], 2)
        self.assertEqual(row["metadata"]["uid"], example["uid"])
        self.assertEqual(json.loads(row["conversations"][0]["value"])["task"], example["task"])
        self.assertEqual(json.loads(row["conversations"][-1]["value"])["action"], "ACCEPT_CONTEXT")

    def test_generated_assembly_preserves_slots_and_rejects_wrong_question(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recipes, generated = root / "recipes", root / "generated"
            uid, task = "lamp2:123", "Synthetic question"
            prepare_data.write_jsonl(recipes / "sources.jsonl", [{
                "uid": uid, "task_sha256": prepare_data.digest(task),
            }])
            prepare_data.write_jsonl(recipes / "sft_train.jsonl", [
                {"source": uid},
            ])
            row = regenerate_sft.convert(
                {"uid": uid, "benchmark": "lamp2", "question_type": "test"},
                [{"router_input": {"task": task}, "action": {"action": "ACCEPT_CONTEXT", "reason": "Ready"}}],
                {"correct": True, "evidence_sufficient": True}, 0, "fingerprint",
            )
            path = generated / "train/00000.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(row))
            with patch.object(prepare_data, "RECIPES", recipes):
                self.assertEqual(prepare_data.sft_rows("train", generated_sft=generated), [row])
                row["conversations"][0]["value"] = json.dumps({"task": "Wrong question"})
                path.write_text(json.dumps(row))
                with self.assertRaises(ValueError):
                    prepare_data.sft_rows("train", generated_sft=generated)

    def test_finqa_preserves_cells_and_prose_order(self):
        raw = {"id": "synthetic", "table": [["Year", "Value"], ["2020", "5"]],
               "pre_text": ["Before"], "post_text": ["After"],
               "qa": {"question": "What value?", "answer": "5"}}
        row = benchmark_sources.finqa_example(raw, 0)
        self.assertEqual(row["uid"], "finqa:synthetic")
        self.assertEqual([r["record_id"] for r in row["records"]],
                         ["table_0_0", "table_0_1", "table_1_0", "table_1_1", "pre_text_0", "post_text_0"])
        self.assertEqual(json.loads(row["records"][3]["text"])["value"], "5")

    def test_hotpotqa_preserves_sentences_and_paragraph_order(self):
        row = benchmark_sources.hotpotqa_example({
            "id": "synthetic", "question": "Where?", "answer": "Town", "type": "bridge",
            "context": {"title": ["First", "Second"], "sentences": [["Sentence.", " Next."], ["Another."]]},
        })
        self.assertEqual(row["uid"], "hotpotqa:synthetic")
        self.assertEqual(json.loads(row["records"][0]["text"])["sentences"], ["Sentence.", " Next."])
        self.assertEqual(row["records"][1]["metadata"]["paragraph_index"], 1)

    def test_hitab_expands_merged_headers_without_changing_values(self):
        table = {
            "texts": [["", "2020", ""], ["", "A", "B"], ["Town", "5", "6"]],
            "top_header_rows_num": 2, "left_header_columns_num": 1,
            "merged_regions": [{"first_row": 0, "last_row": 0, "first_column": 1, "last_column": 2}],
        }
        row = benchmark_sources.hitab_example({
            "id": "synthetic", "table_id": "table", "question": "What value?", "answer": ["5"], "aggregation": ["none"],
        }, table, 3)
        values = json.loads(row["records"][1]["text"])["values"]
        self.assertEqual(values[0]["column_headers"], ["2020", "A"])
        self.assertEqual(values[1]["column_headers"], ["2020", "B"])
        self.assertEqual([v["value"] for v in values], ["5", "6"])
        self.assertEqual(row["metadata"]["source_index"], 3)

    def test_multihiertt_preserves_html_and_original_paragraph_indices(self):
        html = "<table><tr><td>5</td></tr></table>"
        row = benchmark_sources.multihiertt_example(7, {
            "uid": "synthetic", "question": "What value?", "answer": "5", "program": "add(2, 3)",
            "tables": [html], "paragraphs": ["## Table 1", "", " Useful text "],
        })
        self.assertEqual(row["records"][0]["text"], html)
        self.assertEqual(row["records"][1]["record_id"], "paragraph_2")
        self.assertEqual(row["records"][1]["text"], "Useful text")
        self.assertEqual(row["question_type"], "add")
        self.assertEqual(row["metadata"]["source_index"], 7)


if __name__ == "__main__":
    unittest.main()
