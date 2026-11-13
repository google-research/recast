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

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path



from mem_router.data import adapters as extended_adapters
from mem_router.evaluation.tables import databench_correct, hitab_correct


class TableQABenchmarkTest(unittest.TestCase):
    def test_hitab_expands_merged_hierarchical_headers(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            tables = root / "tables"
            tables.mkdir()
            (tables / "table-1.json").write_text(json.dumps({
                "texts": [
                    ["", "Revenue", ""],
                    ["Region", "2023", "2024"],
                    ["North", 10, 12],
                ],
                "top_header_rows_num": 2,
                "left_header_columns_num": 1,
                "top_root": {"row_index": -1, "column_index": -1},
                "left_root": {"row_index": -1, "column_index": -1},
                "merged_regions": [{
                    "first_row": 0,
                    "last_row": 0,
                    "first_column": 1,
                    "last_column": 2,
                }],
            }), encoding="utf-8")
            samples = root / "dev_samples.jsonl"
            samples.write_text(json.dumps({
                "id": "question-1",
                "table_id": "table-1",
                "table_source": "demo",
                "question": "What was North revenue in 2024?",
                "answer": [12],
                "aggregation": ["none"],
                "answer_formulas": ["=C3"],
            }) + "\n", encoding="utf-8")

            rows = extended_adapters.hitab(
                samples, tables, start=0, limit=0
            )

            self.assertEqual(rows[0]["golden_answer"], "[12]")
            data_record = json.loads(rows[0]["records"][1]["text"])
            self.assertEqual(data_record["row_headers"], ["North"])
            self.assertEqual(
                data_record["values"][1]["column_headers"],
                ["Revenue", "2024"],
            )
            self.assertNotIn("answer_formulas", json.dumps(rows[0]["records"]))

    def test_databench_keeps_complete_table_file_backed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / "data" / "001_Demo"
            directory.mkdir(parents=True)
            with (directory / "qa.csv").open(
                "w", encoding="utf-8", newline=""
            ) as handle:
                writer = csv.DictWriter(handle, fieldnames=(
                    "question",
                    "answer",
                    "type",
                    "columns_used",
                    "column_types",
                    "sample_answer",
                ))
                writer.writeheader()
                writer.writerow({
                    "question": "Which labels occur?",
                    "answer": "['A', 'B']",
                    "type": "list[category]",
                    "columns_used": "['label']",
                    "column_types": "['category']",
                    "sample_answer": "['A']",
                })
            (directory / "all.csv").write_text(
                "label,value\nA,1\nB,2\n", encoding="utf-8"
            )

            rows = extended_adapters.databench(
                root, variant="full", start=0, limit=0
            )

            self.assertEqual(rows[0]["golden_answer"], '["A", "B"]')
            record = rows[0]["records"][0]
            self.assertEqual(record["text"], "")
            self.assertFalse(record["metadata"]["load_text_from_path"])
            self.assertEqual(record["metadata"]["columns"], ["label", "value"])

    def test_native_table_qa_comparisons(self):
        self.assertTrue(hitab_correct("[139337]", "[139337.0]"))
        self.assertTrue(hitab_correct('["30%"]', "[0.3]"))
        self.assertTrue(
            databench_correct(
                "[2.349, 1.111]",
                "[1.119, 2.341]",
                "list[number]",
            )
        )
        self.assertTrue(databench_correct("yes", "true", "boolean"))
        self.assertFalse(databench_correct("A", "a", "category"))


if __name__ == "__main__":
    unittest.main()
