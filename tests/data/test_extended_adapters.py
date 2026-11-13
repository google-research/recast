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

import bz2
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path



from mem_router.data import adapters as extended_adapters, manifest


class ExtendedAdapterTest(unittest.TestCase):
    def test_crag_bz2(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "crag.jsonl.bz2"
            example = {
                "interaction_id": "crag-1",
                "query": "Where was the author born?",
                "answer": "Example City",
                "question_type": "simple",
                "search_results": [{
                    "page_name": "Biography",
                    "page_url": "https://example.invalid/bio",
                    "page_snippet": "Author biography",
                    "page_result": "<html><p>The author was born in Example City.</p></html>",
                }],
            }
            with bz2.open(source, "wt", encoding="utf-8") as handle:
                handle.write(json.dumps(example) + "\n")
            rows = extended_adapters.crag(
                source,
                start=0,
                limit=1,
                granularity="block",
                max_chars=500,
                max_blocks_per_page=0,
            )
            self.assertEqual(rows[0]["uid"], "crag-1")
            self.assertTrue(any("Example City" in row["text"] for row in rows[0]["records"]))

    def test_loghub_gold_is_withheld(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            system = root / "Demo"
            system.mkdir()
            raw = system / "Demo_2k.log"
            raw.write_text(
                "240101 000000 first\n240101 000100 second\n240101 001000 third\n",
                encoding="utf-8",
            )
            structured = system / "Demo_2k.log_structured.csv"
            with structured.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=("Date", "Time", "Content"))
                writer.writeheader()
                writer.writerows([
                    {"Date": "240101", "Time": "000000", "Content": "first"},
                    {"Date": "240101", "Time": "000100", "Content": "second"},
                    {"Date": "240101", "Time": "001000", "Content": "third"},
                ])
            rows = extended_adapters.loghub(
                root,
                systems=["Demo"],
                task_families=["rolling_max", "longest_gap"],
                windows=[5],
                start=0,
                limit=0,
            )
            self.assertEqual([row["golden_answer"] for row in rows], ["2", "540"])
            encoded_records = json.dumps([row["records"] for row in rows])
            self.assertNotIn("structured.csv", encoded_records)

    def test_file_reference_loads_text(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "sample.log"
            source.write_text("one log line", encoding="utf-8")
            row = {
                "uid": "one",
                "task": "Count lines",
                "golden_answer": "1",
                "records": [extended_adapters.file_reference(
                    source, root=root, record_id="raw"
                )],
            }
            target = root / "manifest.jsonl"
            target.write_text(json.dumps(row) + "\n", encoding="utf-8")
            loaded = manifest.load(target)
            self.assertEqual(loaded[0]["records"][0]["text"], "one log line")

    def test_sweqa(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repo = root / "repo"
            repo.mkdir()
            (repo / "module.py").write_text("def answer(): return 42\n", encoding="utf-8")
            benchmark = root / "demo.jsonl"
            benchmark.write_text(
                json.dumps({"question": "What does answer return?", "answer": "42"}) + "\n",
                encoding="utf-8",
            )
            rows = extended_adapters.sweqa(
                benchmark,
                repo,
                repo_name="demo",
                start=0,
                limit=1,
                max_files=0,
                max_file_bytes=1000,
            )
            self.assertEqual(rows[0]["golden_answer"], "42")
            self.assertEqual(len(rows[0]["records"]), 1)

    def test_discoverybench(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "eval").mkdir()
            with (root / "eval" / "answer_key_synth.csv").open(
                "w", newline="", encoding="utf-8"
            ) as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=("dataset", "metadataid", "query_id", "gold_hypo"),
                )
                writer.writeheader()
                writer.writerow({
                    "dataset": "demo",
                    "metadataid": "0",
                    "query_id": "q1",
                    "gold_hypo": "x increases with y",
                })
            directory = root / "discoverybench" / "synth" / "test" / "demo"
            directory.mkdir(parents=True)
            (directory / "data.csv").write_text("x,y\n1,2\n", encoding="utf-8")
            (directory / "metadata_0.json").write_text(json.dumps({
                "datasets": [{
                    "name": "data.csv",
                    "description": "Two numeric variables.",
                    "columns": ["x", "y"],
                }],
                "queries": [{"qid": "q1", "question": "How does x relate to y?"}],
            }), encoding="utf-8")
            rows = extended_adapters.discoverybench(
                root,
                split="synth/test",
                start=0,
                limit=1,
            )
            self.assertEqual(rows[0]["golden_answer"], "x increases with y")
            self.assertEqual(rows[0]["metadata"]["query_id"], "q1")


if __name__ == "__main__":
    unittest.main()
