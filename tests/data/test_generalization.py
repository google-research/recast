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
from pathlib import Path

import pandas as pd
import pytest

from mem_router.data.generalization import (
    overlap_reason,
    reference_fingerprints,
    select_diverse,
    table_records,
    tatqa,
    twowiki,
    wikitablequestions,
)


def test_table_records_expose_original_columns() -> None:
    records = table_records(
        [["Year", "Value"], ["2020", "7"], ["2021", "9"]],
        table_id="table-a",
    )
    assert len(records) == 2
    value = json.loads(records[0]["text"])
    assert value["Year"] == "2020"
    assert value["Value"] == "7"
    assert value["record_type"] == "table_row"


def test_wikitablequestions_adapter_preserves_multi_answers(tmp_path: Path) -> None:
    root = tmp_path / "wtq"
    (root / "data").mkdir(parents=True)
    (root / "csv").mkdir()
    with (root / "csv" / "a.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerows([["Name", "Rank"], ["A", "1"], ["B", "2"]])
    with (root / "data" / "pristine-unseen-tables.tsv").open(
        "w", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            delimiter="\t",
            fieldnames=("id", "utterance", "context", "targetValue"),
        )
        writer.writeheader()
        writer.writerow({
            "id": "nu-1",
            "utterance": "Who appears?",
            "context": "csv/a.csv",
            "targetValue": "A|B",
        })
    rows = wikitablequestions(root)
    assert rows[0]["uid"] == "wikitablequestions:nu-1"
    assert json.loads(rows[0]["golden_answer"]) == ["A", "B"]
    assert len(rows[0]["records"]) == 2


def test_twowiki_adapter_keeps_distractors_and_support_private_metadata(
    tmp_path: Path,
) -> None:
    source = tmp_path / "test.parquet"
    pd.DataFrame([{
        "_id": "q1",
        "type": "compositional",
        "question": "Who?",
        "context": json.dumps([["Useful", ["A fact."]], ["Distractor", ["No."]]]),
        "supporting_facts": json.dumps([["Useful", 0]]),
        "evidences": "[]",
        "answer": "A",
    }]).to_parquet(source)
    rows = twowiki(source)
    assert len(rows[0]["records"]) == 2
    assert rows[0]["metadata"]["supporting_record_ids"] == ["paragraph_0"]
    assert rows[0]["question_type"] == "compositional"


def test_twowiki_adapter_rejects_empty_reference(tmp_path: Path) -> None:
    source = tmp_path / "unlabeled.parquet"
    pd.DataFrame([{
        "_id": "q-empty",
        "type": "compositional",
        "question": "Who?",
        "context": json.dumps([["Page", ["A fact."]]]),
        "supporting_facts": "[]",
        "evidences": "[]",
        "answer": "",
    }]).to_parquet(source)
    with pytest.raises(ValueError, match="empty reference answer"):
        twowiki(source)


def test_tatqa_adapter_preserves_scale_and_document_groups(tmp_path: Path) -> None:
    source = tmp_path / "tatqa.json"
    source.write_text(json.dumps([{
        "table": {"uid": "doc", "table": [["Year", "Value"], ["2020", "10"]]},
        "paragraphs": [{"order": 1, "text": "Revenue context."}],
        "questions": [{
            "uid": "q",
            "question": "What percentage?",
            "answer": 10,
            "answer_type": "arithmetic",
            "answer_from": "table",
            "scale": "percent",
            "rel_paragraphs": [],
        }],
    }]))
    rows = tatqa(source)
    assert rows[0]["golden_answer"] == "10%"
    assert rows[0]["metadata"]["source_group"] == "doc"


def test_overlap_filter_uses_wikipedia_titles(tmp_path: Path) -> None:
    reference = tmp_path / "reference.jsonl"
    reference.write_text(json.dumps({
        "uid": "train",
        "task": "Old question",
        "records": [{
            "record_id": "p",
            "text": json.dumps({"title": "Shared Page", "sentences": ["old"]}),
            "metadata": {"title": "Shared Page"},
        }],
    }) + "\n")
    fingerprints = reference_fingerprints([reference])
    candidate = {
        "uid": "new",
        "benchmark": "2wikimultihopqa",
        "task": "New question",
        "records": [{
            "record_id": "p",
            "text": json.dumps({"title": "Shared Page", "sentences": ["new"]}),
            "metadata": {"title": "Shared Page"},
        }],
    }
    assert overlap_reason(candidate, fingerprints) == "wikipedia_title"


def test_diverse_selection_prefers_unique_source_groups() -> None:
    rows = [
        {"uid": str(index), "metadata": {"source_group": group}}
        for index, group in enumerate(("a", "a", "b", "c"))
    ]
    selected = select_diverse(rows, limit=3, seed=7, benchmark="test")
    assert len({row["metadata"]["source_group"] for row in selected}) == 3
