#!/usr/bin/env python3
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

"""Normalize upstream FinQA, HiTab, HotpotQA, and MultiHiertt examples.

These adapters preserve the original RECAST input representation.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import pyarrow.parquet as pq


def hotpotqa_example(raw):
    records = []
    for index, title in enumerate(raw["context"]["title"]):
        records.append({
            "record_id": f"paragraph_{index}",
            "text": json.dumps({"title": title, "sentences": raw["context"]["sentences"][index]}, ensure_ascii=False),
            "metadata": {"title": title, "paragraph_index": index},
        })
    return {
        "uid": f"hotpotqa:{raw['id']}", "benchmark": "hotpotqa",
        "task": ("Answer the question using only the supplied Wikipedia paragraphs. Return only the concise answer."
                 "\n\nQuestion: " + str(raw["question"])).strip(),
        "golden_answer": str(raw["answer"]), "question_type": str(raw.get("type", "multi_hop")),
        "source_description": "Titled Wikipedia paragraphs. Relevant evidence may span multiple independent records and distractors are present.",
        "source_schema": {}, "records": records, "metadata": {},
    }


def hitab_example(raw, table, index):
    table_id = str(raw["table_id"])
    answer = _json_safe(raw.get("answer", []))
    if not isinstance(answer, list):
        answer = [answer]
    aggregations = [str(value) for value in raw.get("aggregation", []) if str(value).strip()]
    return {
        "uid": str(raw.get("id", f"hitab_{index}")), "benchmark": "hitab",
        "task": ("Answer the question using the complete supplied hierarchical table. "
                 "Respect its merged multi-level row and column headers. Return only a JSON list of answer values."
                 "\n\nQuestion: " + str(raw.get("question", ""))).strip(),
        "golden_answer": json.dumps(answer, ensure_ascii=False),
        "question_type": "hierarchical_table_qa:" + ("+".join(aggregations) if aggregations else "unknown"),
        "source_description": "One complete hierarchical table. Data rows contain their expanded multi-level row headers and each value's expanded multi-level column headers; a separate record preserves the native hierarchy and merged-region structure.",
        "source_schema": {
            "representation": "hierarchical table rows",
            "description": "HiTab row records with row_headers and values; each value has column_index, column_headers, and value.",
            "relationships": ["All records with the same table_id belong to one table."],
        },
        "records": _hitab_records(table, table_id=table_id),
        "metadata": {
            "source_index": index, "table_id": table_id, "table_source": raw.get("table_source"),
            "aggregation": aggregations, "table_file": f"data/sources/HiTab/data/tables/raw/{table_id}.json",
            "official_evaluator": "HiTab question-answering accuracy",
        },
    }


def reconstruct_other_benchmarks(cache, selected):
    examples = {}
    for split in ("train", "dev", "test"):
        path = cache / f"finqa/dataset/{split}.json"
        for index, raw in enumerate(json.loads(path.read_text())):
            uid = f"finqa:{raw.get('id', index)}"
            if uid in selected:
                examples[uid] = finqa_example(raw, index)
    print("Read FinQA", flush=True)
    for path in sorted((cache / "hotpotqa/distractor").glob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
            for raw in batch.to_pylist():
                uid = f"hotpotqa:{raw['id']}"
                if uid in selected:
                    examples[uid] = hotpotqa_example(raw)
    print("Read HotpotQA", flush=True)
    with ZipFile(cache / "hitab/data/tables.zip") as archive:
        for split in ("train", "dev", "test"):
            with (cache / f"hitab/data/{split}_samples.jsonl").open() as handle:
                for index, line in enumerate(handle):
                    if not line.strip():
                        continue
                    raw = json.loads(line)
                    uid = str(raw.get("id", f"hitab_{index}"))
                    if uid in selected:
                        table = json.loads(archive.read(f"tables/raw/{raw['table_id']}.json"))
                        examples[uid] = hitab_example(raw, table, index)
    print("Read HiTab", flush=True)
    # Each upstream split consists of one Parquet shard. source_index is the
    # row position within that split, as in the original collection adapter.
    for path in sorted((cache / "multihiertt/data").glob("*.parquet")):
        index = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
            for raw in batch.to_pylist():
                uid = f"multihiertt:{raw['uid']}"
                if uid in selected:
                    examples[uid] = multihiertt_example(index, raw)
                index += 1
    print("Read MultiHiertt", flush=True)
    return examples

def _json_safe(value: Any) -> Any:
    """Convert pandas/numpy values and non-finite floats to JSON values."""
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return None if math.isnan(value) else value
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item"):
        return _json_safe(value.item())
    return str(value)

def _expanded_hitab_texts(table: Mapping[str, Any]) -> list[list[Any]]:
    texts = table.get("texts", [])
    if not isinstance(texts, list) or not all(
        isinstance(row, list) for row in texts
    ):
        raise ValueError("HiTab table has no valid texts matrix.")
    expanded = [list(row) for row in texts]
    for region in table.get("merged_regions", []) or []:
        if not isinstance(region, Mapping):
            continue
        try:
            first_row = int(region["first_row"])
            last_row = int(region["last_row"])
            first_column = int(region["first_column"])
            last_column = int(region["last_column"])
            value = expanded[first_row][first_column]
        except (KeyError, IndexError, TypeError, ValueError):
            continue
        for row_index in range(first_row, last_row + 1):
            if row_index < 0 or row_index >= len(expanded):
                continue
            for column_index in range(first_column, last_column + 1):
                if 0 <= column_index < len(expanded[row_index]):
                    expanded[row_index][column_index] = value
    return expanded

def _hitab_records(
    table: Mapping[str, Any], *, table_id: str
) -> list[dict[str, Any]]:
    """Retain complete table values while making header paths searchable."""
    texts = _expanded_hitab_texts(table)
    top_rows = int(table.get("top_header_rows_num", 0) or 0)
    left_columns = int(table.get("left_header_columns_num", 0) or 0)
    structure = {
        "record_type": "hierarchy",
        "table_id": table_id,
        "top_header_rows_num": top_rows,
        "left_header_columns_num": left_columns,
        "top_root": table.get("top_root", {}),
        "left_root": table.get("left_root", {}),
        "merged_regions": table.get("merged_regions", []),
    }
    for key in ("title", "caption", "page_title", "section_title"):
        if key in table:
            structure[key] = table[key]
    records = [{
        "record_id": "table_hierarchy",
        "text": json.dumps(structure, ensure_ascii=False),
        "metadata": {
            "record_type": "hierarchy",
            "table_id": table_id,
            "row_count": len(texts),
            "column_count": max((len(row) for row in texts), default=0),
        },
    }]
    data_start = min(max(top_rows, 0), len(texts))
    for row_index in range(data_start, len(texts)):
        raw_row = texts[row_index]
        row_headers = [
            raw_row[column_index]
            for column_index in range(min(left_columns, len(raw_row)))
            if str(raw_row[column_index]).strip()
        ]
        values = []
        for column_index in range(left_columns, len(raw_row)):
            value = raw_row[column_index]
            if not str(value).strip():
                continue
            column_headers = [
                texts[header_index][column_index]
                for header_index in range(data_start)
                if column_index < len(texts[header_index])
                and str(texts[header_index][column_index]).strip()
            ]
            values.append({
                "column_index": column_index,
                "column_headers": column_headers,
                "value": value,
            })
        if not row_headers and not values:
            continue
        content = {
            "record_type": "table_row",
            "table_id": table_id,
            "row_index": row_index,
            "row_headers": row_headers,
            "values": values,
        }
        records.append({
            "record_id": f"table_row_{row_index}",
            "text": json.dumps(content, ensure_ascii=False),
            "metadata": {
                "record_type": "table_row",
                "table_id": table_id,
                "row_index": row_index,
            },
        })
    return records


def finqa_example(example: Mapping[str, Any], source_index: int) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for row_index, table_row in enumerate(example.get("table", [])):
        if not isinstance(table_row, list):
            continue
        label = str(table_row[0]) if table_row else ""
        for column_index, value in enumerate(table_row):
            records.append({
                "record_id": f"table_{row_index}_{column_index}",
                "text": json.dumps({
                    "record_type": "table_cell", "row_label": label,
                    "row_index": row_index, "column_index": column_index,
                    "value": value,
                }, ensure_ascii=False),
                "metadata": {"record_type": "table_cell", "row_label": label,
                             "row_index": row_index, "column_index": column_index},
            })
    for section in ("pre_text", "post_text"):
        for paragraph_index, text in enumerate(example.get(section, [])):
            records.append({
                "record_id": f"{section}_{paragraph_index}", "text": str(text),
                "metadata": {"record_type": "text", "section": section,
                             "paragraph_index": paragraph_index},
            })
    qa = example["qa"]
    row = {
        "uid": str(example.get("id", source_index)), "benchmark": "finqa",
        "task": "Answer the financial question from the supplied table and text records. Preserve the requested unit and return only the answer.\n\nQuestion: " + str(qa["question"]),
        "golden_answer": str(qa["answer"]), "question_type": "numerical_reasoning",
        "source_description": "Financial report table-cell and prose records. Exact arithmetic may be required after selecting operands.",
        "records": records,
    }
    row["uid"] = "finqa:" + row["uid"]
    row["task"] = row["task"].strip()
    row["source_schema"] = {}
    row["metadata"] = {}
    return row


def multihiertt_example(index: int, raw: Mapping[str, Any]) -> dict[str, Any]:
    records = []
    for table_index, html in enumerate(raw.get("tables") or []):
        records.append({"record_id": f"table_{table_index}", "text": str(html),
                        "metadata": {"record_type": "html_table",
                                     "table_index": table_index, "format": "html"}})
    for paragraph_index, paragraph in enumerate(raw.get("paragraphs") or []):
        text = str(paragraph).strip()
        if text and not text.startswith("## Table "):
            records.append({"record_id": f"paragraph_{paragraph_index}", "text": text,
                            "metadata": {"record_type": "paragraph",
                                         "paragraph_index": paragraph_index}})
    program = str(raw.get("program") or "").strip()
    row = {
        "uid": str(raw["uid"]), "benchmark": "multihiertt",
        "task": "Answer the question using the complete supplied HTML tables and paragraphs. Perform any required numerical operation and return only the concise answer.\n\nQuestion: " + str(raw["question"]),
        "golden_answer": str(raw["answer"]),
        "question_type": program.split("(", 1)[0] if program else "span",
        "source_description": "One financial document containing multiple raw hierarchical HTML tables and surrounding paragraph records. Evidence may need to be linked across tables or between tables and text.",
        "source_schema": {"record_types": ["html_table", "paragraph"],
                          "table_format": "html"},
        "records": records, "metadata": {"source_index": index},
    }
    row["uid"] = "multihiertt:" + row["uid"]
    row["task"] = row["task"].strip()
    return row
