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

"""Convert supported public datasets to the shared manifest contract."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mem_router.data import adapters as extended_adapters


def write_jsonl(rows: list[dict[str, Any]], output: Path) -> None:
    seen_uids = set()
    for index, row in enumerate(rows):
        uid = str(row.get("uid", "")).strip()
        task = str(row.get("task", "")).strip()
        records = row.get("records")
        if not uid or not task or not isinstance(records, list) or not records:
            raise ValueError(
                f"Prepared row {index} must have uid, task, and records."
            )
        if uid in seen_uids:
            raise ValueError(f"Duplicate prepared uid: {uid}")
        seen_uids.add(uid)
        record_ids = [str(record.get("record_id", "")) for record in records]
        if any(not record_id for record_id in record_ids):
            raise ValueError(f"Prepared row {uid} has a record without an ID.")
        if len(record_ids) != len(set(record_ids)):
            raise ValueError(f"Prepared row {uid} has duplicate record IDs.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def hotpotqa(split: str, start: int, limit: int) -> list[dict[str, Any]]:
    from datasets import load_dataset

    dataset = load_dataset("hotpotqa/hotpot_qa", "distractor", split=split)
    selected = dataset.select(range(start, min(len(dataset), start + limit))) if limit else dataset.select(range(start, len(dataset)))
    rows = []
    for example in selected:
        context = example["context"]
        records = []
        for index, title in enumerate(context["title"]):
            records.append({
                "record_id": f"paragraph_{index}",
                "text": json.dumps({
                    "title": title,
                    "sentences": context["sentences"][index],
                }, ensure_ascii=False),
                "metadata": {"title": title, "paragraph_index": index},
            })
        rows.append({
            "uid": str(example["id"]),
            "benchmark": "hotpotqa",
            "task": (
                "Answer the question using only the supplied Wikipedia "
                "paragraphs. Return only the concise answer.\n\nQuestion: "
                + str(example["question"])
            ),
            "golden_answer": str(example["answer"]),
            "question_type": str(example.get("type", "multi_hop")),
            "source_description": (
                "Titled Wikipedia paragraphs. Relevant evidence may span "
                "multiple independent records and distractors are present."
            ),
            "records": records,
        })
    return rows


def lamp(
    task_number: int,
    questions_path: Path,
    outputs_path: Path,
    start: int,
    limit: int,
) -> list[dict[str, Any]]:
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    outputs = json.loads(outputs_path.read_text(encoding="utf-8"))
    golds = {str(item["id"]): str(item["output"]) for item in outputs["golds"]}
    questions = questions[start : start + limit if limit else None]
    rows = []
    for example in questions:
        records = []
        for profile_index, item in enumerate(example.get("profile", [])):
            item_id = str(item.get("id", profile_index))
            content = {key: value for key, value in item.items() if key != "id"}
            records.append({
                "record_id": f"profile_{item_id}",
                "text": json.dumps(content, ensure_ascii=False, sort_keys=True),
                "metadata": {
                    "profile_index": profile_index,
                    "profile_item_id": item_id,
                },
            })
        uid = str(example["id"])
        rows.append({
            "uid": uid,
            "benchmark": f"lamp{task_number}",
            "task": str(example["input"]),
            "golden_answer": golds[uid],
            "question_type": f"personalization_lamp_{task_number}",
            "source_description": (
                "Independent historical user-profile items. Select useful "
                "preferences or demonstrations for the current request."
            ),
            "records": records,
        })
    return rows


def finqa(path: Path, start: int, limit: int) -> list[dict[str, Any]]:
    examples = json.loads(path.read_text(encoding="utf-8"))
    examples = examples[start : start + limit if limit else None]
    rows = []
    for index, example in enumerate(examples, start=start):
        records = []
        for row_index, table_row in enumerate(example.get("table", [])):
            if not isinstance(table_row, list):
                continue
            label = str(table_row[0]) if table_row else ""
            for column_index, value in enumerate(table_row):
                records.append({
                    "record_id": f"table_{row_index}_{column_index}",
                    "text": json.dumps({
                        "record_type": "table_cell",
                        "row_label": label,
                        "row_index": row_index,
                        "column_index": column_index,
                        "value": value,
                    }, ensure_ascii=False),
                    "metadata": {
                        "record_type": "table_cell",
                        "row_label": label,
                        "row_index": row_index,
                        "column_index": column_index,
                    },
                })
        for section in ("pre_text", "post_text"):
            for paragraph_index, text in enumerate(example.get(section, [])):
                records.append({
                    "record_id": f"{section}_{paragraph_index}",
                    "text": str(text),
                    "metadata": {
                        "record_type": "text",
                        "section": section,
                        "paragraph_index": paragraph_index,
                    },
                })
        qa = example["qa"]
        rows.append({
            "uid": str(example.get("id", index)),
            "benchmark": "finqa",
            "task": (
                "Answer the financial question from the supplied table and "
                "text records. Preserve the requested unit and return only "
                "the answer.\n\nQuestion: " + str(qa["question"])
            ),
            "golden_answer": str(qa["answer"]),
            "question_type": "numerical_reasoning",
            "source_description": (
                "Financial report table-cell and prose records. Exact "
                "arithmetic may be required after selecting operands."
            ),
            "records": records,
        })
    return rows


def tatqa(path: Path, start: int, limit: int) -> list[dict[str, Any]]:
    documents = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    skipped = 0
    for document_index, document in enumerate(documents):
        records = []
        table = document.get("table", {}).get("table", [])
        for row_index, table_row in enumerate(table):
            if not isinstance(table_row, list):
                continue
            label = next((str(value) for value in table_row if str(value)), "")
            for column_index, value in enumerate(table_row):
                if not str(value).strip():
                    continue
                records.append({
                    "record_id": f"table_{row_index}_{column_index}",
                    "text": json.dumps({
                        "record_type": "table_cell",
                        "row_label": label,
                        "row_index": row_index,
                        "column_index": column_index,
                        "row_context": table_row,
                        "value": value,
                    }, ensure_ascii=False),
                    "metadata": {
                        "record_type": "table_cell",
                        "row_label": label,
                        "row_index": row_index,
                        "column_index": column_index,
                    },
                })
        for paragraph in document.get("paragraphs", []):
            if isinstance(paragraph, Mapping):
                records.append({
                    "record_id": f"paragraph_{paragraph.get('order')}",
                    "text": str(paragraph.get("text", "")),
                    "metadata": {
                        "record_type": "paragraph",
                        "order": paragraph.get("order"),
                    },
                })
        for question in document.get("questions", []):
            if skipped < start:
                skipped += 1
                continue
            if limit and len(rows) >= limit:
                return rows
            answer = question.get("answer", "")
            if isinstance(answer, list):
                answer = "; ".join(str(item) for item in answer)
            scale = str(question.get("scale", "")).strip()
            if scale == "percent":
                answer = f"{answer}%"
            elif scale:
                answer = f"{answer} {scale}"
            rows.append({
                "uid": str(question["uid"]),
                "benchmark": "tatqa",
                "task": (
                    "Answer the question using the supplied table and "
                    "paragraph records. Perform required arithmetic and "
                    "return only the concise answer.\n\nQuestion: "
                    + str(question["question"])
                ),
                "golden_answer": str(answer),
                "question_type": str(question.get("answer_type", "hybrid_qa")),
                "source_description": (
                    "One hybrid financial document represented by generic "
                    "table cells and paragraph records."
                ),
                "records": records,
                "metadata": {"document_index": document_index},
            })
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "benchmark",
        choices=(
            "hotpotqa",
            "lamp",
            "finqa",
            "tatqa",
            "crag",
            "loghub",
            "sweqa",
            "discoverybench",
            "hitab",
            "databench",
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--questions", type=Path)
    parser.add_argument("--outputs", type=Path)
    parser.add_argument(
        "--lamp-task",
        type=int,
        choices=(1, 2, 3, 4, 5, 6, 7),
        default=3,
    )
    parser.add_argument("--root", type=Path)

    # CRAG normalization. Block mode retains page provenance without injecting
    # repeated titles into record text; page mode is available as an ablation.
    parser.add_argument(
        "--crag-granularity",
        choices=("block", "page"),
        default="block",
    )
    parser.add_argument("--crag-max-chars", type=int, default=1800)
    parser.add_argument("--crag-max-blocks-per-page", type=int, default=0)

    # Loghub-derived temporal task generation.
    parser.add_argument("--systems", default="")
    parser.add_argument(
        "--loghub-task-families",
        default="rolling_max,longest_gap",
    )
    parser.add_argument("--loghub-windows", default="5,15,30,60")

    # Repository-QA preparation.
    parser.add_argument("--benchmark-file", type=Path)
    parser.add_argument("--repo-root", type=Path)
    parser.add_argument("--repo-name", default="repository")
    parser.add_argument("--max-files", type=int, default=0)
    parser.add_argument("--max-file-bytes", type=int, default=500_000)

    # DiscoveryBench uses its native split directory names.
    parser.add_argument("--discovery-split", default="synth/test")
    parser.add_argument("--tables-root", type=Path)
    parser.add_argument(
        "--databench-variant",
        choices=("full", "lite"),
        default="full",
    )
    return parser.parse_args()


def comma_values(value: str) -> list[str]:
    return list(dict.fromkeys(
        item.strip() for item in value.split(",") if item.strip()
    ))


def main() -> None:
    args = parse_args()
    if args.benchmark == "hotpotqa":
        rows = hotpotqa(args.split, args.start, args.limit)
    elif args.benchmark == "lamp":
        if not args.questions or not args.outputs:
            raise ValueError("LaMP requires --questions and --outputs.")
        rows = lamp(
            args.lamp_task,
            args.questions,
            args.outputs,
            args.start,
            args.limit,
        )
    elif args.benchmark == "finqa":
        if not args.dataset:
            raise ValueError("FinQA requires --dataset.")
        rows = finqa(args.dataset, args.start, args.limit)
    elif args.benchmark == "tatqa":
        if not args.dataset:
            raise ValueError("TAT-QA requires --dataset.")
        rows = tatqa(args.dataset, args.start, args.limit)
    elif args.benchmark == "crag":
        if not args.dataset:
            raise ValueError(
                "CRAG requires --dataset pointing to JSONL or JSONL.BZ2."
            )
        rows = extended_adapters.crag(
            args.dataset,
            start=args.start,
            limit=args.limit,
            granularity=args.crag_granularity,
            max_chars=args.crag_max_chars,
            max_blocks_per_page=args.crag_max_blocks_per_page,
        )
    elif args.benchmark == "loghub":
        if not args.root:
            raise ValueError(
                "Loghub requires --root containing system directories."
            )
        families = comma_values(args.loghub_task_families)
        unknown = set(families) - {"rolling_max", "longest_gap"}
        if unknown:
            raise ValueError(f"Unknown Loghub task families: {sorted(unknown)}")
        windows = [int(value) for value in comma_values(args.loghub_windows)]
        if any(value <= 0 for value in windows):
            raise ValueError("Loghub windows must be positive integers.")
        rows = extended_adapters.loghub(
            args.root,
            systems=comma_values(args.systems),
            task_families=families,
            windows=windows,
            start=args.start,
            limit=args.limit,
        )
    elif args.benchmark == "sweqa":
        if not args.benchmark_file or not args.repo_root:
            raise ValueError("SWE-QA requires --benchmark-file and --repo-root.")
        rows = extended_adapters.sweqa(
            args.benchmark_file,
            args.repo_root,
            repo_name=args.repo_name,
            start=args.start,
            limit=args.limit,
            max_files=args.max_files,
            max_file_bytes=args.max_file_bytes,
        )
    elif args.benchmark == "discoverybench":
        if not args.root:
            raise ValueError("DiscoveryBench requires --root.")
        rows = extended_adapters.discoverybench(
            args.root,
            split=args.discovery_split,
            start=args.start,
            limit=args.limit,
        )
    elif args.benchmark == "hitab":
        if not args.dataset or not args.tables_root:
            raise ValueError("HiTab requires --dataset and --tables-root.")
        rows = extended_adapters.hitab(
            args.dataset,
            args.tables_root,
            start=args.start,
            limit=args.limit,
        )
    else:
        if not args.root:
            raise ValueError("DataBench requires --root.")
        rows = extended_adapters.databench(
            args.root,
            variant=args.databench_variant,
            start=args.start,
            limit=args.limit,
        )
    write_jsonl(rows, args.output)
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
