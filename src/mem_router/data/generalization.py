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

"""Build a sealed, zero-shot, three-benchmark generalization suite.

The suite contains an equal number of examples from WikiTableQuestions,
2WikiMultiHopQA, and TAT-QA.  It is deliberately evaluation-only: no output
from this script is suitable for SFT, GRPO, checkpoint selection, or prompt
tuning.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from mem_router.data.io import atomic_json, atomic_jsonl
from mem_router.training.grpo_dataset import atomic_parquet, row_for_example


BENCHMARKS = ("wikitablequestions", "2wikimultihopqa", "tatqa")


def stable(seed: int, salt: str, value: str) -> int:
    digest = hashlib.sha256(f"{seed}:{salt}:{value}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalized_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value)).casefold()
    return re.sub(r"\s+", " ", text).strip()


def text_hash(value: Any) -> str:
    return hashlib.sha256(normalized_text(value).encode()).hexdigest()


def require_reference(value: Any, *, benchmark: str, uid: str) -> str:
    """Reject unlabeled rows before they can enter selection or evaluation."""
    if value is None:
        raise ValueError(f"{benchmark} {uid} has a null reference answer")
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if not value or not any(str(item).strip() for item in value):
            raise ValueError(f"{benchmark} {uid} has an empty reference answer")
        return str(value)
    result = str(value).strip()
    if not result:
        raise ValueError(f"{benchmark} {uid} has an empty reference answer")
    return result


def deduplicated_headers(values: Sequence[Any]) -> list[str]:
    result: list[str] = []
    counts: Counter[str] = Counter()
    for index, raw in enumerate(values):
        base = str(raw).strip() or f"column_{index}"
        counts[base] += 1
        result.append(base if counts[base] == 1 else f"{base}_{counts[base]}")
    return result


def table_records(
    rows: Sequence[Sequence[Any]], *, table_id: str
) -> list[dict[str, Any]]:
    if not rows:
        raise ValueError(f"table {table_id} is empty")
    width = max(len(row) for row in rows)
    headers = deduplicated_headers([
        *(str(value) for value in rows[0]),
        *(f"column_{index}" for index in range(len(rows[0]), width)),
    ])[:width]
    records: list[dict[str, Any]] = []
    for row_index, raw_row in enumerate(rows[1:], start=1):
        values = list(raw_row) + [""] * (width - len(raw_row))
        content = {
            "record_type": "table_row",
            "table_id": table_id,
            "row_index": row_index,
            **{headers[index]: values[index] for index in range(width)},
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
    if not records:
        raise ValueError(f"table {table_id} has no data rows")
    return records


def read_wtq_table(path: Path) -> list[list[str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        sample = handle.read(8192)
        handle.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",\t")
        except csv.Error:
            dialect = csv.excel_tab if path.suffix.casefold() == ".tsv" else csv.excel
        return [list(row) for row in csv.reader(handle, dialect)]


def wikitablequestions(root: Path) -> list[dict[str, Any]]:
    questions = root / "data" / "pristine-unseen-tables.tsv"
    if not questions.is_file():
        raise FileNotFoundError(questions)
    table_cache: dict[str, list[dict[str, Any]]] = {}
    candidates: list[dict[str, Any]] = []
    with questions.open(encoding="utf-8", newline="") as handle:
        for source_index, raw in enumerate(csv.DictReader(handle, delimiter="\t")):
            table_id = str(raw["context"])
            if table_id not in table_cache:
                table_cache[table_id] = table_records(
                    read_wtq_table(root / table_id), table_id=table_id
                )
            answers = [item.strip() for item in str(raw["targetValue"]).split("|")]
            answers = [item for item in answers if item]
            require_reference(
                answers,
                benchmark="wikitablequestions",
                uid=str(raw["id"]),
            )
            reference = answers[0] if len(answers) == 1 else json.dumps(
                answers, ensure_ascii=False
            )
            candidates.append({
                "uid": f"wikitablequestions:{raw['id']}",
                "benchmark": "wikitablequestions",
                "task": (
                    "Answer the question using the complete supplied Wikipedia "
                    "table. Return only the concise answer; when multiple values "
                    "are required, return them as a JSON list.\n\nQuestion: "
                    + str(raw["utterance"])
                ),
                "golden_answer": reference,
                "question_type": "semi_structured_table_qa",
                "source_description": (
                    "One complete semi-structured Wikipedia table represented "
                    "as independent rows with the original column names."
                ),
                "source_schema": {
                    "representation": "flat table rows",
                    "description": (
                        "Each JSON row contains record_type, table_id, row_index, "
                        "and one field per original table column."
                    ),
                    "relationships": [
                        "All records with the same table_id belong to one table."
                    ],
                },
                "records": table_cache[table_id],
                "metadata": {
                    "official_split": "pristine-unseen-tables",
                    "source_index": source_index,
                    "source_group": table_id,
                    "table_id": table_id,
                    "native_answers": answers,
                    "official_evaluator": "WikiTableQuestions evaluator.py v1.0.2",
                },
            })
    return candidates


def parse_json_field(value: Any, *, field: str, uid: str) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{uid} has invalid JSON in {field}") from exc
    return value


def twowiki(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_parquet(path)
    candidates: list[dict[str, Any]] = []
    for source_index, raw in frame.iterrows():
        source_uid = str(raw["_id"])
        answer = require_reference(
            raw.get("answer"),
            benchmark="2wikimultihopqa",
            uid=source_uid,
        )
        context = parse_json_field(raw["context"], field="context", uid=source_uid)
        support = parse_json_field(
            raw.get("supporting_facts", []), field="supporting_facts", uid=source_uid
        )
        records: list[dict[str, Any]] = []
        title_to_id: dict[str, str] = {}
        for paragraph_index, item in enumerate(context):
            if not isinstance(item, Sequence) or len(item) != 2:
                raise ValueError(f"{source_uid} has malformed context item")
            title, sentences = str(item[0]), list(item[1])
            record_id = f"paragraph_{paragraph_index}"
            title_to_id[title] = record_id
            records.append({
                "record_id": record_id,
                "text": json.dumps(
                    {"title": title, "sentences": sentences}, ensure_ascii=False
                ),
                "metadata": {
                    "record_type": "wikipedia_paragraph",
                    "title": title,
                    "paragraph_index": paragraph_index,
                },
            })
        supporting_ids = sorted({
            title_to_id[str(item[0])]
            for item in support
            if isinstance(item, Sequence)
            and len(item) >= 1
            and str(item[0]) in title_to_id
        })
        candidates.append({
            "uid": f"2wikimultihopqa:{source_uid}",
            "benchmark": "2wikimultihopqa",
            "task": (
                "Answer the question using only the supplied Wikipedia "
                "paragraphs. Relevant evidence may require multiple reasoning "
                "steps. Return only the concise answer.\n\nQuestion: "
                + str(raw["question"])
            ),
            "golden_answer": answer,
            "question_type": str(raw.get("type", "multi_hop")),
            "source_description": (
                "Titled Wikipedia paragraphs in the official distractor "
                "setting. Relevant evidence may span multiple records."
            ),
            "source_schema": {
                "representation": "titled Wikipedia paragraphs",
                "description": (
                    "Each record contains one title and its ordered sentences."
                ),
            },
            "records": records,
            "metadata": {
                "official_split": path.stem,
                "source_index": int(source_index),
                "source_group": source_uid,
                "supporting_record_ids": supporting_ids,
                "official_evaluator": "2WikiMultiHopQA answer EM/F1",
            },
        })
    return candidates


def tatqa(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    documents = json.loads(path.read_text(encoding="utf-8"))
    candidates: list[dict[str, Any]] = []
    for document_index, document in enumerate(documents):
        table = document.get("table", {})
        table_id = str(table.get("uid", f"document_{document_index}"))
        raw_table = table.get("table", [])
        records = table_records(raw_table, table_id=table_id)
        paragraph_ids: dict[str, str] = {}
        for paragraph_index, paragraph in enumerate(document.get("paragraphs", [])):
            order = str(paragraph.get("order", paragraph_index))
            record_id = f"paragraph_{paragraph_index}"
            paragraph_ids[order] = record_id
            records.append({
                "record_id": record_id,
                "text": str(paragraph.get("text", "")),
                "metadata": {
                    "record_type": "paragraph",
                    "table_id": table_id,
                    "order": paragraph.get("order", paragraph_index),
                },
            })
        for question in document.get("questions", []):
            answers = question.get("answer", "")
            answer_values = answers if isinstance(answers, list) else [answers]
            answer_values = [str(value) for value in answer_values]
            require_reference(
                answer_values,
                benchmark="tatqa",
                uid=str(question["uid"]),
            )
            scale = str(question.get("scale", "")).strip()
            if len(answer_values) == 1:
                reference = answer_values[0]
                if scale == "percent" and not reference.endswith("%"):
                    reference += "%"
                elif scale:
                    reference += f" {scale}"
            else:
                reference = json.dumps(answer_values, ensure_ascii=False)
                if scale:
                    reference += f" ({scale})"
            relevant = {
                paragraph_ids[str(value)]
                for value in question.get("rel_paragraphs", [])
                if str(value) in paragraph_ids
            }
            candidates.append({
                "uid": f"tatqa:{question['uid']}",
                "benchmark": "tatqa",
                "task": (
                    "Answer the question using the complete supplied financial "
                    "table and paragraphs. Perform any required arithmetic, "
                    "preserve the requested scale, and return only the concise "
                    "answer.\n\nQuestion: " + str(question["question"])
                ),
                "golden_answer": reference,
                "question_type": (
                    f"{question.get('answer_type', 'hybrid_qa')}:"
                    f"{question.get('answer_from', 'unknown')}"
                ),
                "source_description": (
                    "One hybrid financial-report context containing a complete "
                    "table and its associated paragraphs."
                ),
                "source_schema": {
                    "representation": "financial table rows and paragraphs",
                    "description": (
                        "Table records expose original columns; paragraph "
                        "records preserve their document order."
                    ),
                    "relationships": [
                        "All records with the same table_id belong to one report context."
                    ],
                },
                "records": records,
                "metadata": {
                    "official_split": "test_gold",
                    "source_index": len(candidates),
                    "source_group": table_id,
                    "document_index": document_index,
                    "table_id": table_id,
                    "answer_type": question.get("answer_type"),
                    "answer_from": question.get("answer_from"),
                    "scale": scale,
                    "supporting_record_ids": sorted(relevant),
                    "official_evaluator": "TAT-QA official EM/F1",
                },
            })
    return candidates


def record_titles(record: Mapping[str, Any]) -> set[str]:
    result = set()
    metadata = record.get("metadata", {})
    if isinstance(metadata, Mapping):
        for key in ("title", "page_title", "page_name"):
            value = normalized_text(metadata.get(key, ""))
            if value:
                result.add(value)
    try:
        value = json.loads(str(record.get("text", "")))
    except json.JSONDecodeError:
        value = None
    if isinstance(value, Mapping):
        for key in ("title", "page_title", "page_name"):
            title = normalized_text(value.get(key, ""))
            if title:
                result.add(title)
    return result


def row_fingerprints(row: Mapping[str, Any]) -> tuple[set[str], set[str], str]:
    titles: set[str] = set()
    record_hashes: set[str] = set()
    bundle_parts: list[str] = []
    for record in row.get("records", []) or []:
        if not isinstance(record, Mapping):
            continue
        titles.update(record_titles(record))
        text = normalized_text(record.get("text", ""))
        if text:
            bundle_parts.append(text)
            if len(text) >= 80:
                record_hashes.add(text_hash(text))
    bundle = text_hash("\n".join(sorted(bundle_parts)))
    return titles, record_hashes, bundle


def reference_fingerprints(paths: Iterable[Path]) -> dict[str, Any]:
    titles: set[str] = set()
    record_hashes: set[str] = set()
    bundles: set[str] = set()
    question_hashes: set[str] = set()
    rows = 0
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                raw = json.loads(line)
                if not isinstance(raw, Mapping):
                    raise ValueError(f"{path}:{line_number} is not an object")
                row_titles, row_hashes, bundle = row_fingerprints(raw)
                titles.update(row_titles)
                record_hashes.update(row_hashes)
                bundles.add(bundle)
                question_hashes.add(text_hash(raw.get("task", raw.get("question", ""))))
                rows += 1
    return {
        "rows": rows,
        "titles": titles,
        "record_hashes": record_hashes,
        "bundles": bundles,
        "question_hashes": question_hashes,
    }


def overlap_reason(row: Mapping[str, Any], references: Mapping[str, Any]) -> str | None:
    titles, hashes, bundle = row_fingerprints(row)
    if text_hash(row["task"]) in references["question_hashes"]:
        return "question"
    if bundle in references["bundles"]:
        return "source_bundle"
    if hashes & references["record_hashes"]:
        return "source_record"
    # Article-title exclusion is meaningful for the text multi-hop transfer.
    # It would be too coarse for unrelated table/file benchmarks.
    if row["benchmark"] == "2wikimultihopqa" and titles & references["titles"]:
        return "wikipedia_title"
    return None


def select_diverse(
    rows: list[dict[str, Any]], *, limit: int, seed: int, benchmark: str
) -> list[dict[str, Any]]:
    ordered = sorted(
        rows,
        key=lambda row: stable(seed, f"zero-shot:{benchmark}", str(row["uid"])),
    )
    selected: list[dict[str, Any]] = []
    groups: set[str] = set()
    deferred: list[dict[str, Any]] = []
    for row in ordered:
        group = str(row.get("metadata", {}).get("source_group", row["uid"]))
        if group in groups:
            deferred.append(row)
            continue
        groups.add(group)
        selected.append(row)
        if len(selected) == limit:
            return selected
    selected.extend(deferred[: max(0, limit - len(selected))])
    if len(selected) != limit:
        raise ValueError(f"{benchmark} has only {len(selected)} eligible rows")
    return selected


def distribution(rows: Iterable[Mapping[str, Any]], key: str) -> dict[str, int]:
    return dict(sorted(Counter(str(row.get(key, "unknown")) for row in rows).items()))


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    pools = {
        "wikitablequestions": wikitablequestions(args.wikitablequestions_root),
        "2wikimultihopqa": twowiki(args.twowiki_parquet),
        "tatqa": tatqa(args.tatqa_json),
    }
    references = reference_fingerprints(args.reference_manifest)
    filtered: dict[str, list[dict[str, Any]]] = defaultdict(list)
    overlap_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for benchmark, rows in pools.items():
        for row in rows:
            reason = overlap_reason(row, references) if references["rows"] else None
            if reason:
                overlap_counts[benchmark][reason] += 1
            else:
                filtered[benchmark].append(row)

    selected_by_benchmark = {
        benchmark: select_diverse(
            filtered[benchmark],
            limit=args.per_benchmark,
            seed=args.seed,
            benchmark=benchmark,
        )
        for benchmark in BENCHMARKS
    }
    selected = [
        row for benchmark in BENCHMARKS for row in selected_by_benchmark[benchmark]
    ]
    selected.sort(key=lambda row: stable(args.seed, "zero-shot:combined", row["uid"]))
    if len({row["uid"] for row in selected}) != len(selected):
        raise ValueError("selected suite contains duplicate UIDs")
    empty_references = [
        str(row["uid"])
        for row in selected
        if not str(row.get("golden_answer", "")).strip()
    ]
    if empty_references:
        raise ValueError(
            "selected suite contains empty references: "
            + ", ".join(empty_references[:5])
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    questions = args.output_dir / "zero_shot_300.questions.jsonl"
    labels = args.output_dir / "zero_shot_300.labels.private.jsonl"
    parquet = args.output_dir / "grpo" / "test.parquet"
    atomic_jsonl(selected, questions)
    atomic_jsonl([
        {
            "uid": row["uid"],
            "benchmark": row["benchmark"],
            "golden_answer": row["golden_answer"],
            "question_type": row["question_type"],
            "metadata": row.get("metadata", {}),
        }
        for row in selected
    ], labels)
    atomic_parquet([
        row_for_example(row, split="test", index=index)
        for index, row in enumerate(selected)
    ], parquet)

    per_benchmark = {}
    for benchmark in BENCHMARKS:
        rows = selected_by_benchmark[benchmark]
        per_benchmark[benchmark] = {
            "source_rows": len(pools[benchmark]),
            "excluded_for_overlap": sum(overlap_counts[benchmark].values()),
            "overlap_reasons": dict(sorted(overlap_counts[benchmark].items())),
            "eligible_rows": len(filtered[benchmark]),
            "selected_rows": len(rows),
            "unique_source_groups": len({
                str(row.get("metadata", {}).get("source_group", row["uid"]))
                for row in rows
            }),
            "question_types": distribution(rows, "question_type"),
        }
    summary = {
        "schema_version": 2,
        "method": "sealed_zero_shot_cross_benchmark_generalization_v2_labeled",
        "evaluation_only": True,
        "checkpoint_selection_allowed": False,
        "seed": args.seed,
        "per_benchmark_target": args.per_benchmark,
        "rows": len(selected),
        "label_audit": {
            "empty_references": len(empty_references),
            "nonempty_references": len(selected),
            "hard_rejection_enabled": True,
        },
        "benchmarks": {name: len(selected_by_benchmark[name]) for name in BENCHMARKS},
        "selection": (
            "stable random sampling with at most one question per source group "
            "until the requested quota is reached"
        ),
        "official_splits": {
            "wikitablequestions": "pristine-unseen-tables",
            "2wikimultihopqa": args.twowiki_parquet.stem,
            "tatqa": "test_gold",
        },
        "primary_metric": "Gemini 3.5 Flash strict LLM-judge accuracy",
        "secondary_metrics": "normalized exact match and token F1",
        "reference_overlap_audit": {
            "reference_manifests": [str(path.resolve()) for path in args.reference_manifest],
            "reference_rows": references["rows"],
            "rule": (
                "exclude normalized question, exact source bundle, exact long "
                "source record, and for 2Wiki any Wikipedia-title overlap"
            ),
        },
        "per_benchmark": per_benchmark,
        "paths": {
            "questions": str(questions.resolve()),
            "private_labels": str(labels.resolve()),
            "test_parquet": str(parquet.resolve()),
        },
        "sha256": {
            "questions": sha256(questions),
            "private_labels": sha256(labels),
            "test_parquet": sha256(parquet),
        },
        "policy": (
            "Do not use this suite for training, prompt revision, reward design, "
            "or checkpoint selection. Compare already frozen policies only."
        ),
    }
    atomic_json(summary, args.output_dir / "summary.json")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--wikitablequestions-root",
        type=Path,
        default=Path("data/raw/WikiTableQuestions"),
    )
    parser.add_argument(
        "--twowiki-parquet",
        type=Path,
        default=Path("data/raw/2WikiMultiHopQA/dev.parquet"),
    )
    parser.add_argument(
        "--tatqa-json",
        type=Path,
        default=Path("data/raw/TAT-QA/dataset_raw/tatqa_dataset_test_gold.json"),
    )
    parser.add_argument("--reference-manifest", type=Path, action="append", default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--per-benchmark", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260821)
    args = parser.parse_args()
    if args.per_benchmark <= 0:
        parser.error("--per-benchmark must be positive")
    return args


def main() -> int:
    summary = prepare(parse_args())
    print(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
