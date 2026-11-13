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

"""Adapters for retrieval, logs, repositories, and data-analysis benchmarks."""

from __future__ import annotations

import ast
import bz2
import csv
import json
import math
import re
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup, Tag


TEXT_SUFFIXES = {
    ".c",
    ".cc",
    ".cfg",
    ".conf",
    ".cpp",
    ".css",
    ".csv",
    ".go",
    ".h",
    ".hpp",
    ".html",
    ".ini",
    ".java",
    ".js",
    ".json",
    ".jsonl",
    ".log",
    ".md",
    ".py",
    ".rst",
    ".sh",
    ".sql",
    ".toml",
    ".ts",
    ".tsx",
    ".txt",
    ".xml",
    ".yaml",
    ".yml",
}
CRAG_BLOCK_TAGS = ("p", "li", "tr", "pre", "blockquote")


def file_reference(path: Path, *, root: Path, record_id: str) -> dict[str, Any]:
    """Create a portable-on-generation file reference without duplicating text."""
    path = path.resolve()
    return {
        "record_id": record_id,
        "text": "",
        "metadata": {
            "absolute_path": str(path),
            "relative_path": str(path.relative_to(root.resolve())),
            "suffix": path.suffix,
            "size_bytes": path.stat().st_size,
            "load_text_from_path": path.suffix.casefold() in TEXT_SUFFIXES,
        },
    }


def _normalize_space(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def _split_text(value: str, max_chars: int) -> list[str]:
    value = value.strip()
    if not value:
        return []
    if len(value) <= max_chars:
        return [value]
    pieces = []
    remaining = value
    while remaining:
        if len(remaining) <= max_chars:
            pieces.append(remaining.strip())
            break
        boundary = max(
            remaining.rfind(". ", 0, max_chars),
            remaining.rfind("; ", 0, max_chars),
            remaining.rfind(" ", 0, max_chars),
        )
        if boundary < max_chars // 3:
            boundary = max_chars
        else:
            boundary += 1
        pieces.append(remaining[:boundary].strip())
        remaining = remaining[boundary:].strip()
    return [piece for piece in pieces if piece]


def _html_blocks(html_source: str, max_chars: int) -> list[str]:
    soup = BeautifulSoup(html_source or "", "lxml")
    for tag in soup([
        "script",
        "style",
        "noscript",
        "template",
        "svg",
        "canvas",
        "nav",
        "header",
        "footer",
        "aside",
        "form",
    ]):
        tag.decompose()
    blocks = []
    previous = ""
    for tag in soup.find_all(CRAG_BLOCK_TAGS):
        if any(
            isinstance(parent, Tag) and parent.name in CRAG_BLOCK_TAGS
            for parent in tag.parents
        ):
            continue
        if tag.name == "tr":
            cells = [
                _normalize_space(cell.get_text(" ", strip=True))
                for cell in tag.find_all(["th", "td"], recursive=False)
            ]
            text = " | ".join(cell for cell in cells if cell)
        else:
            text = _normalize_space(tag.get_text(" ", strip=True))
        if not text or text == previous:
            continue
        previous = text
        blocks.extend(_split_text(text, max_chars))
    if blocks:
        return blocks
    return _split_text(_normalize_space(soup.get_text(" ", strip=True)), max_chars)


def _crag_records(
    example: Mapping[str, Any],
    *,
    granularity: str,
    max_chars: int,
    max_blocks_per_page: int,
) -> list[dict[str, Any]]:
    records = []
    search_results = example.get("search_results", [])
    if not isinstance(search_results, list):
        return records
    for rank, raw_page in enumerate(search_results):
        if not isinstance(raw_page, Mapping):
            continue
        common = {
            "search_rank": rank,
            "page_name": str(raw_page.get("page_name", "")),
            "page_url": str(raw_page.get("page_url", "")),
            "page_last_modified": str(raw_page.get("page_last_modified", "")),
        }
        snippet = _normalize_space(
            BeautifulSoup(
                str(raw_page.get("page_snippet", "")), "lxml"
            ).get_text(" ", strip=True)
        )
        if snippet:
            records.append({
                "record_id": f"page_{rank:03d}_snippet",
                "text": snippet,
                "metadata": {"source": "search_snippet", **common},
            })
        page_html = str(raw_page.get("page_result", ""))
        if granularity == "page":
            page_text = _normalize_space(
                BeautifulSoup(page_html, "lxml").get_text(" ", strip=True)
            )
            if page_text:
                records.append({
                    "record_id": f"page_{rank:03d}",
                    "text": page_text,
                    "metadata": {"source": "web_page", **common},
                })
            continue
        blocks = _html_blocks(page_html, max_chars)
        if max_blocks_per_page > 0:
            blocks = blocks[:max_blocks_per_page]
        for block_index, block in enumerate(blocks):
            records.append({
                "record_id": f"page_{rank:03d}_block_{block_index:04d}",
                "text": block,
                "metadata": {
                    "source": "web_page_block",
                    "block_index": block_index,
                    **common,
                },
            })
    return records


def crag(
    path: Path,
    *,
    start: int,
    limit: int,
    granularity: str,
    max_chars: int,
    max_blocks_per_page: int,
) -> list[dict[str, Any]]:
    opener = bz2.open if path.suffix == ".bz2" else open
    rows = []
    with opener(path, "rt", encoding="utf-8") as handle:
        for source_index, line in enumerate(handle):
            if source_index < start or not line.strip():
                continue
            if limit and len(rows) >= limit:
                break
            example = json.loads(line)
            records = _crag_records(
                example,
                granularity=granularity,
                max_chars=max_chars,
                max_blocks_per_page=max_blocks_per_page,
            )
            if not records:
                continue
            rows.append({
                "uid": str(example.get("interaction_id", source_index)),
                "benchmark": "crag",
                "task": (
                    "Answer the question using only the supplied offline web "
                    "search results. Return a concise answer. If the evidence "
                    "does not contain the answer, say that it is unavailable."
                    "\n\nQuestion: " + str(example.get("query", ""))
                ),
                "golden_answer": str(example.get("answer", "")),
                "question_type": str(example.get("question_type", "unknown")),
                "source_description": (
                    "Offline web-search snippets and extracted web-page "
                    + ("paragraph-like blocks." if granularity == "block" else "texts.")
                ),
                "records": records,
                "metadata": {
                    "query_time": example.get("query_time"),
                    "domain": example.get("domain"),
                    "static_or_dynamic": example.get("static_or_dynamic"),
                    "alternative_answers": example.get("alternative_answers"),
                    "source_index": source_index,
                    "granularity": granularity,
                },
            })
    return rows


def _parse_loghub_timestamp(row: Mapping[str, str]) -> datetime:
    timestamp = str(row.get("Timestamp", "")).strip()
    if timestamp:
        try:
            return datetime.fromtimestamp(float(timestamp), tz=timezone.utc).replace(
                tzinfo=None
            )
        except ValueError:
            pass

    date = str(row.get("Date", "")).strip()
    day = str(row.get("Day", "")).strip()
    month = str(row.get("Month", "")).strip()
    time_value = str(row.get("Time", "")).strip()
    if re.fullmatch(r"\d{9,}(?:\.\d+)?", time_value):
        return datetime.fromtimestamp(float(time_value), tz=timezone.utc).replace(
            tzinfo=None
        )
    candidates = (
        ("%a %b %d %H:%M:%S %Y", time_value),
        ("%y%m%d %H%M%S", f"{date} {time_value}"),
        ("%Y-%m-%d %H:%M:%S,%f", f"{date} {time_value}"),
        ("%Y-%m-%d %H:%M:%S.%f", f"{date} {time_value}"),
        ("%Y-%m-%d %H:%M:%S", f"{date} {time_value}"),
        ("%m-%d %H:%M:%S.%f", f"{date} {time_value}"),
        ("%Y%m%d-%H:%M:%S:%f", time_value),
        ("%m.%d %H:%M:%S", time_value),
        ("%y/%m/%d %H:%M:%S", f"{date} {time_value}"),
        ("%Y %b %d %H:%M:%S", f"2000 {month or date} {day or date} {time_value}"),
    )
    for pattern, value in candidates:
        try:
            parsed = datetime.strptime(value, pattern)
            if parsed.year == 1900:
                parsed = parsed.replace(year=2000)
            return parsed
        except ValueError:
            continue
    raise ValueError(f"Unsupported Loghub timestamp fields: {dict(row)}")


def _loghub_timestamps(path: Path) -> list[datetime]:
    with path.open(newline="", encoding="utf-8", errors="replace") as handle:
        timestamps = [
            _parse_loghub_timestamp(row)
            for row in csv.DictReader(handle)
        ]
    return sorted(timestamps)


def _maximum_window(timestamps: Sequence[datetime], minutes: int) -> int:
    delta = timedelta(minutes=minutes)
    best = 0
    right = 0
    for left, start in enumerate(timestamps):
        right = max(right, left)
        limit = start + delta
        while right < len(timestamps) and timestamps[right] < limit:
            right += 1
        best = max(best, right - left)
    return best


def _longest_gap_seconds(timestamps: Sequence[datetime]) -> int:
    if len(timestamps) < 2:
        return 0
    return round(max(
        (right - left).total_seconds()
        for left, right in zip(timestamps, timestamps[1:])
    ))


def loghub(
    root: Path,
    *,
    systems: Sequence[str],
    task_families: Sequence[str],
    windows: Sequence[int],
    start: int,
    limit: int,
) -> list[dict[str, Any]]:
    available = {
        path.parent.name: path
        for path in root.glob("*/*_2k.log")
        if path.is_file()
    }
    selected_systems = list(systems) if systems else sorted(available)
    candidates = []
    for system in selected_systems:
        raw_path = available.get(system)
        if raw_path is None:
            raise FileNotFoundError(f"No *_2k.log found for Loghub system {system}")
        structured = raw_path.with_name(
            raw_path.name + "_structured.csv"
        )
        if not structured.is_file():
            raise FileNotFoundError(structured)
        timestamps = _loghub_timestamps(structured)
        source = file_reference(raw_path, root=root, record_id="raw_log")
        common = {
            "benchmark": "loghub_derived",
            "question_type": "temporal_log_analysis",
            "source_description": (
                "One raw, unparsed system-log file. No timestamp parser, "
                "structured event table, or temporal index is supplied."
            ),
            "records": [source],
            "metadata": {
                "system": system,
                "derived_benchmark": True,
                "gold_computed_from": "withheld structured Loghub CSV",
            },
        }
        if "rolling_max" in task_families:
            for minutes in windows:
                candidates.append({
                    "uid": f"{system}_rolling_max_{minutes}m",
                    "task": (
                        f"Using the supplied raw {system} log, find the maximum "
                        f"number of log events in any half-open {minutes}-minute "
                        f"interval [start, start+{minutes} minutes), where start "
                        "must be the timestamp of a logged event. Return only "
                        "the integer count."
                    ),
                    "golden_answer": str(_maximum_window(timestamps, minutes)),
                    **common,
                })
        if "longest_gap" in task_families:
            candidates.append({
                "uid": f"{system}_longest_gap_seconds",
                "task": (
                    f"Using the supplied raw {system} log, sort all events by "
                    "timestamp and find the largest elapsed time between two "
                    "consecutive events. Return only the integer number of "
                    "seconds."
                ),
                "golden_answer": str(_longest_gap_seconds(timestamps)),
                **common,
            })
    candidates = candidates[max(0, start) :]
    return candidates[:limit] if limit else candidates


def sweqa(
    benchmark_file: Path,
    repo_root: Path,
    *,
    repo_name: str,
    start: int,
    limit: int,
    max_files: int,
    max_file_bytes: int,
) -> list[dict[str, Any]]:
    examples = [
        json.loads(line)
        for line in benchmark_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    examples = examples[start : start + limit if limit else None]
    paths = [
        path
        for path in sorted(repo_root.rglob("*"))
        if path.is_file()
        and ".git" not in path.parts
        and path.suffix.casefold() in TEXT_SUFFIXES
        and path.stat().st_size <= max_file_bytes
    ]
    if max_files > 0:
        paths = paths[:max_files]
    if not paths:
        raise FileNotFoundError(f"No readable source files under {repo_root}")
    records = [
        file_reference(path, root=repo_root, record_id=f"file_{index:05d}")
        for index, path in enumerate(paths)
    ]
    rows = []
    for offset, example in enumerate(examples, start=start):
        rows.append({
            "uid": f"{repo_name}_{offset}",
            "benchmark": "swe_qa",
            "task": (
                "Answer the repository question using only the supplied "
                "pinned source files. Give a concise but complete answer and "
                "name important functions or files.\n\nQuestion: "
                + str(example["question"])
            ),
            "golden_answer": str(example["answer"]),
            "question_type": "repository_qa",
            "source_description": (
                "Raw text files from one pinned software repository. Each "
                "record represents one file; no symbol, dependency, import, "
                "or call graph is precomputed."
            ),
            "records": records,
            "metadata": {
                "repository": repo_name,
                "benchmark_file": benchmark_file.name,
                "question_index": offset,
                "file_count": len(records),
            },
        })
    return rows


def _flat_queries(value: Any) -> list[Mapping[str, Any]]:
    if isinstance(value, Mapping):
        if "qid" in value and "question" in value:
            return [value]
        output = []
        for nested in value.values():
            output.extend(_flat_queries(nested))
        return output
    if isinstance(value, list):
        output = []
        for nested in value:
            output.extend(_flat_queries(nested))
        return output
    return []


def _discovery_description(metadata: Mapping[str, Any]) -> str:
    parts = []
    for dataset in metadata.get("datasets", []):
        if not isinstance(dataset, Mapping):
            continue
        item = str(dataset.get("description", "")).strip()
        columns = dataset.get("columns", [])
        if columns:
            item += " Columns: " + "; ".join(
                str(column.get("name", column))
                if isinstance(column, Mapping)
                else str(column)
                for column in columns
            )
        if item:
            parts.append(item)
    return "\n".join(parts) or "One or more raw datasets for hypothesis discovery."


def discoverybench(
    root: Path,
    *,
    split: str,
    start: int,
    limit: int,
) -> list[dict[str, Any]]:
    key_path = root / "eval" / (
        "answer_key_synth.csv"
        if split.startswith("synth/")
        else "answer_key_real.csv"
    )
    with key_path.open(encoding="latin1", newline="") as handle:
        answer_rows = list(csv.DictReader(handle))
    answer_rows = answer_rows[start : start + limit if limit else None]
    rows = []
    for answer_index, answer_row in enumerate(answer_rows, start=start):
        dataset_name = answer_row["dataset"]
        metadata_id = answer_row["metadataid"]
        query_id = str(answer_row["query_id"])
        directory = root / "discoverybench" / split / dataset_name
        metadata_path = directory / f"metadata_{metadata_id}.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        query = next(
            (
                item
                for item in _flat_queries(metadata.get("queries"))
                if str(item.get("qid")) == query_id
            ),
            None,
        )
        if query is None:
            raise ValueError(f"Question {query_id} not found in {metadata_path}")
        records = []
        for record_index, dataset in enumerate(metadata.get("datasets", [])):
            if not isinstance(dataset, Mapping):
                continue
            data_path = directory / str(dataset.get("name", ""))
            if not data_path.is_file():
                raise FileNotFoundError(data_path)
            records.append(file_reference(
                data_path,
                root=directory,
                record_id=f"dataset_{record_index}",
            ))
        rows.append({
            "uid": f"{dataset_name}_m{metadata_id}_q{query_id}",
            "benchmark": "discoverybench",
            "task": (
                "Analyze the supplied datasets and answer the research "
                "question with a concise, data-grounded hypothesis. State "
                "the relationship and quantitative or statistical support "
                "when recoverable.\n\nResearch question: "
                + str(query.get("question", ""))
            ),
            "golden_answer": str(answer_row["gold_hypo"]),
            "question_type": "data_driven_discovery",
            "source_description": _discovery_description(metadata),
            "records": records,
            "metadata": {
                "answer_index": answer_index,
                "dataset": dataset_name,
                "metadata_id": metadata_id,
                "query_id": query_id,
                "difficulty": query.get("difficulty"),
                "official_evaluator": "discovery_eval.py",
            },
        })
    return rows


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


def _hitab_table_index(tables_root: Path) -> dict[str, Path]:
    if not tables_root.is_dir():
        raise FileNotFoundError(tables_root)
    candidates: dict[str, list[Path]] = {}
    for path in tables_root.rglob("*.json"):
        candidates.setdefault(path.stem, []).append(path)
    # Prefer the raw matrix representation to the HMT execution format when
    # an extracted HiTab archive contains both.
    return {
        table_id: sorted(
            paths,
            key=lambda path: (
                "hmt" in {part.casefold() for part in path.parts},
                len(path.parts),
                str(path),
            ),
        )[0]
        for table_id, paths in candidates.items()
    }


def hitab(
    samples_path: Path,
    tables_root: Path,
    *,
    start: int,
    limit: int,
) -> list[dict[str, Any]]:
    """Prepare HiTab question answering examples from its raw release."""
    examples = [
        json.loads(line)
        for line in samples_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    examples = examples[start : start + limit if limit else None]
    table_paths = _hitab_table_index(tables_root)
    table_cache: dict[str, list[dict[str, Any]]] = {}
    rows = []
    for source_index, example in enumerate(examples, start=start):
        table_id = str(example.get("table_id", "")).strip()
        if not table_id:
            raise ValueError(f"HiTab sample {source_index} has no table_id.")
        if table_id not in table_paths:
            raise FileNotFoundError(
                f"No HiTab table {table_id}.json below {tables_root}"
            )
        if table_id not in table_cache:
            table_value = json.loads(
                table_paths[table_id].read_text(encoding="utf-8")
            )
            if not isinstance(table_value, Mapping):
                raise ValueError(
                    f"HiTab table {table_paths[table_id]} is not an object."
                )
            table_cache[table_id] = _hitab_records(
                table_value, table_id=table_id
            )
        answer = _json_safe(example.get("answer", []))
        if not isinstance(answer, list):
            answer = [answer]
        aggregations = [
            str(value)
            for value in example.get("aggregation", [])
            if str(value).strip()
        ]
        rows.append({
            "uid": str(example.get("id", f"hitab_{source_index}")),
            "benchmark": "hitab",
            "task": (
                "Answer the question using the complete supplied hierarchical "
                "table. Respect its merged multi-level row and column headers. "
                "Return only a JSON list of answer values.\n\nQuestion: "
                + str(example.get("question", ""))
            ),
            "golden_answer": json.dumps(answer, ensure_ascii=False),
            "question_type": (
                "hierarchical_table_qa:"
                + ("+".join(aggregations) if aggregations else "unknown")
            ),
            "source_description": (
                "One complete hierarchical table. Data rows contain their "
                "expanded multi-level row headers and each value's expanded "
                "multi-level column headers; a separate record preserves the "
                "native hierarchy and merged-region structure."
            ),
            "source_schema": {
                "representation": "hierarchical table rows",
                "description": (
                    "HiTab row records with row_headers and values; each value "
                    "has column_index, column_headers, and value."
                ),
                "relationships": [
                    "All records with the same table_id belong to one table."
                ],
            },
            "records": table_cache[table_id],
            "metadata": {
                "source_index": source_index,
                "table_id": table_id,
                "table_source": example.get("table_source"),
                "aggregation": aggregations,
                "table_file": str(table_paths[table_id].resolve()),
                "official_evaluator": "HiTab question-answering accuracy",
            },
        })
    return rows


def _read_databench_questions(path: Path) -> list[dict[str, Any]]:
    if path.suffix.casefold() == ".parquet":
        try:
            import pandas as pd
        except ImportError as exc:
            raise RuntimeError(
                "Reading DataBench Parquet requires pandas and pyarrow."
            ) from exc
        return list(pd.read_parquet(path).to_dict(orient="records"))
    if path.suffix.casefold() == ".csv":
        with path.open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))
    raise ValueError(f"Unsupported DataBench QA file: {path}")


def _databench_answer(value: Any) -> Any:
    if not isinstance(value, str):
        return _json_safe(value)
    text = value.strip()
    try:
        return _json_safe(ast.literal_eval(text))
    except (SyntaxError, ValueError):
        return text


def _databench_file_metadata(
    path: Path, *, root: Path, dataset_id: str
) -> dict[str, Any]:
    metadata = file_reference(
        path, root=root, record_id="unused"
    )["metadata"]
    # File-backed synthesis mounts the native table into its isolated runtime.
    # Loading a multi-million-row CSV into every manifest row would defeat the
    # purpose, so tabular files always stay external here.
    metadata["load_text_from_path"] = False
    metadata.update({
        "source_format": path.suffix.casefold().lstrip("."),
        "table_name": dataset_id,
        "dataset": dataset_id,
    })
    if path.suffix.casefold() == ".parquet":
        try:
            import pyarrow.parquet as pq

            parquet = pq.ParquetFile(path)
            metadata["columns"] = parquet.schema_arrow.names
            metadata["row_count"] = parquet.metadata.num_rows
        except (ImportError, OSError, ValueError):
            # The file itself remains usable by the synthesis runtime. Schema
            # inspection is a preparation-time convenience, not a requirement.
            pass
    elif path.suffix.casefold() == ".csv":
        with path.open(encoding="utf-8", errors="replace", newline="") as handle:
            metadata["columns"] = next(csv.reader(handle), [])
    return metadata


def _databench_directories(root: Path) -> list[Path]:
    data_root = root / "data" if (root / "data").is_dir() else root
    if any((data_root / name).is_file() for name in ("qa.parquet", "qa.csv")):
        return [data_root]
    directories = [
        directory
        for directory in sorted(data_root.iterdir())
        if directory.is_dir()
        and any(
            (directory / name).is_file()
            for name in ("qa.parquet", "qa.csv")
        )
    ]
    if not directories:
        raise FileNotFoundError(f"No DataBench qa.parquet files below {root}")
    return directories


def databench(
    root: Path,
    *,
    variant: str,
    start: int,
    limit: int,
) -> list[dict[str, Any]]:
    """Prepare full or lite DataBench from a local Hugging Face checkout."""
    if variant not in {"full", "lite"}:
        raise ValueError("DataBench variant must be 'full' or 'lite'.")
    if not root.is_dir():
        raise FileNotFoundError(root)
    prepared = []
    global_index = 0
    for directory in _databench_directories(root):
        qa_path = next(
            path
            for name in ("qa.parquet", "qa.csv")
            if (path := directory / name).is_file()
        )
        questions = _read_databench_questions(qa_path)
        dataset_id = directory.name
        table_stem = "all" if variant == "full" else "sample"
        table_path = next(
            (
                directory / f"{table_stem}{suffix}"
                for suffix in (".parquet", ".csv")
                if (directory / f"{table_stem}{suffix}").is_file()
            ),
            None,
        )
        if table_path is None:
            raise FileNotFoundError(
                f"No {table_stem}.parquet or {table_stem}.csv below "
                f"{directory}"
            )
        record = {
            "record_id": "table_file",
            "text": "",
            "metadata": _databench_file_metadata(
                table_path, root=root, dataset_id=dataset_id
            ),
        }
        for question_index, question in enumerate(questions):
            position = global_index
            global_index += 1
            if position < max(0, start):
                continue
            if limit and len(prepared) >= limit:
                return prepared
            answer_field = "answer" if variant == "full" else "sample_answer"
            answer = _databench_answer(question.get(answer_field, ""))
            semantic = str(question.get("type", "unknown"))
            prepared.append({
                "uid": f"databench_{variant}_{dataset_id}_{question_index:04d}",
                "benchmark": "databench",
                "task": (
                    "Answer the question by analyzing every row of the complete "
                    "supplied table file. Return only the answer as a JSON "
                    "scalar or JSON list, matching the requested cardinality."
                    "\n\nQuestion: " + str(question.get("question", ""))
                ),
                "golden_answer": json.dumps(answer, ensure_ascii=False),
                "question_type": semantic,
                "source_description": (
                    "One complete file-backed real-world DataBench table. The "
                    "native table may contain noisy values and can require "
                    "exact filtering, grouping, sorting, or aggregation."
                ),
                "source_schema": {
                    "representation": "file-backed tabular dataset",
                    "description": (
                        "A complete native Parquet or CSV table available to "
                        "code synthesis through metadata.runtime_path."
                    ),
                },
                "records": [record],
                "metadata": {
                    "dataset": dataset_id,
                    "variant": variant,
                    "question_index": question_index,
                    "columns_used": _databench_answer(
                        question.get("columns_used", [])
                    ),
                    "column_types": _databench_answer(
                        question.get("column_types", [])
                    ),
                    "qa_file": str(qa_path.resolve()),
                    "official_evaluator": "databench_eval.Evaluator",
                },
            })
    return prepared
