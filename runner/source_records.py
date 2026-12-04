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

"""Load optional file-backed manifest records without changing their semantics."""

from __future__ import annotations

import bz2
import csv
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO


EXPAND_FLAG = "expand_records_from_path"


def _jsonl_rows(handle: TextIO) -> Iterable[Mapping[str, Any]]:
    for line_number, line in enumerate(handle, start=1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, Mapping):
            raise ValueError(f"JSONL row {line_number} is not an object")
        yield value


def file_rows(path: Path) -> Iterable[Mapping[str, Any]]:
    """Stream common tabular/text files as mappings."""
    suffixes = [suffix.casefold() for suffix in path.suffixes]
    compressed = bool(suffixes and suffixes[-1] == ".bz2")
    logical_suffix = suffixes[-2] if compressed and len(suffixes) > 1 else (
        suffixes[-1] if suffixes else ""
    )
    opener = bz2.open if compressed else open
    if logical_suffix in {".jsonl", ".json"}:
        with opener(path, "rt", encoding="utf-8", errors="replace") as handle:
            if logical_suffix == ".jsonl":
                yield from _jsonl_rows(handle)
                return
            value = json.load(handle)
            if isinstance(value, list):
                for row in value:
                    if isinstance(row, Mapping):
                        yield row
                return
            if isinstance(value, Mapping):
                yield value
                return
            raise ValueError(f"{path} does not contain JSON object rows")
    if logical_suffix in {".csv", ".tsv"}:
        with opener(
            path, "rt", encoding="utf-8", errors="replace", newline=""
        ) as handle:
            yield from csv.DictReader(
                handle,
                delimiter="\t" if logical_suffix == ".tsv" else ",",
            )
        return
    if logical_suffix == ".parquet":
        import pyarrow.parquet as pq

        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=128):
            yield from batch.to_pylist()
        return
    with opener(path, "rt", encoding="utf-8", errors="replace") as handle:
        yield {"text": handle.read()}


def _normalized_record(
    value: Mapping[str, Any], *, fallback_id: str
) -> dict[str, Any]:
    text = value.get("text", value.get("content", ""))
    if not isinstance(text, str):
        text = json.dumps(text, ensure_ascii=False, sort_keys=True, default=str)
    metadata = value.get("metadata", {})
    if not isinstance(metadata, Mapping):
        metadata = {"raw_metadata": metadata}
    return {
        "record_id": str(value.get("record_id", value.get("id", fallback_id))),
        "text": text,
        "metadata": dict(metadata),
    }


def expand_source_records(
    records: Sequence[Mapping[str, Any]], *, max_file_records: int = 100_000
) -> list[dict[str, Any]]:
    """Expand records explicitly marked with ``expand_records_from_path``.

    Ordinary runtime-file records keep their prior behavior. Only manifests
    carrying the explicit flag are expanded, which makes this safe for the
    existing DataBench/DaCode file contracts.
    """
    expanded: list[dict[str, Any]] = []
    for outer_index, record in enumerate(records):
        metadata = record.get("metadata", {})
        metadata = dict(metadata) if isinstance(metadata, Mapping) else {}
        path_value = str(metadata.get("absolute_path", "")).strip()
        if not metadata.get(EXPAND_FLAG) or not path_value:
            expanded.append(_normalized_record(record, fallback_id=str(outer_index)))
            continue
        path = Path(path_value)
        if not path.is_file():
            raise FileNotFoundError(f"file-backed source record is missing: {path}")
        count = 0
        for row_index, row in enumerate(file_rows(path)):
            if row_index >= max_file_records:
                raise ValueError(
                    f"{path} exceeds max_file_records={max_file_records}; "
                    "raise TRAJECTORY_MAX_FILE_RECORDS explicitly"
                )
            expanded.append(
                _normalized_record(
                    row,
                    fallback_id=f"{record.get('record_id', outer_index)}:{row_index}",
                )
            )
            count += 1
        if not count:
            raise ValueError(f"file-backed source record is empty: {path}")
    return expanded
