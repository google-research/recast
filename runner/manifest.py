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

"""Read and validate the benchmark-neutral experiment manifest."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def _record(value: Mapping[str, Any], index: int, root: Path) -> dict[str, Any]:
    record_id = str(value.get("record_id", value.get("id", index)))
    text = value.get("text", value.get("content", ""))
    if not isinstance(text, str):
        text = json.dumps(text, ensure_ascii=False, sort_keys=True)
    metadata = value.get("metadata", {})
    if not isinstance(metadata, Mapping):
        metadata = {"raw_metadata": metadata}
    metadata = dict(metadata)
    raw_path = metadata.get("absolute_path")
    if raw_path:
        path = Path(str(raw_path)).expanduser()
        if not path.is_absolute():
            path = (root / path).resolve()
        metadata["absolute_path"] = str(path)
        if (
            not text
            and metadata.get("load_text_from_path")
            and path.is_file()
        ):
            text = path.read_text(encoding="utf-8", errors="replace")
    return {"record_id": record_id, "text": text, "metadata": metadata}


def normalize(value: Mapping[str, Any], index: int, root: Path) -> dict[str, Any]:
    task = str(value.get("task", value.get("question", ""))).strip()
    if not task:
        raise ValueError(f"Manifest row {index} has no task.")
    raw_records = value.get("records", [])
    if not isinstance(raw_records, Sequence) or isinstance(
        raw_records, (str, bytes)
    ):
        raise ValueError(f"Manifest row {index} has invalid records.")
    records = [
        _record(item, record_index, root)
        for record_index, item in enumerate(raw_records)
        if isinstance(item, Mapping)
    ]
    if not records:
        raise ValueError(f"Manifest row {index} has no usable records.")
    source_schema = value.get("source_schema", {})
    return {
        "uid": str(value.get("uid", value.get("id", f"example_{index}"))),
        "benchmark": str(value.get("benchmark", "generic")),
        "task": task,
        "golden_answer": str(
            value.get("golden_answer", value.get("answer", ""))
        ),
        "question_type": str(value.get("question_type", "generic")),
        "source_description": str(value.get("source_description", "")),
        "source_schema": (
            dict(source_schema) if isinstance(source_schema, Mapping) else {}
        ),
        "records": records,
        "metadata": (
            dict(value.get("metadata", {}))
            if isinstance(value.get("metadata", {}), Mapping)
            else {}
        ),
    }


def load(path: Path, *, start: int = 0, limit: int = 0) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if not line.strip():
                continue
            rows.append(normalize(json.loads(line), index, path.parent))
    rows = rows[max(0, start) :]
    return rows[:limit] if limit > 0 else rows


def load_shard(
    path: Path,
    *,
    start: int = 0,
    limit: int = 0,
    shard_id: int = 0,
    num_shards: int = 1,
) -> list[dict[str, Any]]:
    """Load and normalize only one stable modulo shard of a manifest slice."""
    if num_shards < 1:
        raise ValueError("num_shards must be at least 1")
    if shard_id < 0 or shard_id >= num_shards:
        raise ValueError("shard_id must satisfy 0 <= shard_id < num_shards")
    start = max(0, start)
    rows = []
    row_position = 0
    with path.open(encoding="utf-8") as handle:
        for physical_index, line in enumerate(handle):
            if not line.strip():
                continue
            position = row_position
            row_position += 1
            if position < start:
                continue
            sliced_position = position - start
            if limit > 0 and sliced_position >= limit:
                break
            if sliced_position % num_shards != shard_id:
                continue
            rows.append(
                normalize(json.loads(line), physical_index, path.parent)
            )
    return rows
