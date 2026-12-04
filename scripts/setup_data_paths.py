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

"""Point file-backed source records at this checkout (run once after cloning).

DataBench examples load native tables from data/sources/. The record loader and
the code sandbox open these files directly, so the stored repository-relative
paths are rewritten to absolute paths for the current checkout. Safe to re-run.
"""
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "data/sources/"


def localize_example(example):
    changed = 0
    for record in example.get("records", []):
        metadata = record.get("metadata") or {}
        path = metadata.get("absolute_path")
        if isinstance(path, str) and path.startswith(PREFIX):
            metadata["absolute_path"] = str(ROOT / path)
            changed += 1
    return changed


def localize_parquet(path):
    table = pq.read_table(path)
    rows, changed = table.to_pylist(), 0
    for row in rows:
        info = row["extra_info"]
        decoded = json.loads(info) if isinstance(info, str) else info
        example = decoded["trajectory_example"]
        example = json.loads(example) if isinstance(example, str) else example
        n = localize_example(example)
        if n:
            decoded["trajectory_example"] = json.dumps(example, ensure_ascii=False)
            row["extra_info"] = json.dumps(decoded, ensure_ascii=False) if isinstance(info, str) else decoded
            changed += n
    if changed:
        pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), path)
    return changed


def localize_jsonl(path):
    lines, changed = path.read_text(encoding="utf-8").split("\n"), 0
    out = []
    for line in lines:
        if line.strip():
            example = json.loads(line)
            changed += localize_example(example)
            line = json.dumps(example, ensure_ascii=False)
        out.append(line)
    if changed:
        path.write_text("\n".join(out), encoding="utf-8")
    return changed


if __name__ == "__main__":
    required = ["data/grpo/train.parquet", "data/grpo/validation.parquet", "data/test/test_600.questions.jsonl"]
    missing_data = [p for p in required if not (ROOT / p).is_file()]
    if missing_data:
        raise SystemExit(f"Data not added yet (missing: {', '.join(missing_data)}); see the Data section of README.md.")
    total = 0
    for split in ("train", "validation"):
        total += localize_parquet(ROOT / f"data/grpo/{split}.parquet")
    total += localize_jsonl(ROOT / "data/test/test_600.questions.jsonl")
    missing = []
    for split in ("train", "validation"):
        for row in pq.read_table(ROOT / f"data/grpo/{split}.parquet").to_pylist():
            info = row["extra_info"]
            info = json.loads(info) if isinstance(info, str) else info
            example = info["trajectory_example"]
            example = json.loads(example) if isinstance(example, str) else example
            for record in example.get("records", []):
                path = (record.get("metadata") or {}).get("absolute_path")
                if path and not Path(path).is_file():
                    missing.append(path)
    print(f"Localized {total} file paths under {ROOT}; missing files: {len(missing)}")
