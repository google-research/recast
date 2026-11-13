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

import json
from pathlib import Path

import pytest

from mem_router.data import manifest


def row(index: int) -> dict[str, object]:
    return {
        "uid": f"row-{index}",
        "benchmark": "test",
        "task": f"task {index}",
        "golden_answer": str(index),
        "records": [{"record_id": f"record-{index}", "text": f"text {index}", "metadata": {}}],
    }


def test_load_shard_matches_load_then_slice(tmp_path: Path) -> None:
    path = tmp_path / "manifest.jsonl"
    path.write_text("".join(json.dumps(row(index)) + "\n" for index in range(11)), encoding="utf-8")
    expected = manifest.load(path, start=2, limit=7)
    shards = [
        manifest.load_shard(path, start=2, limit=7, shard_id=shard_id, num_shards=3)
        for shard_id in range(3)
    ]
    assert shards == [expected[shard_id::3] for shard_id in range(3)]


@pytest.mark.parametrize(("shard_id", "num_shards"), [(-1, 2), (2, 2), (0, 0)])
def test_load_shard_rejects_invalid_shard(tmp_path: Path, shard_id: int, num_shards: int) -> None:
    path = tmp_path / "manifest.jsonl"
    path.write_text(json.dumps(row(0)) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        manifest.load_shard(path, shard_id=shard_id, num_shards=num_shards)
