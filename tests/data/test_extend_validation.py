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

from mem_router.data.extend_validation import extend


FAMILIES = [
    "databench",
    "finqa",
    "hitab",
    "hotpotqa",
    "lamp1",
    "multihiertt",
]


def question(uid: str, benchmark: str) -> dict:
    return {
        "uid": uid,
        "benchmark": benchmark,
        "task": uid,
        "golden_answer": "answer",
        "records": [{"record_id": uid, "text": "answer", "metadata": {}}],
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_extend_balances_families_and_excludes_reserved_uids(
    tmp_path: Path,
) -> None:
    base = tmp_path / "base.jsonl"
    source = tmp_path / "source.jsonl"
    excluded = tmp_path / "excluded.jsonl"
    write_jsonl(
        base,
        [question(f"base-{family}", family) for family in FAMILIES],
    )
    source_rows = []
    excluded_rows = []
    for family in FAMILIES:
        excluded_uid = f"excluded-{family}"
        source_rows.extend([
            question(excluded_uid, family),
            question(f"new-{family}", family),
        ])
        excluded_rows.append({"uid": excluded_uid})
    write_jsonl(source, source_rows)
    write_jsonl(excluded, excluded_rows)

    summary = extend(
        base_validation=base,
        source_manifest=source,
        exclude_manifests=[excluded],
        output_dir=tmp_path / "output",
        per_family=2,
        seed=42,
    )

    assert summary["rows"] == 12
    assert summary["families"] == {
        "databench": 2,
        "finqa": 2,
        "hitab": 2,
        "hotpotqa": 2,
        "lamp": 2,
        "multihiertt": 2,
    }
    assert summary["additions"]["excluded_uid_overlap"] == 0
    output = Path(summary["paths"]["validation"])
    output_uids = {
        json.loads(line)["uid"]
        for line in output.read_text().splitlines()
        if line.strip()
    }
    assert not any(uid.startswith("excluded-") for uid in output_uids)
