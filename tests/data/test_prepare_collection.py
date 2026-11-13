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

import json
from pathlib import Path

from mem_router.data.prepare_collection import (
    family,
    select_grouped_validation,
    select_pilot,
)


def write(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )


def test_select_pilot_balances_families_and_lamp_variants(tmp_path: Path) -> None:
    rows = []
    for benchmark in (
        "databench", "finqa", "hitab", "hotpotqa", "multihiertt"
    ):
        rows.extend({"uid": f"{benchmark}:{i}", "benchmark": benchmark} for i in range(4))
    for variant in ("lamp1", "lamp2", "lamp3", "lamp4", "lamp5", "lamp7"):
        rows.extend({"uid": f"{variant}:{i}", "benchmark": variant} for i in range(2))
    source = tmp_path / "full.jsonl"
    write(source, rows)

    selected = select_pilot(source, per_family=3, seed=7)

    counts = {}
    for row in selected:
        counts[family(row)] = counts.get(family(row), 0) + 1
    assert counts == {
        "databench": 3, "finqa": 3, "hitab": 3,
        "hotpotqa": 3, "lamp": 3, "multihiertt": 3,
    }
    assert len({row["benchmark"] for row in selected if family(row) == "lamp"}) == 3


def test_databench_validation_reserves_complete_tables() -> None:
    rows = [
        {
            "uid": f"table-{table}:{question}",
            "benchmark": "databench",
            "metadata": {"dataset": f"table-{table}"},
        }
        for table in range(8)
        for question in range(5)
    ]
    selected, reserved, groups = select_grouped_validation(
        rows, 6, groups=3, seed=11
    )
    assert len(selected) == 6
    assert len(groups) == 3
    assert len(reserved) == 15
    assert {row["metadata"]["dataset"] for row in selected} == set(groups)
