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

import pandas as pd
import pytest

from mem_router.evaluation.compiler_swap import summarize
from mem_router.data.compiler_cohort import build


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )


def test_build_selects_only_reference_code_trajectories(tmp_path: Path) -> None:
    examples = [
        {
            "uid": "finqa:1",
            "benchmark": "finqa",
            "golden_answer": "1",
            "task": "q1",
            "question_type": "qa",
            "source_description": "source",
            "source_schema": {},
            "records": [],
        },
        {
            "uid": "lamp_1:2",
            "benchmark": "lamp_1",
            "golden_answer": "2",
            "task": "q2",
            "question_type": "qa",
            "source_description": "source",
            "source_schema": {},
            "records": [],
        },
    ]
    parquet = tmp_path / "test.parquet"
    pd.DataFrame(
        {
            "extra_info": [
                {
                    "uid": example["uid"],
                    "benchmark": example["benchmark"],
                    "trajectory_example": json.dumps(example),
                }
                for example in examples
            ]
        }
    ).to_parquet(parquet)
    results = tmp_path / "110.jsonl"
    write_jsonl(
        results,
        [
            {"gts": "1", "accuracy": 1.0, "synthesize_code_actions": 2.0},
            {"gts": "2", "accuracy": 0.0, "synthesize_code_actions": 0.0},
        ],
    )
    output = tmp_path / "cohort.jsonl"
    summary_path = tmp_path / "summary.json"
    summary = build([results], [parquet], output, summary_path)

    assert [row["uid"] for row in read_jsonl(output)] == ["finqa:1"]
    assert summary["selected_examples"] == 1
    assert summary["reference_accuracy"] == 1.0
    assert summary["families"]["finqa"]["examples"] == 1


def test_build_rejects_misaligned_reference(tmp_path: Path) -> None:
    example = {"uid": "x", "benchmark": "finqa", "golden_answer": "gold"}
    parquet = tmp_path / "test.parquet"
    pd.DataFrame(
        {
            "extra_info": [{
                "uid": "x",
                "benchmark": "finqa",
                "trajectory_example": json.dumps(example),
            }]
        }
    ).to_parquet(parquet)
    results = tmp_path / "results.jsonl"
    write_jsonl(results, [{"gts": "wrong", "synthesize_code_actions": 1.0}])
    with pytest.raises(ValueError, match="mismatch"):
        build(
            [results],
            [parquet],
            tmp_path / "out.jsonl",
            tmp_path / "summary.json",
        )


def test_compare_reports_paired_wins_and_losses() -> None:
    reference = {
        "a": {"benchmark": "finqa", "reward": 1.0},
        "b": {"benchmark": "finqa", "reward": 0.0},
    }
    candidate = {
        "a": {"reward": 0.0, "error": None, "judge_error": None},
        "b": {"reward": 1.0, "error": None, "judge_error": None},
    }
    result = summarize(reference, {"qwen": candidate})
    assert result["overall"]["qwen"]["paired_wins"] == 1
    assert result["overall"]["qwen"]["paired_losses"] == 1
    assert result["overall"]["qwen"]["accuracy"] == 0.5


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]
