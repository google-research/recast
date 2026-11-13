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

from mem_router.evaluation.grpo_summary import render_markdown, summarize


def test_summarize_combines_lamp_variants_and_selects_best_macro(tmp_path: Path) -> None:
    validation_dir = tmp_path / "validation"
    validation_dir.mkdir()
    parquet = tmp_path / "validation.parquet"
    items = [
        ("hotpotqa:1", "hotpotqa", "hotpotqa", "a"),
        ("lamp1:1", "lamp1", "lamp", "b"),
        ("lamp2:1", "lamp2", "lamp", "c"),
    ]
    pd.DataFrame(
        {
            "extra_info": [
                {
                    "uid": uid,
                    "benchmark": task,
                    "benchmark_family": family,
                    "trajectory_example": json.dumps({"golden_answer": answer}),
                }
                for uid, task, family, answer in items
            ]
        }
    ).to_parquet(parquet)
    for step, scores in ((0, (0, 1, 1)), (25, (1, 1, 0))):
        (validation_dir / f"{step}.jsonl").write_text(
            "".join(
                json.dumps({"gts": answer, "accuracy": score}) + "\n"
                for (_, _, _, answer), score in zip(items, scores, strict=True)
            ),
            encoding="utf-8",
        )

    result = summarize(validation_dir, parquet, "accuracy")

    assert result["family_counts"] == {"hotpotqa": 1, "lamp": 2}
    assert result["results"][0]["families"] == {"hotpotqa": 0.0, "lamp": 1.0}
    assert result["best_step_by_macro"] == 25
    assert "LaMP (n=2)" in render_markdown(result)
