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

"""Select the best externally evaluated SFT checkpoint by family macro accuracy."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any


def family(benchmark: str) -> str:
    value = str(benchmark).strip().lower().replace("-", "").replace("_", "")
    return "lamp" if value.startswith("lamp") else value


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def evaluate(path: Path, step: int) -> dict[str, Any]:
    rows = load_jsonl(path)
    if not rows:
        raise ValueError(f"empty evaluation: {path}")
    by_family: dict[str, list[float]] = defaultdict(list)
    pipeline_errors = 0
    judge_errors = 0
    uids = []
    for row in rows:
        uid = str(row.get("uid", ""))
        benchmark = str(row.get("benchmark", ""))
        if not uid or not benchmark:
            raise ValueError(f"{path} contains a row without uid/benchmark")
        score = float(row.get("reward", 0.0) or 0.0)
        by_family[family(benchmark)].append(score)
        pipeline_errors += int(bool(row.get("error")))
        judge_errors += int(bool(row.get("judge_error")))
        uids.append(uid)
    family_accuracy = {
        key: sum(values) / len(values)
        for key, values in sorted(by_family.items())
    }
    return {
        "step": step,
        "evaluation": str(path),
        "rows": len(rows),
        "uids": uids,
        "overall_accuracy": sum(map(sum, by_family.values())) / len(rows),
        "macro_accuracy": sum(family_accuracy.values()) / len(family_accuracy),
        "family_accuracy": family_accuracy,
        "pipeline_error_rate": pipeline_errors / len(rows),
        "judge_error_rate": judge_errors / len(rows),
    }


def select(
    *,
    evaluation_root: Path,
    sft_root: Path,
    output: Path,
    output_name: str = "external_validation_250.jsonl",
) -> dict[str, Any]:
    candidates = []
    for directory in evaluation_root.glob("checkpoint-*"):
        if not directory.is_dir():
            continue
        try:
            step = int(directory.name.removeprefix("checkpoint-"))
        except ValueError:
            continue
        path = directory / output_name
        checkpoint = sft_root / directory.name
        if not path.is_file() or not (checkpoint / "adapter_model.safetensors").is_file():
            continue
        result = evaluate(path, step)
        result["checkpoint"] = str(checkpoint)
        candidates.append(result)
    if not candidates:
        raise ValueError(f"no evaluated checkpoints found under {evaluation_root}")

    expected_uids = candidates[0]["uids"]
    for candidate in candidates[1:]:
        if candidate["uids"] != expected_uids:
            raise ValueError("external checkpoint evaluations are not UID-aligned")
    for candidate in candidates:
        candidate.pop("uids")

    candidates.sort(
        key=lambda item: (
            -item["macro_accuracy"],
            -item["overall_accuracy"],
            item["pipeline_error_rate"] + item["judge_error_rate"],
            item["step"],
        )
    )
    selected = candidates[0]
    manifest = {
        "selection_rule": (
            "max family-macro accuracy, then overall accuracy, then minimum "
            "pipeline+judge error, then earliest step"
        ),
        "evaluation_root": str(evaluation_root),
        "sft_root": str(sft_root),
        "selected_step": selected["step"],
        "selected_checkpoint": selected["checkpoint"],
        "candidates": candidates,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, output)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--sft-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--output-name",
        default="external_validation_250.jsonl",
    )
    args = parser.parse_args()
    manifest = select(
        evaluation_root=args.evaluation_root,
        sft_root=args.sft_root,
        output=args.output,
        output_name=args.output_name,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
