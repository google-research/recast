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

"""Protect the best GRPO checkpoints while verl retains the latest checkpoints."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import time
from pathlib import Path
from typing import Any

import tempfile
from pathlib import Path as _Path


def atomic_json(value, output: _Path) -> None:
    """Write JSON atomically (same behavior as the original shared helper)."""
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".tmp", dir=output.parent, text=True
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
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


from runner.summarize_grpo_validation import summarize

_STOP = False


def request_stop(*_: Any) -> None:
    global _STOP
    _STOP = True


def checkpoint_step(path: Path) -> int:
    return int(path.name.removeprefix("global_step_"))


def hardlink_snapshot(source: Path, destination: Path) -> None:
    if destination.exists():
        return
    temporary = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
    if temporary.exists():
        shutil.rmtree(temporary)
    shutil.copytree(source, temporary, copy_function=os.link)
    temporary.replace(destination)


def protect_best(
    *, run_dir: Path, validation_parquet: Path, best_count: int
) -> dict[str, Any]:
    validation_dir = run_dir / "validation"
    checkpoints_dir = run_dir / "checkpoints"
    protected_dir = run_dir / "protected_best"
    protected_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize(validation_dir, validation_parquet, "accuracy")
    ranked = sorted(
        summary["results"],
        key=lambda row: (float(row["macro"]), float(row["overall"]), int(row["step"])),
        reverse=True,
    )
    selected = []
    unavailable = []
    for row in ranked:
        if len(selected) >= best_count:
            break
        step = int(row["step"])
        source = checkpoints_dir / f"global_step_{step}"
        destination = protected_dir / source.name
        if not source.exists() and not destination.exists():
            unavailable.append(step)
            continue
        if source.exists():
            hardlink_snapshot(source, destination)
        selected.append({
            "step": step,
            "macro_accuracy": float(row["macro"]),
            "overall_accuracy": float(row["overall"]),
            "path": str(destination.resolve()),
        })
    selected_steps = {item["step"] for item in selected}
    for path in protected_dir.glob("global_step_*"):
        if checkpoint_step(path) not in selected_steps:
            shutil.rmtree(path)
    state = {
        "schema_version": 1,
        "method": "hardlink_best_by_binary_validation_accuracy_v1",
        "best_count": best_count,
        "metric": "accuracy",
        "ranking": "macro, then overall, then later step",
        "selected": selected,
        "unavailable_ranked_steps": unavailable,
        "latest_retention": "managed separately by verl MAX_ACTOR_CHECKPOINTS",
        "validation_parquet": str(validation_parquet.resolve()),
    }
    atomic_json(state, protected_dir / "manifest.json")
    return state


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--validation-parquet", type=Path, required=True)
    parser.add_argument("--best-count", type=int, default=2)
    parser.add_argument("--poll-seconds", type=float, default=30.0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if args.best_count < 1:
        raise ValueError("best-count must be positive")
    if args.once:
        print(json.dumps(protect_best(
            run_dir=args.run_dir,
            validation_parquet=args.validation_parquet,
            best_count=args.best_count,
        ), indent=2, sort_keys=True))
        return 0

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    last_state = ""
    while not _STOP:
        try:
            state = protect_best(
                run_dir=args.run_dir,
                validation_parquet=args.validation_parquet,
                best_count=args.best_count,
            )
            encoded = json.dumps(state, sort_keys=True)
            if encoded != last_state:
                print(json.dumps(state, indent=2, sort_keys=True), flush=True)
                last_state = encoded
        except (FileNotFoundError, ValueError, KeyError) as exc:
            print(f"checkpoint retention waiting: {exc}", flush=True)
        deadline = time.monotonic() + args.poll_seconds
        while not _STOP and time.monotonic() < deadline:
            time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
