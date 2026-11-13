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

"""Promote a Trainer-selected best LoRA checkpoint without using GPU memory."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path


ADAPTER_WEIGHT_NAMES = ("adapter_model.safetensors", "adapter_model.bin")


def atomic_copy(source: Path, destination: Path) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        shutil.copy2(source, temporary_path)
        os.replace(temporary_path, destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def resolve_best_checkpoint(output_dir: Path, raw_checkpoint: str) -> Path:
    checkpoint = Path(raw_checkpoint)
    if checkpoint.is_absolute():
        checkpoint = checkpoint.resolve()
    else:
        working_directory_candidate = (Path.cwd() / checkpoint).resolve()
        output_directory_candidate = (output_dir / checkpoint.name).resolve()
        checkpoint = (
            working_directory_candidate
            if working_directory_candidate.is_dir()
            else output_directory_candidate
        )

    if checkpoint.parent != output_dir:
        raise ValueError(f"Best checkpoint is outside output_dir: {checkpoint}")
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"Best checkpoint does not exist: {checkpoint}")
    return checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Copy the Trainer-selected best LoRA adapter to the top-level output directory."
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    state_path = output_dir / "trainer_state.json"
    with state_path.open(encoding="utf-8") as handle:
        trainer_state = json.load(handle)

    raw_checkpoint = trainer_state.get("best_model_checkpoint")
    if not raw_checkpoint:
        raise ValueError(f"No best_model_checkpoint recorded in {state_path}")

    checkpoint = resolve_best_checkpoint(output_dir, raw_checkpoint)
    weight_sources = [checkpoint / name for name in ADAPTER_WEIGHT_NAMES if (checkpoint / name).is_file()]
    if len(weight_sources) != 1:
        raise ValueError(f"Expected exactly one LoRA weight file in {checkpoint}, found {weight_sources}")

    config_source = checkpoint / "adapter_config.json"
    if not config_source.is_file():
        raise FileNotFoundError(f"Missing adapter config: {config_source}")

    selection = {
        "best_checkpoint": checkpoint.name,
        "best_global_step": trainer_state.get("best_global_step"),
        "best_metric": trainer_state.get("best_metric"),
        "weight_file": weight_sources[0].name,
    }
    if args.dry_run:
        print(json.dumps(selection, indent=2, sort_keys=True))
        return

    atomic_copy(weight_sources[0], output_dir / weight_sources[0].name)
    atomic_copy(config_source, output_dir / config_source.name)

    marker_path = output_dir / "selected_checkpoint.json"
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{marker_path.name}.", suffix=".tmp", dir=output_dir
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        temporary_path.write_text(json.dumps(selection, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary_path, marker_path)
    finally:
        temporary_path.unlink(missing_ok=True)

    print(
        f"Promoted {checkpoint.name}/{weight_sources[0].name} "
        f"(metric={trainer_state.get('best_metric')}) to {output_dir}"
    )


if __name__ == "__main__":
    main()
