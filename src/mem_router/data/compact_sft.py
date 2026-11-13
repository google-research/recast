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

"""Convert an existing full-state ShareGPT router SFT dataset to state deltas."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mem_router.policy.compact import compact_router_state_payload


DEFAULT_SOURCE_TRAIN = "neutral_direct_full_sixbench_code_only_train"
DEFAULT_SOURCE_EVAL = "neutral_direct_full_sixbench_code_only_internal_eval"
DEFAULT_OUTPUT_TRAIN = "compact_direct_full_sixbench_code_only_train"
DEFAULT_OUTPUT_EVAL = "compact_direct_full_sixbench_code_only_internal_eval"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def compact_conversation(row: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, int]]:
    converted = copy.deepcopy(dict(row))
    messages = converted.get("conversations")
    if not isinstance(messages, list) or not messages:
        raise ValueError("conversations must be a nonempty list")

    human_turn = 0
    original_chars = 0
    compact_chars = 0
    compact_turns = 0
    for index, message in enumerate(messages):
        if not isinstance(message, Mapping):
            raise ValueError(f"conversation message {index} is not an object")
        if message.get("from") != "human":
            continue
        raw_text = str(message.get("value", ""))
        try:
            state = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"human turn {human_turn} is not JSON") from exc
        if not isinstance(state, Mapping):
            raise ValueError(f"human turn {human_turn} is not an object")
        original_chars += len(raw_text)
        round_index = int(state.get("round", human_turn))
        if human_turn == 0:
            if round_index != 0:
                raise ValueError("first human turn must be router round 0")
            # Round zero is the control condition and must remain byte-identical.
            compact_text = raw_text
        else:
            evidence = state.get("accumulated_evidence", [])
            feedback = state.get("execution_feedback_history", [])
            if not isinstance(evidence, list) or not isinstance(feedback, list):
                raise ValueError(
                    f"human turn {human_turn} lacks full router state"
                )
            compact_state = compact_router_state_payload(
                round_index=round_index,
                evidence=evidence,
                feedback_history=feedback,
            )
            compact_text = json.dumps(
                compact_state,
                ensure_ascii=False,
                indent=2,
            )
            compact_turns += 1
        converted["conversations"][index]["value"] = compact_text
        compact_chars += len(compact_text)
        human_turn += 1

    if human_turn == 0:
        raise ValueError("conversation has no human router turn")
    metadata = converted.get("metadata")
    if isinstance(metadata, dict):
        metadata["compact_router_state"] = True
    return converted, {
        "examples": 1,
        "router_turns": human_turn,
        "compact_turns": compact_turns,
        "original_human_chars": original_chars,
        "compact_human_chars": compact_chars,
    }


def transform_jsonl(source: Path, destination: Path) -> dict[str, Any]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    totals: Counter[str] = Counter()
    seen = 0
    try:
        with source.open(encoding="utf-8") as src, os.fdopen(
            fd, "w", encoding="utf-8"
        ) as dst:
            for line_number, line in enumerate(src, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    converted, stats = compact_conversation(row)
                except Exception as exc:
                    raise ValueError(
                        f"could not compact {source}:{line_number}: {exc}"
                    ) from exc
                dst.write(
                    json.dumps(converted, ensure_ascii=False, separators=(",", ":"))
                    + "\n"
                )
                totals.update(stats)
                seen += 1
            dst.flush()
            os.fsync(dst.fileno())
        if seen == 0:
            raise ValueError(f"no examples found in {source}")
        os.replace(temporary, destination)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise

    original_chars = totals["original_human_chars"]
    compact_chars = totals["compact_human_chars"]
    return {
        **dict(totals),
        "source": str(source),
        "source_sha256": sha256(source),
        "output": str(destination),
        "output_sha256": sha256(destination),
        "human_character_reduction": (
            1.0 - compact_chars / original_chars if original_chars else 0.0
        ),
    }


def prepare(
    *,
    source_root: Path,
    output_root: Path,
    source_train_name: str = DEFAULT_SOURCE_TRAIN,
    source_eval_name: str = DEFAULT_SOURCE_EVAL,
    output_train_name: str = DEFAULT_OUTPUT_TRAIN,
    output_eval_name: str = DEFAULT_OUTPUT_EVAL,
) -> dict[str, Any]:
    source_info_path = source_root / "llamafactory" / "dataset_info.json"
    source_summary_path = source_root / "summary.json"
    source_info = json.loads(source_info_path.read_text(encoding="utf-8"))
    source_summary = json.loads(source_summary_path.read_text(encoding="utf-8"))

    output_llama = output_root / "llamafactory"
    output_llama.mkdir(parents=True, exist_ok=True)
    pairs = [
        (source_train_name, output_train_name, "train"),
        (source_eval_name, output_eval_name, "eval"),
    ]
    conversions: dict[str, Any] = {}
    output_info: dict[str, Any] = {}
    for source_name, output_name, label in pairs:
        registration = source_info.get(source_name)
        if not isinstance(registration, Mapping):
            raise ValueError(f"missing dataset registration {source_name}")
        source_file = source_root / "llamafactory" / str(
            registration["file_name"]
        )
        output_file = output_llama / f"{output_name}.jsonl"
        conversions[label] = transform_jsonl(source_file, output_file)
        output_registration = copy.deepcopy(dict(registration))
        output_registration["file_name"] = output_file.name
        output_info[output_name] = output_registration

    atomic_json(output_llama / "dataset_info.json", output_info)
    external_name = "external_validation.questions.jsonl"
    external_source = source_root / external_name
    if not external_source.is_file():
        raise FileNotFoundError(external_source)
    output_root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(external_source, output_root / external_name)

    summary = copy.deepcopy(source_summary)
    summary["method"] = "compact_router_state_code_only_sft_v1"
    summary["compact_router_state"] = True
    summary["source_prepared_root"] = str(source_root)
    summary["source_summary_sha256"] = sha256(source_summary_path)
    summary["llamafactory"] = {
        "train_dataset_name": output_train_name,
        "eval_dataset_name": output_eval_name,
        "dataset_info": str(output_llama / "dataset_info.json"),
        "conversions": conversions,
    }
    summary["sft"]["train_conversion"]["dataset_name"] = output_train_name
    summary["sft"]["train_conversion"]["output"] = conversions["train"]["output"]
    summary["sft"]["train_conversion"]["output_sha256"] = conversions["train"][
        "output_sha256"
    ]
    summary["sft"]["train_conversion"]["compact_router_state"] = True
    summary["sft"]["train_conversion"]["compaction"] = conversions["train"]
    summary["sft"]["eval_conversion"]["dataset_name"] = output_eval_name
    summary["sft"]["eval_conversion"]["output"] = conversions["eval"]["output"]
    summary["sft"]["eval_conversion"]["output_sha256"] = conversions["eval"][
        "output_sha256"
    ]
    summary["sft"]["eval_conversion"]["compact_router_state"] = True
    summary["sft"]["eval_conversion"]["compaction"] = conversions["eval"]
    atomic_json(output_root / "summary.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--source-train-name", default=DEFAULT_SOURCE_TRAIN)
    parser.add_argument("--source-eval-name", default=DEFAULT_SOURCE_EVAL)
    parser.add_argument("--output-train-name", default=DEFAULT_OUTPUT_TRAIN)
    parser.add_argument("--output-eval-name", default=DEFAULT_OUTPUT_EVAL)
    args = parser.parse_args()
    summary = prepare(
        source_root=args.source_root,
        output_root=args.output_root,
        source_train_name=args.source_train_name,
        source_eval_name=args.source_eval_name,
        output_train_name=args.output_train_name,
        output_eval_name=args.output_eval_name,
    )
    print(json.dumps({
        "output_root": str(args.output_root),
        "compact_router_state": summary["compact_router_state"],
        "steps_per_epoch": summary["sft"]["steps_per_epoch_global_batch_16"],
        "conversions": summary["llamafactory"]["conversions"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
