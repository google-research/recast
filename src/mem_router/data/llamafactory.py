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

"""Convert selected router trajectories to LlamaFactory multi-turn SFT data."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import tempfile
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

from mem_router.runtime.run import FRAMEWORKS

SCHEMA_VERSION = "1"
SYSTEM_PROMPT_ATTRIBUTES = {
    "direct-compose-minimal": "ROUTER_PROMPT",
    "direct-code-minimal": "ROUTER_PROMPT",
    "primitive-only": "ROUTER_PROMPT",
}


def _require_mapping(value: Any, description: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{description} must be a JSON object.")
    return value


def _json_prompt(value: Any, description: str) -> str:
    _require_mapping(value, description)
    return json.dumps(value, ensure_ascii=False, indent=2)


@lru_cache(maxsize=None)
def router_system_prompt(framework_name: str) -> str:
    """Load the exact router system prompt used by the selected framework."""
    if framework_name not in FRAMEWORKS:
        raise ValueError(f"Unsupported framework: {framework_name!r}.")
    module = importlib.import_module(FRAMEWORKS[framework_name])
    attribute = SYSTEM_PROMPT_ATTRIBUTES[framework_name]
    prompt = getattr(module, attribute, None)
    if not isinstance(prompt, str) or not prompt.strip():
        raise RuntimeError(
            f"Framework {framework_name!r} has no usable {attribute}."
        )
    return prompt.strip()


def convert_trajectory(row: Mapping[str, Any]) -> dict[str, Any]:
    """Convert one selected expert route to a ShareGPT conversation."""
    uid = str(row.get("uid", "")).strip()
    if not uid:
        raise ValueError("Trajectory is missing uid.")

    selection = _require_mapping(row.get("selection"), f"{uid}: selection")
    quality = _require_mapping(selection.get("quality"), f"{uid}: quality")
    if quality.get("expert") is not True:
        raise ValueError(f"{uid}: input trajectory is not a strict expert.")

    framework_name = str(row.get("framework", "")).strip()
    system = router_system_prompt(framework_name)
    trace = row.get("trace")
    if not isinstance(trace, list) or not trace:
        raise ValueError(f"{uid}: trace must be a nonempty list.")

    conversations: list[dict[str, str]] = []
    action_counts: Counter[str] = Counter()
    for turn_index, item in enumerate(trace):
        item = _require_mapping(item, f"{uid}: trace[{turn_index}]")
        raw_router_input = dict(_require_mapping(
            item.get("router_input"),
            f"{uid}: trace[{turn_index}].router_input",
        ))
        # Action-mode interventions are collection controls, never SFT input.
        raw_router_input.pop("controlled_action_intervention", None)
        router_input = _json_prompt(
            raw_router_input,
            f"{uid}: trace[{turn_index}].router_input",
        )
        action = _require_mapping(
            item.get("action"), f"{uid}: trace[{turn_index}].action"
        )
        action_name = str(action.get("action", "")).strip()
        if not action_name:
            raise ValueError(
                f"{uid}: trace[{turn_index}].action has no action name."
            )
        action_counts[action_name] += 1
        conversations.extend([
            {"from": "human", "value": router_input},
            {
                "from": "gpt",
                "value": json.dumps(action, ensure_ascii=False, indent=2),
            },
        ])

    if action_counts["ACCEPT_CONTEXT"] != 1:
        raise ValueError(
            f"{uid}: strict expert trace must contain exactly one "
            "ACCEPT_CONTEXT action."
        )
    if str(trace[-1]["action"].get("action")) != "ACCEPT_CONTEXT":
        raise ValueError(f"{uid}: final router action is not ACCEPT_CONTEXT.")

    collection = row.get("collection", {})
    collection = collection if isinstance(collection, Mapping) else {}
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "uid": uid,
        "benchmark": str(row.get("benchmark", "")),
        "question_type": str(row.get("question_type", "")),
        "framework": framework_name,
        "candidate_index": int(collection.get("candidate_index", 0) or 0),
        "router_turns": len(trace),
        "answer_exact": bool(quality.get("answer_exact")),
        "answer_f1": float(quality.get("answer_f1", 0.0) or 0.0),
        "support_recall": float(quality.get("support_recall", 0.0) or 0.0),
        "counterfactual_first_action_mode": str(
            (row.get("collection_controls") or {}).get(
                "forced_first_action_mode", "neutral"
            )
        ),
        "router_repairs": sum(
            int((event or {}).get("repair_count", 0) or 0)
            for event in (row.get("router_validation_events") or [])
        ),
    }
    return {
        "conversations": conversations,
        "system": system,
        "metadata": metadata,
    }


def dataset_description(file_name: str) -> dict[str, Any]:
    """Return an explicit LlamaFactory ShareGPT dataset registration."""
    return {
        "file_name": file_name,
        "formatting": "sharegpt",
        "columns": {
            "messages": "conversations",
            "system": "system",
        },
        "tags": {
            "role_tag": "from",
            "content_tag": "value",
            "user_tag": "human",
            "assistant_tag": "gpt",
            "system_tag": "system",
        },
    }


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_dataset(
    *,
    input_path: Path,
    output_dir: Path,
    dataset_name: str,
    file_name: str,
    dataset_info_name: str = "dataset_info.json",
    summary_name: str = "conversion_summary.json",
    limit: int = 0,
    allow_duplicate_uids: bool = False,
) -> dict[str, Any]:
    """Stream selected routes into an atomic JSONL dataset export."""
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if not dataset_name.strip():
        raise ValueError("dataset_name must not be empty.")
    if Path(file_name).name != file_name or not file_name.endswith(".jsonl"):
        raise ValueError("file_name must be a local .jsonl file name.")
    if limit < 0:
        raise ValueError("limit must be nonnegative.")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / file_name
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{file_name}.", suffix=".tmp", dir=output_dir
    )
    count = 0
    total_messages = 0
    turn_distribution: Counter[int] = Counter()
    action_distribution: Counter[str] = Counter()
    framework_distribution: Counter[str] = Counter()
    seen_uids: set[str] = set()
    try:
        with input_path.open(encoding="utf-8") as source, os.fdopen(
            fd, "w", encoding="utf-8"
        ) as destination:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                if limit and count >= limit:
                    break
                try:
                    row = json.loads(line)
                    converted = convert_trajectory(row)
                except Exception as exc:
                    raise ValueError(
                        f"Could not convert {input_path}:{line_number}: {exc}"
                    ) from exc
                uid = converted["metadata"]["uid"]
                if uid in seen_uids and not allow_duplicate_uids:
                    raise ValueError(f"Duplicate selected trajectory uid: {uid}")
                seen_uids.add(uid)
                messages = converted["conversations"]
                turns = len(messages) // 2
                total_messages += len(messages)
                turn_distribution[turns] += 1
                framework_distribution[converted["metadata"]["framework"]] += 1
                for message in messages[1::2]:
                    action_distribution[json.loads(message["value"])["action"]] += 1
                destination.write(
                    json.dumps(converted, ensure_ascii=False, separators=(",", ":"))
                    + "\n"
                )
                count += 1
            destination.flush()
            os.fsync(destination.fileno())
        if count == 0:
            raise ValueError("No trajectories were converted.")
        os.replace(temporary_name, output_path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise

    dataset_info_path = output_dir / dataset_info_name
    if dataset_info_path.exists():
        dataset_info = json.loads(dataset_info_path.read_text(encoding="utf-8"))
        if not isinstance(dataset_info, dict):
            raise ValueError(f"{dataset_info_path} must contain a JSON object.")
    else:
        dataset_info = {}
    dataset_info[dataset_name] = dataset_description(file_name)
    _atomic_json(dataset_info_path, dataset_info)

    summary = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_name": dataset_name,
        "input": str(input_path),
        "input_sha256": _sha256(input_path),
        "output": str(output_path),
        "output_sha256": _sha256(output_path),
        "examples": count,
        "unique_examples": len(seen_uids),
        "allow_duplicate_uids": allow_duplicate_uids,
        "messages": total_messages,
        "mean_router_turns": round(total_messages / (2 * count), 6),
        "router_turn_distribution": dict(sorted(turn_distribution.items())),
        "action_distribution": dict(sorted(action_distribution.items())),
        "framework_distribution": dict(sorted(framework_distribution.items())),
        "dataset_info": str(dataset_info_path),
    }
    _atomic_json(output_dir / summary_name, summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert selected router trajectories to a LlamaFactory "
            "ShareGPT multi-turn SFT dataset."
        )
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-name", default="hotpotqa_router_sft")
    parser.add_argument("--file-name", default="hotpotqa_router_sft.jsonl")
    parser.add_argument("--dataset-info-name", default="dataset_info.json")
    parser.add_argument("--summary-name", default="conversion_summary.json")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--allow-duplicate-uids",
        action="store_true",
        help="Allow intentional repeated examples in a resampled training set.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = export_dataset(
        input_path=args.input,
        output_dir=args.output_dir,
        dataset_name=args.dataset_name,
        file_name=args.file_name,
        dataset_info_name=args.dataset_info_name,
        summary_name=args.summary_name,
        limit=args.limit,
        allow_duplicate_uids=args.allow_duplicate_uids,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
