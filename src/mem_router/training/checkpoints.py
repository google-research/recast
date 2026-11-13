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

"""Resolve raw-base or SFT initialization for router GRPO."""

from __future__ import annotations

import argparse
import json
import os
import shlex
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[3]
LOCAL_CHECKPOINT_ROOT = Path(
    os.environ.get("SFT_CHECKPOINT_ROOT", "/mnt/mem_router_checkpoints")
)
MODEL_SPECS = {
    "qwen3.5-9b": {
        "base_model": "Qwen/Qwen3.5-9B",
        "directory": "qwen3.5-9b",
    },
}


def load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Cannot read JSON metadata {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise RuntimeError(f"Expected a JSON object in {path}")
    return value




def has_adapter(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "adapter_config.json").is_file()
        and (
            (path / "adapter_model.safetensors").is_file()
            or (path / "adapter_model.bin").is_file()
        )
    )


def run_directories(override: Path | None) -> list[Path]:
    candidates = []
    if override is not None:
        candidates.append(override.expanduser().resolve())
    candidates.extend([
        LOCAL_CHECKPOINT_ROOT / "sft" / "compact_router_state_full_sixbench_seed42",
        PROJECT_ROOT / "saves" / "qwen3.5-9b" / "lora" / "router-sft",
    ])
    unique = []
    seen = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)
    return unique


def metadata_mtime(path: Path) -> int:
    metadata = path / "trainer_state.json"
    target = metadata if metadata.is_file() else path
    try:
        return target.stat().st_mtime_ns
    except OSError:
        return 0


def select_run_directory(candidates: list[Path]) -> Path:
    usable = [path for path in candidates if has_adapter(path)]
    if not usable:
        expected = "\n  ".join(str(path) for path in candidates)
        raise FileNotFoundError(
            f"No completed LoRA SFT output was found. Checked:\n  {expected}"
        )
    return max(usable, key=metadata_mtime)


def resolve_recorded_checkpoint(run_dir: Path, raw: str) -> Path | None:
    if not raw:
        return None
    path = Path(raw).expanduser()
    candidates = [path] if path.is_absolute() else [
        PROJECT_ROOT / path,
        run_dir / path,
        run_dir / path.name,
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate.resolve()
    return None


def resolve_lora(run_dir: Path) -> tuple[Path, dict[str, Any]]:
    selected_path = run_dir / "selected_checkpoint.json"
    if selected_path.is_file() and has_adapter(run_dir):
        selected = load_json(selected_path)
        source = run_dir / str(selected.get("best_checkpoint", ""))
        return run_dir, {
            "selection": "promoted_best",
            "best_checkpoint": str(source.resolve()) if source.is_dir() else None,
            "best_metric": selected.get("best_metric"),
            "best_global_step": selected.get("best_global_step"),
        }

    state_path = run_dir / "trainer_state.json"
    if state_path.is_file():
        state = load_json(state_path)
        candidate = resolve_recorded_checkpoint(
            run_dir, str(state.get("best_model_checkpoint", ""))
        )
        if candidate is not None and has_adapter(candidate):
            return candidate, {
                "selection": "trainer_best",
                "best_checkpoint": str(candidate),
                "best_metric": state.get("best_metric"),
                "best_global_step": state.get("best_global_step"),
            }
    if has_adapter(run_dir):
        return run_dir, {"selection": "output_dir"}
    raise FileNotFoundError(f"No usable adapter weights under {run_dir}")




def resolve(
    model: str,
    method: str,
    override: Path | None = None,
    *,
    exact_checkpoint: bool = False,
) -> dict[str, Any]:
    spec = MODEL_SPECS[model]
    if method == "raw":
        if override is not None:
            raise ValueError("Raw-base initialization does not accept a checkpoint directory.")
        if exact_checkpoint:
            raise ValueError("Raw-base initialization cannot select an exact checkpoint.")
        base_model = str(spec["base_model"])
        return {
            "model": model,
            "sft_method": method,
            "base_model": base_model,
            "run_dir": "",
            "initialization": base_model,
            "model_path": base_model,
            "tokenizer_path": base_model,
            "adapter_path": "",
            "lora_rank": 0,
            "lora_alpha": 0,
            "selection": "raw_base",
            "best_checkpoint": None,
            "best_metric": None,
            "best_global_step": None,
        }

    if exact_checkpoint:
        if override is None:
            raise ValueError("Exact checkpoint selection requires --checkpoint-dir.")
        run_dir = override.expanduser().resolve()
        if not has_adapter(run_dir):
            raise FileNotFoundError(
                f"Exact {method} checkpoint is incomplete or unusable: {run_dir}"
            )
        initialization = run_dir
        selection = {
            "selection": "exact_override",
            "best_checkpoint": str(run_dir),
            "best_metric": None,
            "best_global_step": None,
        }
    else:
        candidates = run_directories(override)
        run_dir = select_run_directory(candidates)
        initialization, selection = resolve_lora(run_dir)

    adapter_config = load_json(initialization / "adapter_config.json")
    base_model = str(
        adapter_config.get("base_model_name_or_path") or spec["base_model"]
    )
    rank = int(adapter_config.get("r", 0) or 0)
    alpha = int(adapter_config.get("lora_alpha", 0) or 0)
    if rank <= 0 or alpha <= 0:
        raise RuntimeError(
            f"Invalid LoRA rank/alpha in {initialization / 'adapter_config.json'}"
        )
    model_path = base_model
    tokenizer_path = (
        initialization
        if any(
            (initialization / name).is_file()
            for name in ("tokenizer.json", "tokenizer.model", "spiece.model")
        )
        else base_model
    )
    adapter_path: Path | None = initialization

    return {
        "model": model,
        "sft_method": method,
        "base_model": spec["base_model"],
        "run_dir": str(run_dir),
        "initialization": str(initialization),
        "model_path": model_path,
        "tokenizer_path": str(tokenizer_path),
        "adapter_path": str(adapter_path) if adapter_path else "",
        "lora_rank": rank,
        "lora_alpha": alpha,
        **selection,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=sorted(MODEL_SPECS))
    parser.add_argument("method", choices=["raw", "lora"])
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--exact-checkpoint", action="store_true")
    parser.add_argument("--format", choices=["json", "shell"], default="json")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    value = resolve(
        args.model,
        args.method,
        args.checkpoint_dir,
        exact_checkpoint=args.exact_checkpoint,
    )
    if args.format == "json":
        print(json.dumps(value, indent=2, sort_keys=True))
    else:
        for key in (
            "model_path",
            "tokenizer_path",
            "adapter_path",
            "lora_rank",
            "lora_alpha",
            "initialization",
            "run_dir",
        ):
            shell_key = "RESOLVED_" + key.upper()
            print(f"{shell_key}={shlex.quote(str(value[key]))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
