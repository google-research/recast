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

"""Single command-line entry point for MemRouter reproduction utilities."""

from __future__ import annotations

import importlib
import sys
from collections.abc import Sequence


COMMANDS = {
    "run": "mem_router.runtime.run",
    "data:download": "mem_router.data.download",
    "data:prepare-collection": "mem_router.data.prepare_collection",
    "data:merge-collection": "mem_router.data.merge_collection",
    "data:filter-collection": "mem_router.data.filter_collection",
    "data:shard-collection": "mem_router.data.shard_collection",
    "data:extend-validation": "mem_router.data.extend_validation",
    "data:prepare-sft": "mem_router.data.sft_dataset",
    "data:compact-sft": "mem_router.data.compact_sft",
    "data:export-sft": "mem_router.data.llamafactory",
    "data:prepare-generalization": "mem_router.data.generalization",
    "data:prepare-compiler-cohort": "mem_router.data.compiler_cohort",
    "train:screen-variance": "mem_router.training.variance",
    "train:screen-policy": "mem_router.training.policy_screen",
    "train:screen-reward": "mem_router.training.reward_screen",
    "train:prepare-grpo": "mem_router.training.grpo_dataset",
    "train:prepare-grpo-only": "mem_router.training.grpo_only_dataset",
    "train:experiments": "mem_router.training.experiments",
    "train:resolve-checkpoint": "mem_router.training.checkpoints",
    "train:select-checkpoint": "mem_router.training.select_checkpoint",
    "train:retain-checkpoints": "mem_router.training.retention",
    "evaluate:policy": "mem_router.evaluation.policy",
    "evaluate:baseline": "mem_router.baselines.evaluate",
    "evaluate:metrics": "mem_router.evaluation.metrics",
    "evaluate:merge": "mem_router.evaluation.merge",
    "evaluate:summarize-grpo": "mem_router.evaluation.grpo_summary",
    "evaluate:compare-compilers": "mem_router.evaluation.compiler_swap",
}


def _usage() -> str:
    groups: dict[str, list[str]] = {}
    for command in COMMANDS:
        group, _, action = command.partition(":")
        groups.setdefault(group, []).append(action or group)
    lines = ["usage: mem-router <command> [<action>] [arguments]", "", "commands:"]
    for group, actions in groups.items():
        if group == "run":
            lines.append("  run")
        else:
            lines.append(f"  {group} {' | '.join(actions)}")
    lines.append("\nUse 'mem-router <command> <action> --help' for command options.")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in {"-h", "--help"}:
        print(_usage())
        return 0

    key = args.pop(0)
    if key != "run":
        if not args:
            print(_usage(), file=sys.stderr)
            return 2
        key = f"{key}:{args.pop(0)}"
    module_name = COMMANDS.get(key)
    if module_name is None:
        print(f"Unknown command: {key.replace(':', ' ')}", file=sys.stderr)
        print(_usage(), file=sys.stderr)
        return 2

    module = importlib.import_module(module_name)
    sys.argv = [f"mem-router {key.replace(':', ' ')}", *args]
    result = module.main()
    return int(result or 0)


if __name__ == "__main__":
    raise SystemExit(main())
