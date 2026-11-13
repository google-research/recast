#!/usr/bin/env bash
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

set -euo pipefail
export MEM_ROUTER_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${MEM_ROUTER_ROOT}/scripts/lib/evaluate.bash"
source "${MEM_ROUTER_ROOT}/scripts/lib/data.bash"
source "${MEM_ROUTER_ROOT}/scripts/lib/train.bash"

action="${1:-}"
[[ $# -eq 0 ]] || shift
case "${action}" in
  screen) _mr_prepare_grpo_screen "$@" ;;
  screen-shard) _mr_run_grpo_screen_shard "$@" ;;
  merge-screen) _mr_merge_grpo_screen "$@" ;;
  prepare) _mr_prepare_grpo_data "$@" ;;
  run) _mr_run_grpo "$@" ;;
  grpo-only) _mr_run_grpo_only "$@" ;;
  export) _mr_export_grpo_checkpoint "$@" ;;
  *) echo "Usage: $0 {screen|screen-shard|merge-screen|prepare|run|grpo-only|export} [arguments]" >&2; exit 2 ;;
esac
