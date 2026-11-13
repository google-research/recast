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
source "${MEM_ROUTER_ROOT}/scripts/lib/train.bash"

action="${1:-}"
[[ $# -eq 0 ]] || shift
case "${action}" in
  main) _mr_evaluate_main "$@" ;;
  grpo-only) _mr_evaluate_grpo_only "$@" ;;
  sft) _mr_evaluate_training_ablation sft "$@" ;;
  raw) _mr_evaluate_training_ablation raw "$@" ;;
  baseline) _mr_evaluate_baseline "$@" ;;
  generalization) _mr_evaluate_generalization "$@" ;;
  *) echo "Usage: $0 {main|grpo-only|sft|raw|baseline|generalization} [arguments]" >&2; exit 2 ;;
esac
