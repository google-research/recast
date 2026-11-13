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

action="${1:-run}"
[[ $# -eq 0 ]] || shift
case "${action}" in
  run) _mr_run_sft "$@" ;;
  select) _mr_select_sft_checkpoint "$@" ;;
  *) echo "Usage: $0 {run|select} [arguments]" >&2; exit 2 ;;
esac
