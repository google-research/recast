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

# Stage 1: supervised fine-tuning of the RouterLM (LoRA) with LLaMA-Factory on 8 GPUs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
for f in data/sft/dataset_info.json data/sft/compact_direct_full_sixbench_code_only_train.jsonl \
         data/sft/compact_direct_full_sixbench_code_only_internal_eval.jsonl; do
  [[ -s "${f}" ]] || { echo "SFT training data not found: ${f} (see the Data section of README.md)." >&2; exit 1; }
done
export FORCE_TORCHRUN=1 NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
exec llamafactory-cli train configs/sft_qwen3.5-9b.yaml "$@"
