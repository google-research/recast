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


# Internal workflow functions. Source through a public script in scripts/.

_mr_download_datasets() (
set -euo pipefail

project_root="${MEM_ROUTER_ROOT:?}"
cd "${project_root}"
raw_root="${DATASET_DIR:-${project_root}/data/raw}"
manifest_root="${MANIFEST_DIR:-${project_root}/data/manifests}"
python_bin="${DATASET_PYTHON:-${project_root}/.venv/bin/python}"
[[ -x "${python_bin}" ]] || python_bin="${project_root}/.venv-rl/bin/python"
[[ -x "${python_bin}" ]] || { echo "Run bash scripts/setup.sh base first." >&2; exit 1; }
mkdir -p "${raw_root}" "${manifest_root}"

clone_once() {
  local url="$1" destination="$2"
  [[ -d "${destination}/.git" ]] || git clone --depth 1 "${url}" "${destination}"
}

download_file() {
  local url="$1" destination="$2"
  [[ -s "${destination}" ]] && return
  mkdir -p "$(dirname "${destination}")"
  curl --fail --location --retry 3 --retry-all-errors \
    --output "${destination}.partial" "${url}"
  mv "${destination}.partial" "${destination}"
}

# Local-source benchmarks.
clone_once https://github.com/czyssrs/FinQA.git "${raw_root}/FinQA"
clone_once https://github.com/microsoft/HiTab.git "${raw_root}/HiTab"
if [[ ! -d "${raw_root}/HiTab/data/tables" ]]; then
  command -v unzip >/dev/null || { echo "unzip is required for HiTab." >&2; exit 1; }
  unzip -q "${raw_root}/HiTab/data/tables.zip" -d "${raw_root}/HiTab/data"
fi

# LaMP tasks used in the paper. Task 2 has a different official URL layout.
lamp_root="${raw_root}/lamp"
for task in 1 2 3 4 5 7; do
  if [[ "${task}" == 2 ]]; then
    base="https://ciir.cs.umass.edu/downloads/LaMP/LaMP_2/new"
  else
    base="https://ciir.cs.umass.edu/downloads/LaMP/LaMP_${task}"
  fi
  for split in train dev; do
    download_file "${base}/${split}/${split}_questions.json" \
      "${lamp_root}/LaMP_${task}_${split}_questions.json"
    download_file "${base}/${split}/${split}_outputs.json" \
      "${lamp_root}/LaMP_${task}_${split}_outputs.json"
  done
done

# DataBench Lite: snapshot_download preserves the repository's data/<table> layout.
DATABENCH_DIR="${raw_root}/databench" "${python_bin}" -c \
  'from huggingface_hub import snapshot_download; import os; snapshot_download(repo_id="cardiffnlp/databench", repo_type="dataset", local_dir=os.environ["DATABENCH_DIR"])'

# Hugging Face datasets used directly by the four-benchmark released manifests.
if [[ "${DOWNLOAD_HF_DATASETS:-1}" == 1 ]]; then
  "${python_bin}" -c 'from datasets import load_dataset; load_dataset("hotpotqa/hotpot_qa", "distractor"); load_dataset("bevaya/MultiHiertt")'
fi

"${python_bin}" -m mem_router.data.download hitab \
  --dataset "${raw_root}/HiTab/data/train_samples.jsonl" \
  --tables-root "${raw_root}/HiTab/data/tables" \
  --output "${manifest_root}/hitab_train.jsonl"
"${python_bin}" -m mem_router.data.download hitab \
  --dataset "${raw_root}/HiTab/data/dev_samples.jsonl" \
  --tables-root "${raw_root}/HiTab/data/tables" \
  --output "${manifest_root}/hitab_dev.jsonl"
"${python_bin}" -m mem_router.data.download databench \
  --root "${raw_root}/databench" \
  --databench-variant lite \
  --output "${manifest_root}/databench_lite.jsonl"

printf 'Prepared retained public datasets under %s and normalized table manifests under %s.\n' \
  "${raw_root}" "${manifest_root}"
printf 'Exact paper collection also requires data/prepared/fourbench_{train,validation200}.jsonl from the data release.\n'
)

_mr_prepare_collection() (
set -euo pipefail

project_root="${MEM_ROUTER_ROOT:?}"
cd "${project_root}"
python_bin="${COLLECTION_PYTHON:-${project_root}/.venv-rl/bin/python}"
output_dir="${NEUTRAL_DIRECT_DATA_ROOT:-${project_root}/data/collection/sixbench}"
base_train="${SIXBENCH_BASE_TRAIN:-${project_root}/data/prepared/fourbench_train.jsonl}"
core_validation="${SIXBENCH_CORE_VALIDATION:-${project_root}/data/prepared/fourbench_validation200.jsonl}"
num_machines="${COLLECTION_NUM_MACHINES:-3}"

if [[ ! "${num_machines}" =~ ^[1-9][0-9]*$ ]]; then
  echo "COLLECTION_NUM_MACHINES must be a positive integer." >&2
  exit 2
fi

[[ -s "${base_train}" ]] || {
  echo "Missing released four-benchmark training manifest: ${base_train}" >&2
  exit 1
}
[[ -s "${core_validation}" ]] || {
  echo "Missing released four-benchmark validation manifest: ${core_validation}" >&2
  exit 1
}
if [[ ! -s data/manifests/hitab_train.jsonl ]]; then
  "${python_bin}" -m mem_router.data.download hitab \
    --dataset data/raw/HiTab/data/train_samples.jsonl \
    --tables-root data/raw/HiTab/data/tables \
    --output data/manifests/hitab_train.jsonl
fi
[[ -s data/manifests/hitab_dev.jsonl ]] || {
  echo "Missing data/manifests/hitab_dev.jsonl" >&2
  exit 1
}
[[ -s data/manifests/databench_lite.jsonl ]] || {
  echo "Missing data/manifests/databench_lite.jsonl" >&2
  exit 1
}

"${python_bin}" -m mem_router.data.prepare_collection \
  --base-train "${base_train}" \
  --core-validation "${core_validation}" \
  --output-dir "${output_dir}" \
  --pilot-per-family 120 \
  --hitab-full "${NEUTRAL_DIRECT_HITAB_FULL:-1750}" \
  --databench-full "${NEUTRAL_DIRECT_DATABENCH_FULL:-1650}" \
  --extra-validation-per-family 25 \
  --seed "${NEUTRAL_DIRECT_SEED:-314159}"

mkdir -p "${output_dir}/manifests"
"${python_bin}" -m mem_router.data.shard_collection \
  --source "${output_dir}/pilot720.jsonl" \
  --output-dir "${output_dir}/manifests/pilot" \
  --machines "${num_machines}" --seed "${NEUTRAL_DIRECT_SHARD_SEED:-271828}"
"${python_bin}" -m mem_router.data.shard_collection \
  --source "${output_dir}/full.remainder_after_pilot.jsonl" \
  --output-dir "${output_dir}/manifests/full" \
  --machines "${num_machines}" --seed "${NEUTRAL_DIRECT_SHARD_SEED:-271828}"

echo "Prepared neutral direct-compose collection under ${output_dir} (${num_machines} shards)"
)

_mr_merge_collection() (
set -euo pipefail

if [[ $# -ne 1 || ! "$1" =~ ^(pilot|full)$ ]]; then
  echo "Usage: $0 {pilot|full}" >&2
  exit 2
fi
mode="$1"
project_root="${MEM_ROUTER_ROOT:?}"
cd "${project_root}"
python_bin="${COLLECTION_PYTHON:-${project_root}/.venv-rl/bin/python}"
data_root="${NEUTRAL_DIRECT_DATA_ROOT:-${project_root}/data/collection/sixbench}"
output_root="${NEUTRAL_DIRECT_OUTPUT_ROOT:-${project_root}/outputs/neutral_direct_v1}"
num_machines="${COLLECTION_NUM_MACHINES:-3}"
if [[ ! "${num_machines}" =~ ^[1-9][0-9]*$ ]]; then
  echo "COLLECTION_NUM_MACHINES must be a positive integer." >&2
  exit 2
fi
mkdir -p "${output_root}/${mode}/merged"

inputs=()
if [[ "${mode}" == "full" ]]; then
  pilot_collection="${output_root}/pilot/merged/pilot.collection.jsonl"
  [[ -s "${pilot_collection}" ]] || {
    echo "Missing merged pilot collection: ${pilot_collection}" >&2
    echo "Run: bash scripts/prepare_data.sh merge-collection pilot" >&2
    exit 1
  }
  inputs+=("${pilot_collection}")
  expected="${data_root}/full.jsonl"
  output="${output_root}/full/merged/full.collection.jsonl"
  summary="${output_root}/full/merged/full.collection.summary.json"
else
  expected="${data_root}/pilot720.jsonl"
  output="${output_root}/pilot/merged/pilot.collection.jsonl"
  summary="${output_root}/pilot/merged/pilot.collection.summary.json"
fi
for machine in $(seq 1 "${num_machines}"); do
  path="${output_root}/${mode}/machine-${machine}/machine-${machine}.collection.jsonl"
  [[ -s "${path}" ]] || { echo "Missing machine output: ${path}" >&2; exit 1; }
  inputs+=("${path}")
done

"${python_bin}" -m mem_router.data.merge_collection \
  --input "${inputs[@]}" \
  --output "${output}" \
  --summary-output "${summary}" \
  --expected-manifest "${expected}" --require-all-uids

echo "Merged ${mode} collection: ${output}"
)

_mr_run_collection_machine() (
set -euo pipefail

num_machines="${COLLECTION_NUM_MACHINES:-3}"
if [[ ! "${num_machines}" =~ ^[1-9][0-9]*$ ]]; then
  echo "COLLECTION_NUM_MACHINES must be a positive integer." >&2
  exit 2
fi
if [[ $# -ne 2 || ! "$1" =~ ^(pilot|full)$ || ! "$2" =~ ^[1-9][0-9]*$ || "$2" -gt "${num_machines}" ]]; then
  echo "Usage: COLLECTION_NUM_MACHINES=N $0 {pilot|full} MACHINE_ID  # 1 <= MACHINE_ID <= N" >&2
  exit 2
fi
mode="$1"
machine="$2"
project_root="${MEM_ROUTER_ROOT:?}"
cd "${project_root}"

if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi
# shellcheck disable=SC1091
_mr_synthesis_env
[[ -n "${GEMINI_API_KEY:-${LLM_API_KEY:-}}" ]] || {
  echo "GEMINI_API_KEY or LLM_API_KEY is required." >&2
  exit 1
}
command -v docker >/dev/null || { echo "Docker is required for code execution." >&2; exit 1; }
docker info >/dev/null 2>&1 || {
  echo "Cannot access Docker. Add your user to the docker group or use a configured daemon." >&2
  exit 1
}

output_root="${NEUTRAL_DIRECT_OUTPUT_ROOT:-${project_root}/outputs/neutral_direct_v1}"
mkdir -p "${output_root}/${mode}/machine-${machine}"
embedding_port="${BGE_M3_PORT:-8090}"
embedding_url="http://127.0.0.1:${embedding_port}"
embedding_pid=""
if ! curl -fsS "${embedding_url}/health" >/dev/null 2>&1; then
  _mr_serve_embeddings \
    >"${output_root}/${mode}/machine-${machine}/bge-m3-server.log" 2>&1 &
  embedding_pid="$!"
fi
cleanup() {
  if [[ -n "${embedding_pid}" ]]; then
    kill "${embedding_pid}" >/dev/null 2>&1 || true
    wait "${embedding_pid}" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT INT TERM
for _ in $(seq 1 300); do
  curl -fsS "${embedding_url}/health" >/dev/null 2>&1 && break
  if [[ -n "${embedding_pid}" ]] && ! kill -0 "${embedding_pid}" 2>/dev/null; then
    echo "BGE-M3 failed; inspect the machine collection log." >&2
    exit 1
  fi
  sleep 2
done
curl -fsS "${embedding_url}/health" >/dev/null

export EMBEDDING_MODEL="${BGE_M3_SERVED_NAME:-bge-m3}"
export EMBEDDING_BASE_URL="${embedding_url}/v1"
export EMBEDDING_API_KEY=local
export EMBEDDING_CACHE_PATH="${EMBEDDING_CACHE_PATH:-/mnt/mem_router_checkpoints/embedding/cache/bge-m3-dense.sqlite3}"
export EMBEDDING_CACHE_NAMESPACE="${EMBEDDING_CACHE_NAMESPACE:-BAAI/bge-m3:dense:v1}"
export TRAJECTORY_FRAMEWORK=direct-compose-minimal
export TRAJECTORY_ROUTER_MAX_TOKENS="${TRAJECTORY_ROUTER_MAX_TOKENS:-1600}"
export TRAJECTORY_ROUTER_MAX_REPAIRS=1
export TRAJECTORY_MAX_EVIDENCE_CHARS="${TRAJECTORY_MAX_EVIDENCE_CHARS:-4000}"
export TRAJECTORY_COMPILER_MODEL=gemini-3.5-flash
export TRAJECTORY_EXECUTOR_MODEL=gemini-3.5-flash
export TRAJECTORY_JUDGE_MODEL=gemini-3.5-flash
export EVAL_ROUTER_ENABLE_THINKING=0
export EVAL_ROUTER_JSON_OBJECT=1
export EVAL_CUDA_VISIBLE_DEVICES="${NEUTRAL_DIRECT_ROUTER_GPUS:-0,1,2,3,4,5,6}"
export EVAL_MAX_MODEL_LEN="${EVAL_MAX_MODEL_LEN:-32768}"
export EVAL_OMIT_GOLDEN_ANSWER=1
export EVAL_RETRY_ERRORS=1
export SELF_COLLECTION_TEMPERATURE="${SELF_COLLECTION_TEMPERATURE:-0.8}"
export SELF_COLLECTION_TOP_P="${SELF_COLLECTION_TOP_P:-0.95}"
export SELF_COLLECTION_WORKERS_PER_GPU="${SELF_COLLECTION_WORKERS_PER_GPU:-2}"
export SELF_COLLECTION_GEMINI_RPS="${SELF_COLLECTION_GEMINI_RPS:-8}"
export LLM_INCLUDE_TEMPERATURE=0
unset TRAJECTORY_FORCE_FIRST_ACTION_MODE

echo "Neutral direct-compose ${mode}, machine ${machine}/${num_machines}"
echo "Gemini limit on this machine: ${SELF_COLLECTION_GEMINI_RPS} requests/s"
_mr_collect_collection_machine "${mode}" "${machine}"
)

_mr_prepare_sft_data() (
set -euo pipefail

project_root="${MEM_ROUTER_ROOT:?}"
cd "${project_root}"
python_bin="${COLLECTION_PYTHON:-${project_root}/.venv-rl/bin/python}"
data_root="${NEUTRAL_DIRECT_DATA_ROOT:-${project_root}/data/collection/neutral_direct_v1}"
output_root="${NEUTRAL_DIRECT_OUTPUT_ROOT:-${project_root}/outputs/collection/neutral_direct_v1}"
prepared_root="${SIXBENCH_CODE_ONLY_SFT_DATA_ROOT:-/mnt/mem_router_checkpoints/prepared_data/sixbench_code_only_sft_seed42}"
pilot_manifest="${NEUTRAL_DIRECT_PILOT_SOURCE_MANIFEST:-${data_root}/pilot720.jsonl}"
pilot_trajectories="${NEUTRAL_DIRECT_PILOT_TRAJECTORIES:-${output_root}/pilot/merged/pilot.collection.jsonl}"
source_manifest="${NEUTRAL_DIRECT_FULL_SOURCE_MANIFEST:-${data_root}/manifests/full/train.machine-2.jsonl}"
trajectories="${NEUTRAL_DIRECT_FULL_TRAJECTORIES:-${output_root}/full/machine-2.collection.jsonl}"
external_validation="${NEUTRAL_DIRECT_FULL_EXTERNAL_VALIDATION:-${data_root}/validation.extended250.jsonl}"

for path in "${pilot_manifest}" "${pilot_trajectories}" "${source_manifest}" "${trajectories}" "${external_validation}"; do
  [[ -s "${path}" ]] || { echo "Missing required input: ${path}" >&2; exit 1; }
done

local_args=()
[[ "${LOCAL_FILES_ONLY:-1}" == "1" ]] && local_args+=(--local-files-only)
"${python_bin}" -m mem_router.data.sft_dataset \
  --source-manifest "${pilot_manifest}" \
  --source-manifest "${source_manifest}" \
  --trajectories "${pilot_trajectories}" \
  --trajectories "${trajectories}" \
  --external-validation "${external_validation}" \
  --output-dir "${prepared_root}" \
  --output-framework direct-code-minimal \
  --exclude-synthesis-level compose \
  --sft-validation-fraction "${SIXBENCH_SFT_VAL_FRACTION:-0.10}" \
  --max-serialized-tokens "${SIXBENCH_SFT_MAX_TOKENS:-15500}" \
  --max-family-repeat "${SIXBENCH_SFT_MAX_FAMILY_REPEAT:-2}" \
  --stage-b-total-repeats "${SIXBENCH_SFT_STAGE_B_TOTAL_REPEATS:-2}" \
  --candidate-selection quality_only \
  --method-name sixbench_code_only_quality_sft \
  --train-dataset-name sixbench_code_only_train \
  --eval-dataset-name sixbench_code_only_internal_eval \
  --seed "${SIXBENCH_SEED:-42}" \
  "${local_args[@]}"

printf 'Prepared no-compose SFT source data: %s\n' "${prepared_root}"
jq '{framework, excluded_families, excluded_synthesis_levels, source_questions, source_trajectories, expert_classification, train: .sft.soft_family_train, internal_validation: .sft.internal_validation, external_validation, steps_per_epoch: .sft.steps_per_epoch_global_batch_16}' "${prepared_root}/summary.json"
)

_mr_prepare_compact_sft() (
set -euo pipefail

project_root="${MEM_ROUTER_ROOT:?}"
cd "${project_root}"

source_root="${SIXBENCH_CODE_ONLY_SFT_DATA_ROOT:-/mnt/mem_router_checkpoints/prepared_data/sixbench_code_only_sft_seed42}"
output_root="${SIXBENCH_COMPACT_SFT_DATA_ROOT:-/mnt/mem_router_checkpoints/prepared_data/compact_router_state_full_sixbench_code_only_sft_seed42}"

for path in \
  "${source_root}/summary.json" \
  "${source_root}/llamafactory/dataset_info.json" \
  "${source_root}/external_validation.questions.jsonl"; do
  [[ -s "${path}" ]] || { echo "Missing source SFT artifact: ${path}" >&2; exit 1; }
done

"${project_root}/.venv-rl/bin/python" -m mem_router.data.compact_sft \
  --source-root "${source_root}" \
  --output-root "${output_root}"

jq '{
  method,
  compact_router_state,
  framework,
  train_rows: .sft.soft_family_train.rows,
  internal_validation_rows: .sft.internal_validation.rows,
  external_validation,
  steps_per_epoch: .sft.steps_per_epoch_global_batch_16,
  compaction: .llamafactory.conversions
}' "${output_root}/summary.json"
)

_mr_prepare_grpo_screen() (
set -euo pipefail

project_root="${MEM_ROUTER_ROOT:?}"
cd "${project_root}"

sft_root="${SIXBENCH_COMPACT_SFT_OUTPUT_DIR:-/mnt/mem_router_checkpoints/sft/compact_router_state_full_sixbench_seed42}"
selection="${COMPACT_SFT_SELECTION_MANIFEST:-${sft_root}/selected_external_checkpoint.json}"
checkpoint="${FINAL_COMPACT_SFT_CHECKPOINT:-}"
if [[ -z "${checkpoint}" ]]; then
  [[ -s "${selection}" ]] || {
    echo "Missing compact checkpoint selection: ${selection}" >&2
    exit 1
  }
  checkpoint="$(jq -r .selected_checkpoint "${selection}")"
fi
validation_root="${FINAL_COMPACT_VALIDATION_ROOT:-/mnt/mem_router_checkpoints/prepared_data/final_compact_validation300_seed20260818}"
validation_questions="${FINAL_COMPACT_VALIDATION_QUESTIONS:-${validation_root}/validation.questions.jsonl}"
if [[ ! -s "${validation_questions}" ]]; then
  FINAL_COMPACT_VALIDATION_ROOT="${validation_root}" \
    _mr_prepare_validation300
fi

export FINAL_CODE_ONLY_CHECKPOINT="${checkpoint}"
export FINAL_CODE_ONLY_SFT_DATA_ROOT="${FINAL_COMPACT_SCREEN_SOURCE_SFT_DATA_ROOT:-/mnt/mem_router_checkpoints/prepared_data/neutral_direct_v1_full_sixbench_code_only_sft_seed42}"
export FINAL_CODE_ONLY_SCREEN_ROOT="${FINAL_COMPACT_SCREEN_ROOT:-/mnt/mem_router_checkpoints/prepared_data/final_compact_ckpt212_pass4_screen1200_seed42}"
export FINAL_SCREEN_VALIDATION_QUESTIONS="${validation_questions}"
export FINAL_SCREEN_POLICY_NAME=compact_router_state_sft
export FINAL_SCREEN_COMPACT_ROUTER_STATE=1
export FINAL_SCREEN_MACHINES=3
export FINAL_SCREEN_CANDIDATES="${FINAL_COMPACT_SCREEN_CANDIDATES:-1200}"
export FINAL_SCREEN_SEED="${FINAL_COMPACT_SCREEN_SEED:-42}"

_mr_prepare_policy_screen
)

_mr_merge_grpo_screen() (
set -euo pipefail

project_root="${MEM_ROUTER_ROOT:?}"
cd "${project_root}"

export FINAL_CODE_ONLY_SCREEN_ROOT="${FINAL_COMPACT_SCREEN_ROOT:-/mnt/mem_router_checkpoints/prepared_data/final_compact_ckpt212_pass4_screen1200_seed42}"
export FINAL_CODE_ONLY_SFT_DATA_ROOT="${FINAL_COMPACT_SCREEN_SOURCE_SFT_DATA_ROOT:-/mnt/mem_router_checkpoints/prepared_data/neutral_direct_v1_full_sixbench_code_only_sft_seed42}"
export FINAL_CODE_ONLY_FILTERED_ROOT="${FINAL_COMPACT_FILTERED_ROOT:-/mnt/mem_router_checkpoints/prepared_data/final_compact_ckpt212_nonzero_variance_screen1200_seed42}"
export FINAL_SCREEN_MAX_TRAIN_ROWS="${FINAL_COMPACT_SCREEN_MAX_TRAIN_ROWS:-1200}"
export FINAL_SCREEN_SEED="${FINAL_COMPACT_SCREEN_SEED:-42}"

_mr_merge_policy_screen
)

_mr_prepare_grpo_data() (
set -euo pipefail

project_root="${MEM_ROUTER_ROOT:?}"
cd "${project_root}"

screen_root="${FINAL_COMPACT_SCREEN_ROOT:-/mnt/mem_router_checkpoints/prepared_data/final_compact_ckpt212_pass4_screen1200_seed42}"
filtered_root="${FINAL_COMPACT_FILTERED_ROOT:-/mnt/mem_router_checkpoints/prepared_data/final_compact_ckpt212_nonzero_variance_screen1200_seed42}"
matrix_root="${FINAL_COMPACT_REWARD_MATRIX_ROOT:-/mnt/mem_router_checkpoints/prepared_data/final_compact_grpo_reward_screen_seed42}"

if [[ ! -s "${filtered_root}/summary.json" ]]; then
  echo "[1/2] Merging the compact-policy pass@4 screen"
  _mr_merge_grpo_screen
else
  echo "[1/2] Reusing merged compact-policy screen: ${filtered_root}"
fi

echo "[2/2] Building equal-data binary/light-shaped/evidence-aware variants"
.venv-rl/bin/python -m mem_router.training.reward_screen \
  --screen-root "${screen_root}" \
  --filtered-root "${filtered_root}" \
  --output-root "${matrix_root}" \
  --seed "${FINAL_COMPACT_REWARD_SEED:-42}"

jq '{
  method,
  policy,
  screening,
  schedule,
  variants: (.variants | with_entries(.value |= {
    reward_mode,
    compact_router_state,
    train,
    validation,
    sha256
  }))
}' "${matrix_root}/summary.json"
)

_mr_collect_collection_machine() (
set -euo pipefail

num_machines="${COLLECTION_NUM_MACHINES:-3}"
if [[ ! "${num_machines}" =~ ^[1-9][0-9]*$ ]]; then
  echo "COLLECTION_NUM_MACHINES must be a positive integer." >&2
  exit 2
fi
if [[ $# -ne 2 || ! "$1" =~ ^(pilot|full)$ || ! "$2" =~ ^[1-9][0-9]*$ || "$2" -gt "${num_machines}" ]]; then
  echo "Usage: COLLECTION_NUM_MACHINES=N $0 {pilot|full} MACHINE_ID  # 1 <= MACHINE_ID <= N" >&2
  exit 2
fi
mode="$1"
machine="$2"
project_root="${MEM_ROUTER_ROOT:?}"
cd "${project_root}"
python_bin="${COLLECTION_PYTHON:-${project_root}/.venv-rl/bin/python}"
data_root="${NEUTRAL_DIRECT_DATA_ROOT:-${project_root}/data/collection/sixbench}"
output_root="${NEUTRAL_DIRECT_OUTPUT_ROOT:-${project_root}/outputs/neutral_direct_v1}"
manifest="${data_root}/manifests/${mode}/train.${num_machines}-shards.machine-${machine}.jsonl"
output_dir="${output_root}/${mode}/machine-${machine}"

[[ -s "${manifest}" ]] || { echo "Missing manifest: ${manifest}" >&2; exit 1; }
mkdir -p "${output_dir}"

collect_stage() {
  local stage_manifest="$1" name="$2" start="$3" candidates="$4"
  if [[ ! -s "${stage_manifest}" ]]; then
    : > "${output_dir}/${name}.jsonl"
    "${python_bin}" -m mem_router.data.merge_collection \
      --input "${output_dir}/${name}.jsonl" \
      --output "${output_dir}/${name}.jsonl" \
      --summary-output "${output_dir}/${name}.summary.json"
    echo "Skipping ${name}: every question is already resolved."
    return
  fi
  SELF_COLLECTION_NAME="${name}" \
  SELF_COLLECTION_SAMPLE_START="${start}" \
  SELF_COLLECTION_CANDIDATES="${candidates}" \
    _mr_collect_trajectories \
      "${stage_manifest}" "${output_dir}"
}

collect_stage "${manifest}" candidates_0_1 0 2
"${python_bin}" -m mem_router.data.filter_collection \
  --source-manifest "${manifest}" \
  --trajectories "${output_dir}/candidates_0_1.jsonl" \
  --output-manifest "${output_dir}/unresolved_after_2.jsonl" \
  --summary-output "${output_dir}/unresolved_after_2.summary.json"

collect_stage "${output_dir}/unresolved_after_2.jsonl" candidates_2 2 3
"${python_bin}" -m mem_router.data.merge_collection \
  --input "${output_dir}/candidates_0_1.jsonl" "${output_dir}/candidates_2.jsonl" \
  --output "${output_dir}/candidates_0_2.jsonl" \
  --summary-output "${output_dir}/candidates_0_2.summary.json" \
  --expected-manifest "${manifest}" --require-all-uids
"${python_bin}" -m mem_router.data.filter_collection \
  --source-manifest "${manifest}" \
  --trajectories "${output_dir}/candidates_0_2.jsonl" \
  --output-manifest "${output_dir}/unresolved_after_3.jsonl" \
  --summary-output "${output_dir}/unresolved_after_3.summary.json"

collect_stage "${output_dir}/unresolved_after_3.jsonl" candidates_3 3 4
"${python_bin}" -m mem_router.data.merge_collection \
  --input "${output_dir}/candidates_0_1.jsonl" \
          "${output_dir}/candidates_2.jsonl" \
          "${output_dir}/candidates_3.jsonl" \
  --output "${output_dir}/machine-${machine}.collection.jsonl" \
  --summary-output "${output_dir}/machine-${machine}.collection.summary.json" \
  --expected-manifest "${manifest}" --require-all-uids

echo "Conditional ${mode} collection complete: ${output_dir}/machine-${machine}.collection.jsonl"
)

_mr_collect_trajectories() (
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "Usage: $0 MANIFEST [OUTPUT_DIR]" >&2
  exit 2
fi

project_root="${MEM_ROUTER_ROOT:?}"
_mr_synthesis_env
manifest_path="$1"
output_dir="${2:-${project_root}/outputs/self_collection/qwen3.5-9b-base}"
if [[ ! -f "${manifest_path}" ]]; then
  echo "Missing manifest: ${manifest_path}" >&2
  exit 1
fi
if [[ -z "${GEMINI_API_KEY:-${LLM_API_KEY:-}}" ]]; then
  echo "Export GEMINI_API_KEY before collection." >&2
  exit 1
fi

export EVAL_MANIFEST="${manifest_path}"
export EVAL_OUTPUT_DIR="${output_dir}"
export EVAL_OUTPUT_NAME="${SELF_COLLECTION_NAME:-qwen35_base_k8}"
export EVAL_LIMIT="${SELF_COLLECTION_LIMIT:-0}"
export EVAL_SAMPLE_START_INDEX="${SELF_COLLECTION_SAMPLE_START:-0}"
export EVAL_SAMPLES_PER_EXAMPLE="${SELF_COLLECTION_CANDIDATES:-8}"
export EVAL_ROUTER_TEMPERATURE="${SELF_COLLECTION_TEMPERATURE:-0.8}"
export EVAL_ROUTER_TOP_P="${SELF_COLLECTION_TOP_P:-0.95}"
export EVAL_WORKERS_PER_GPU="${SELF_COLLECTION_WORKERS_PER_GPU:-2}"
export EVAL_TOTAL_REQUESTS_PER_SECOND="${SELF_COLLECTION_GEMINI_RPS:-8.0}"
export TRAJECTORY_COMPILER_MODEL="${TRAJECTORY_COMPILER_MODEL:-gemini-3.5-flash}"
export TRAJECTORY_EXECUTOR_MODEL="${TRAJECTORY_EXECUTOR_MODEL:-gemini-3.5-flash}"
export TRAJECTORY_JUDGE_MODEL="${TRAJECTORY_JUDGE_MODEL:-gemini-3.5-flash}"
export TRAJECTORY_ROUTER_MAX_TOKENS="${TRAJECTORY_ROUTER_MAX_TOKENS:-512}"
export TRAJECTORY_MAX_EVIDENCE_CHARS="${TRAJECTORY_MAX_EVIDENCE_CHARS:-8000}"
export LLM_INCLUDE_TEMPERATURE=0

echo "Self-generated trajectory collection"
echo "  router:       Qwen/Qwen3.5-9B raw base"
echo "  framework:    ${TRAJECTORY_FRAMEWORK:-direct-code-minimal}"
echo "  candidates:   ${EVAL_SAMPLES_PER_EXAMPLE}"
echo "  temperature:  ${EVAL_ROUTER_TEMPERATURE}"
echo "  top_p:        ${EVAL_ROUTER_TOP_P}"
echo "  router tokens:${TRAJECTORY_ROUTER_MAX_TOKENS}"
echo "  evidence chars:${TRAJECTORY_MAX_EVIDENCE_CHARS}"
echo "  compiler:     ${TRAJECTORY_COMPILER_MODEL}"
echo "  executor:     ${TRAJECTORY_EXECUTOR_MODEL}"
echo "  judge:        ${TRAJECTORY_JUDGE_MODEL}"
echo "  manifest:     ${EVAL_MANIFEST}"
echo "  output:       ${EVAL_OUTPUT_DIR}/${EVAL_OUTPUT_NAME}.jsonl"

_mr_evaluate_policy_8gpu \
  qwen3.5-9b raw
)

_mr_prepare_validation300() (
set -euo pipefail

project_root="${MEM_ROUTER_ROOT:?}"
cd "${project_root}"

data_root="${NEUTRAL_DIRECT_DATA_ROOT:-${project_root}/data/collection/sixbench}"
sft_data_root="${FINAL_COMPACT_SCREEN_SOURCE_SFT_DATA_ROOT:-/mnt/mem_router_checkpoints/prepared_data/neutral_direct_v1_full_sixbench_code_only_sft_seed42}"
sealed_test="${FINAL_SEALED_TEST_MANIFEST:-/mnt/mem_router_checkpoints/prepared_data/final_code_only_fresh_test300_seed20260816/fresh_test.questions.jsonl}"
output_root="${FINAL_COMPACT_VALIDATION_ROOT:-/mnt/mem_router_checkpoints/prepared_data/final_compact_validation300_seed20260818}"

.venv-rl/bin/python -m mem_router.data.extend_validation \
  --base-validation "${sft_data_root}/external_validation.questions.jsonl" \
  --source-manifest "${data_root}/manifests/full/train.2-shards.machine-1.jsonl" \
  --exclude-manifest "${sealed_test}" \
  --exclude-manifest "${data_root}/pilot720.jsonl" \
  --exclude-manifest "${data_root}/manifests/full/train.2-shards.machine-2.jsonl" \
  --exclude-manifest "${sft_data_root}/sft/train.soft_family_balanced.selected.jsonl" \
  --exclude-manifest "${sft_data_root}/sft/validation.selected.jsonl" \
  --output-dir "${output_root}" \
  --per-family 50 \
  --seed "${FINAL_COMPACT_VALIDATION_SEED:-20260818}"

jq '{
  rows,
  families,
  additions,
  sha256
}' "${output_root}/summary.json"
)

_mr_prepare_policy_screen() (
set -euo pipefail

project_root="${MEM_ROUTER_ROOT:?}"
cd "${project_root}"
python_bin="${COLLECTION_PYTHON:-${project_root}/.venv-rl/bin/python}"
data_root="${NEUTRAL_DIRECT_DATA_ROOT:-${project_root}/data/collection/sixbench}"
sft_data_root="${FINAL_CODE_ONLY_SFT_DATA_ROOT:-/mnt/mem_router_checkpoints/prepared_data/neutral_direct_v1_full_sixbench_code_only_sft_seed42}"
screen_root="${FINAL_CODE_ONLY_SCREEN_ROOT:-/mnt/mem_router_checkpoints/prepared_data/final_code_only_ckpt212_pass4_screen1200_seed42}"
validation_questions="${FINAL_SCREEN_VALIDATION_QUESTIONS:-${sft_data_root}/external_validation.questions.jsonl}"
checkpoint="${FINAL_CODE_ONLY_CHECKPOINT:-/mnt/mem_router_checkpoints/sft_direct_compose_final/neutral_direct_v1_full_sixbench_code_only_seed42/checkpoint-212}"
policy_name="${FINAL_SCREEN_POLICY_NAME:-code_only_sft_checkpoint_212}"
compact_state="${FINAL_SCREEN_COMPACT_ROUTER_STATE:-0}"
machines="${FINAL_SCREEN_MACHINES:-2}"

[[ -s "${checkpoint}/adapter_model.safetensors" ]] || {
  echo "Missing checkpoint adapter: ${checkpoint}" >&2
  exit 1
}
[[ -s "${checkpoint}/adapter_config.json" ]] || {
  echo "Missing checkpoint config: ${checkpoint}" >&2
  exit 1
}
[[ "${compact_state}" == "0" || "${compact_state}" == "1" ]] || {
  echo "FINAL_SCREEN_COMPACT_ROUTER_STATE must be 0 or 1." >&2
  exit 2
}
adapter_sha="$(sha256sum "${checkpoint}/adapter_model.safetensors" | awk '{print $1}')"
config_sha="$(sha256sum "${checkpoint}/adapter_config.json" | awk '{print $1}')"
compact_args=()
[[ "${compact_state}" == "1" ]] && compact_args+=(--compact-router-state)

"${python_bin}" -m mem_router.training.policy_screen prepare \
  --source-manifest "${data_root}/pilot720.jsonl" \
  --source-manifest "${data_root}/manifests/full/train.2-shards.machine-2.jsonl" \
  --question-stats "${sft_data_root}/question_stats.jsonl" \
  --validation-questions "${validation_questions}" \
  --output-dir "${screen_root}" \
  --candidate-limit "${FINAL_SCREEN_CANDIDATES:-1200}" \
  --machines "${machines}" \
  --seed "${FINAL_SCREEN_SEED:-42}" \
  --policy-name "${policy_name}" \
  --checkpoint-adapter-sha256 "${adapter_sha}" \
  --checkpoint-config-sha256 "${config_sha}" \
  "${compact_args[@]}"

jq . "${screen_root}/summary.json"
)

_mr_merge_policy_screen() (
set -euo pipefail

project_root="${MEM_ROUTER_ROOT:?}"
cd "${project_root}"
python_bin="${COLLECTION_PYTHON:-${project_root}/.venv-rl/bin/python}"
screen_root="${FINAL_CODE_ONLY_SCREEN_ROOT:-/mnt/mem_router_checkpoints/prepared_data/final_code_only_ckpt212_pass4_screen1200_seed42}"
sft_data_root="${FINAL_CODE_ONLY_SFT_DATA_ROOT:-/mnt/mem_router_checkpoints/prepared_data/neutral_direct_v1_full_sixbench_code_only_sft_seed42}"
output_root="${FINAL_CODE_ONLY_FILTERED_ROOT:-/mnt/mem_router_checkpoints/prepared_data/final_code_only_ckpt212_nonzero_variance_screen1200_seed42}"
summary="${screen_root}/summary.json"
[[ -s "${summary}" ]] || { echo "Missing screen summary: ${summary}" >&2; exit 1; }
machine_count="$(jq -r .machines "${summary}")"

results=()
for machine in $(seq 1 "${machine_count}"); do
  result="${screen_root}/results/machine-${machine}/pass4.jsonl"
  runtime="${screen_root}/results/machine-${machine}/runtime.sha256"
  [[ -s "${result}" ]] || { echo "Missing machine-${machine} result: ${result}" >&2; exit 1; }
  [[ -s "${runtime}" ]] || { echo "Missing machine-${machine} runtime fingerprint: ${runtime}" >&2; exit 1; }
  results+=(--result "${result}")
done
for machine in $(seq 2 "${machine_count}"); do
  cmp -s "${screen_root}/results/machine-1/runtime.sha256" "${screen_root}/results/machine-${machine}/runtime.sha256" || {
    echo "Machine runtime fingerprints differ; refusing to merge machine ${machine}." >&2
    diff -u "${screen_root}/results/machine-1/runtime.sha256" "${screen_root}/results/machine-${machine}/runtime.sha256" || true
    exit 1
  }
done

"${python_bin}" -m mem_router.training.policy_screen finalize \
  "${results[@]}" \
  --candidates "${screen_root}/candidates.questions.jsonl" \
  --validation-questions "${screen_root}/validation.questions.jsonl" \
  --question-stats "${sft_data_root}/question_stats.jsonl" \
  --screen-summary "${summary}" \
  --output-dir "${output_root}" \
  --k 4 \
  --batch-size 8 \
  --max-train-rows "${FINAL_SCREEN_MAX_TRAIN_ROWS:-1200}" \
  --seed "${FINAL_SCREEN_SEED:-42}"

jq . "${output_root}/summary.json"
)

_mr_prepare_grpo_ablations() (
set -euo pipefail

project_root="${MEM_ROUTER_ROOT:?}"
cd "${project_root}"
python_bin="${COLLECTION_PYTHON:-${project_root}/.venv-rl/bin/python}"
data_root="${NEUTRAL_DIRECT_DATA_ROOT:-${project_root}/data/collection/sixbench}"
screen_root="${FINAL_CODE_ONLY_SCREEN_ROOT:-/mnt/mem_router_checkpoints/prepared_data/final_code_only_ckpt212_pass4_screen1200_seed42}"
filtered_root="${FINAL_CODE_ONLY_FILTERED_ROOT:-/mnt/mem_router_checkpoints/prepared_data/final_code_only_ckpt212_nonzero_variance_screen1200_seed42}"
matrix_root="${FINAL_CODE_ONLY_GRPO_MATRIX_ROOT:-/mnt/mem_router_checkpoints/prepared_data/final_code_only_grpo_matrix_seed42}"
fresh_test_root="${FINAL_CODE_ONLY_FRESH_TEST_ROOT:-/mnt/mem_router_checkpoints/prepared_data/final_code_only_fresh_test300_seed20260816}"
sft_root="${FINAL_CODE_ONLY_SFT_DATA_ROOT:-/mnt/mem_router_checkpoints/prepared_data/neutral_direct_v1_full_sixbench_code_only_sft_seed42}"

if [[ ! -s "${filtered_root}/summary.json" ]]; then
  echo "[1/3] Strictly finalizing the 4,800-trajectory checkpoint-212 screen"
  _mr_merge_policy_screen
else
  echo "[1/3] Reusing strict finalized screen: ${filtered_root}"
fi

echo "[2/3] Building the controlled GRPO matrix"
"${python_bin}" -m mem_router.training.experiments variants \
  --screen-root "${screen_root}" \
  --filtered-root "${filtered_root}" \
  --output-root "${matrix_root}" \
  --seed 42

echo "[3/3] Building and sealing a fresh 300-question instance-held-out test set"
"${python_bin}" -m mem_router.training.experiments fresh-test \
  --source-manifest "${data_root}/manifests/full/train.2-shards.machine-1.jsonl" \
  --exclude-jsonl "${data_root}/pilot720.jsonl" \
  --exclude-jsonl "${data_root}/manifests/full/train.2-shards.machine-2.jsonl" \
  --exclude-jsonl "${data_root}/validation.extended250.jsonl" \
  --exclude-jsonl "${screen_root}/candidates.questions.jsonl" \
  --exclude-jsonl "${sft_root}/sft/train.soft_family_balanced.selected.jsonl" \
  --exclude-jsonl "${sft_root}/sft/validation.selected.jsonl" \
  --group-reference-manifest "${data_root}/pilot720.jsonl" \
  --group-reference-manifest "${data_root}/manifests/full/train.2-shards.machine-2.jsonl" \
  --output-dir "${fresh_test_root}" \
  --per-family 50 \
  --seed 20260816

jq '{framework, variants: (.variants | with_entries(.value |= {reward_mode, initialization, train, validation, sha256}))}' "${matrix_root}/summary.json"
jq . "${fresh_test_root}/summary.json"
echo "SEALED TEST: do not evaluate checkpoints on ${fresh_test_root}/fresh_test.questions.jsonl until final model selection is complete."
)


_mr_prepare_generalization() (
set -euo pipefail

project_root="${MEM_ROUTER_ROOT:?}"
cd "${project_root}"
python_bin="${project_root}/.venv-rl/bin/python"
output_root="${ZERO_SHOT_SUITE_ROOT:-/mnt/mem_router_checkpoints/prepared_data/zero_shot_generalization_3bench100_v2_dev_seed20260821}"
wtq_root="${WTQ_ROOT:-${project_root}/data/raw/WikiTableQuestions}"
twowiki_root="${TWOWIKI_ROOT:-${project_root}/data/raw/2WikiMultiHopQA}"
tatqa_root="${TATQA_ROOT:-${project_root}/data/raw/TAT-QA}"

if [[ ! -s "${wtq_root}/data/pristine-unseen-tables.tsv" ]]; then
  mkdir -p "$(dirname "${wtq_root}")"
  git clone --depth=1 https://github.com/ppasupat/WikiTableQuestions.git "${wtq_root}"
fi
if [[ ! -s "${twowiki_root}/dev.parquet" ]]; then
  mkdir -p "${twowiki_root}"
  "${python_bin}" -c \
    'from huggingface_hub import hf_hub_download; import sys; print(hf_hub_download("xanhho/2WikiMultihopQA", "dev.parquet", repo_type="dataset", local_dir=sys.argv[1]))' \
    "${twowiki_root}"
fi
if [[ ! -s "${tatqa_root}/dataset_raw/tatqa_dataset_test_gold.json" ]]; then
  mkdir -p "$(dirname "${tatqa_root}")"
  git clone --depth=1 https://github.com/NExTplusplus/TAT-QA.git "${tatqa_root}"
fi

reference_args=()
default_references=(
  "${project_root}/data/collection_7750/neutral_direct_v1/pilot840.jsonl"
  "${project_root}/data/collection_7750/neutral_direct_v1/manifests/full/train.2-shards.machine-2.jsonl"
)
if [[ -n "${ZERO_SHOT_REFERENCE_MANIFESTS:-}" ]]; then
  IFS=':' read -r -a configured_references <<< "${ZERO_SHOT_REFERENCE_MANIFESTS}"
else
  configured_references=("${default_references[@]}")
fi
for path in "${configured_references[@]}"; do
  [[ -s "${path}" ]] && reference_args+=(--reference-manifest "${path}")
done
(( ${#reference_args[@]} > 0 )) || {
  echo "Set ZERO_SHOT_REFERENCE_MANIFESTS to the colon-separated SFT source manifests." >&2
  exit 1
}

"${python_bin}" -m mem_router.data.generalization \
  --wikitablequestions-root "${wtq_root}" \
  --twowiki-parquet "${twowiki_root}/dev.parquet" \
  --tatqa-json "${tatqa_root}/dataset_raw/tatqa_dataset_test_gold.json" \
  --output-dir "${output_root}" \
  --per-benchmark "${ZERO_SHOT_PER_BENCHMARK:-100}" \
  --seed "${ZERO_SHOT_SEED:-20260821}" \
  "${reference_args[@]}"
)
