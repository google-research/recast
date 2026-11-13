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

_mr_run_sft() (
set -euo pipefail

project_root="${MEM_ROUTER_ROOT:?}"
cd "${project_root}"
data_root="${SIXBENCH_COMPACT_SFT_DATA_ROOT:-/mnt/mem_router_checkpoints/prepared_data/compact_router_state_full_sixbench_code_only_sft_seed42}"
output_dir="${SIXBENCH_COMPACT_SFT_OUTPUT_DIR:-/mnt/mem_router_checkpoints/sft/compact_router_state_full_sixbench_seed42}"
summary="${data_root}/summary.json"
[[ -s "${summary}" ]] || {
  echo "Missing ${summary}; run scripts/prepare_data.sh compact-sft first." >&2
  exit 1
}

steps_per_epoch="$(jq -r '.sft.steps_per_epoch_global_batch_16' "${summary}")"
epochs="${SIXBENCH_SFT_EPOCHS:-2}"
steps="${SIXBENCH_SFT_MAX_STEPS:-$((steps_per_epoch * epochs))}"
interval="${SIXBENCH_SFT_INTERVAL:-$(( (steps_per_epoch + 3) / 4 ))}"
warmup="${SIXBENCH_SFT_WARMUP_STEPS:-$(( (steps + 19) / 20 ))}"

export SFT_CONFIG=configs/sft.yaml
export SFT_DATASET_DIR="${data_root}/llamafactory"
export SFT_DATASET_NAME=compact_direct_full_sixbench_code_only_train
export SFT_EVAL_DATASET_NAME=compact_direct_full_sixbench_code_only_internal_eval
export SFT_VAL_SIZE=0
export SFT_MAX_STEPS="${steps}"
export SFT_SAVE_STEPS="${interval}"
export SFT_EVAL_STEPS="${interval}"
export SFT_SAVE_TOTAL_LIMIT="${SIXBENCH_SFT_SAVE_TOTAL_LIMIT:-12}"
export SFT_WARMUP_STEPS="${warmup}"
export SFT_LEARNING_RATE="${SIXBENCH_SFT_LEARNING_RATE:-5.0e-5}"
export SFT_OUTPUT_DIR="${output_dir}"
export SFT_RUN_NAME=compact-router-sixbench-seed42
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"

printf 'Compact six-benchmark SFT: steps_per_epoch=%s epochs=%s total_steps=%s interval=%s\n' \
  "${steps_per_epoch}" "${epochs}" "${steps}" "${interval}"
_mr_run_llamafactory
)

_mr_select_sft_checkpoint() (
set -euo pipefail

project_root="${MEM_ROUTER_ROOT:?}"
cd "${project_root}"

sft_root="${SIXBENCH_COMPACT_SFT_OUTPUT_DIR:-/mnt/mem_router_checkpoints/sft/compact_router_state_full_sixbench_seed42}"
eval_root="${SIXBENCH_COMPACT_SFT_EVAL_ROOT:-/mnt/mem_router_checkpoints/evaluations/compact_router_state_full_sixbench_code_only_seed42}"
selection="${COMPACT_SFT_SELECTION_MANIFEST:-${sft_root}/selected_external_checkpoint.json}"

_mr_evaluate_sft_landmarks

.venv-rl/bin/python -m mem_router.training.select_checkpoint   --evaluation-root "${eval_root}"   --sft-root "${sft_root}"   --output "${selection}"

echo "Selected compact SFT checkpoint: $(jq -r .selected_checkpoint "${selection}")"
)

_mr_run_grpo() (
set -euo pipefail

reward="${1:-}"
case "${reward}" in
  accuracy | binary | filtered_binary)
    variant=filtered_binary
    mode=filtered_binary
    label=accuracy
    ;;
  light-shaped | light_shaped | shaped | filtered_shaped)
    variant=filtered_shaped
    mode=filtered_shaped
    label=light-shaped
    ;;
  evidence | evidence-aware | evidence_aware | filtered_evidence_aware)
    variant=filtered_evidence_aware
    mode=filtered_evidence_aware
    label=evidence-aware
    ;;
  *)
    echo "Usage: $0 {accuracy|light-shaped|evidence-aware}" >&2
    exit 2
    ;;
esac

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

matrix_root="${FINAL_COMPACT_REWARD_MATRIX_ROOT:-/mnt/mem_router_checkpoints/prepared_data/final_compact_grpo_reward_screen_seed42}"
matrix_summary="${matrix_root}/summary.json"
[[ -s "${matrix_summary}" ]] || {
  echo "Missing compact reward matrix: ${matrix_summary}" >&2
  echo "Run scripts/train_grpo.sh prepare on M1 and transfer the assigned variant." >&2
  exit 1
}
variant_summary="${matrix_root}/${variant}/summary.json"
[[ -s "${variant_summary}" ]] || {
  echo "Missing compact reward variant: ${variant_summary}" >&2
  exit 1
}
[[ "$(jq -r .compact_router_state "${matrix_summary}")" == true ]] || {
  echo "Matrix summary is not compact-router-state data." >&2
  exit 1
}
[[ "$(jq -r .compact_router_state "${variant_summary}")" == true ]] || {
  echo "Variant summary is not compact-router-state data." >&2
  exit 1
}
expected_adapter_sha="$(jq -er .policy.checkpoint_adapter_sha256 "${matrix_summary}")"
actual_adapter_sha="$(sha256sum "${checkpoint}/adapter_model.safetensors" | awk '{print $1}')"
[[ "${actual_adapter_sha}" == "${expected_adapter_sha}" ]] || {
  echo "Compact checkpoint fingerprint differs from the pass@4 policy." >&2
  echo "Expected ${expected_adapter_sha}; got ${actual_adapter_sha}" >&2
  exit 1
}
default_steps="$(jq -er .schedule.default_steps "${matrix_summary}")"
[[ "$(jq -r .validation.rows "${variant_summary}")" == 300 ]] || {
  echo "Compact reward variant does not contain the 300-example validation." >&2
  exit 1
}

export FINAL_CODE_ONLY_SFT_CHECKPOINT="${checkpoint}"
export FINAL_CODE_ONLY_GRPO_DATA_ROOT="${matrix_root}/${variant}"
export FINAL_CODE_ONLY_GRPO_STEPS="${FINAL_COMPACT_REWARD_GRPO_STEPS:-${default_steps}}"
export FINAL_CODE_ONLY_GRPO_RUN_TAG="${FINAL_COMPACT_REWARD_RUN_TAG:-final-code-only-compact-filtered-${label}-seed42}"
export TRAJECTORY_COMPACT_ROUTER_STATE=1

printf 'Compact reward screen: reward=%s variant=%s default_epochs=3 steps=%s\n' \
  "${label}" "${variant}" "${FINAL_CODE_ONLY_GRPO_STEPS}"

_mr_run_grpo_variant "${mode}"
)

_mr_run_grpo_only() (
set -euo pipefail

flavor="${1:-clean}"
case "${flavor}" in
  clean | unfiltered-light-shaped)
    mode=no_sft_unfiltered_shaped
    slug=compact-no-sft-unfiltered-light-shaped
    ;;
  filtered-light-shaped)
    mode=no_sft_filtered_shaped
    slug=compact-no-sft-filtered-light-shaped
    ;;
  legacy-binary)
    mode=no_sft_binary
    slug=no_sft_binary
    ;;
  *)
    echo "Usage: $0 [clean|filtered-light-shaped|legacy-binary]" >&2
    exit 2
    ;;
esac
project_root="${MEM_ROUTER_ROOT:?}"
cd "${project_root}"
if [[ "${mode}" == no_sft_binary ]]; then
  matrix_root="${FINAL_CODE_ONLY_GRPO_MATRIX_ROOT:-/mnt/mem_router_checkpoints/prepared_data/final_code_only_grpo_matrix_seed42}"
  default_steps=150
else
  matrix_root="${FINAL_COMPACT_REWARD_MATRIX_ROOT:-/mnt/mem_router_checkpoints/prepared_data/final_compact_grpo_reward_screen_seed42}"
  [[ -s "${matrix_root}/summary.json" ]] || {
    echo "Missing compact reward matrix: ${matrix_root}/summary.json" >&2
    exit 1
  }
  default_steps="$(jq -er .schedule.equal_compute_steps "${matrix_root}/summary.json")"
fi
export FINAL_CODE_ONLY_GRPO_DATA_ROOT="${matrix_root}/${mode}"
export FINAL_CODE_ONLY_GRPO_STEPS="${FINAL_GRPO_ONLY_STEPS:-${default_steps}}"
export FINAL_CODE_ONLY_GRPO_RUN_TAG="${FINAL_GRPO_ONLY_RUN_TAG:-final-code-only-${slug}-seed42}"
export TRAJECTORY_COMPACT_ROUTER_STATE=1
_mr_run_grpo_variant "${mode}"
)

_mr_run_grpo_screen_shard() (
set -euo pipefail

machine="${1:-}"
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

export FINAL_CODE_ONLY_CHECKPOINT="${checkpoint}"
export FINAL_CODE_ONLY_SCREEN_ROOT="${FINAL_COMPACT_SCREEN_ROOT:-/mnt/mem_router_checkpoints/prepared_data/final_compact_ckpt212_pass4_screen1200_seed42}"
export TRAJECTORY_COMPACT_ROUTER_STATE=1
export FINAL_SCREEN_ROUTER_TEMPERATURE="${FINAL_COMPACT_SCREEN_ROUTER_TEMPERATURE:-0.8}"
export FINAL_SCREEN_ROUTER_TOP_P="${FINAL_COMPACT_SCREEN_ROUTER_TOP_P:-0.95}"
export FINAL_SCREEN_WORKERS_PER_GPU="${FINAL_COMPACT_SCREEN_WORKERS_PER_GPU:-3}"
export FINAL_SCREEN_RPS_PER_MACHINE="${FINAL_COMPACT_SCREEN_RPS_PER_MACHINE:-2.66}"

_mr_run_policy_screen_shard "${machine}"
)

_mr_run_llamafactory() (
set -euo pipefail

project_root="${MEM_ROUTER_ROOT:?}"
cd "${project_root}"

config="${SFT_CONFIG:-configs/sft.yaml}"
sft_dataset_dir="${SFT_DATASET_DIR:-data/prepared/sft/llamafactory}"
sft_dataset_name="${SFT_DATASET_NAME:-router_sft_train}"
output_dir="${SFT_OUTPUT_DIR:-${project_root}/saves/qwen3.5-9b/lora/router-sft}"
tensorboard_path="${SFT_TENSORBOARD_DIR:-${output_dir}/tensorboard}"

[[ -f "${config}" ]] || { echo "Missing config: ${config}" >&2; exit 1; }
[[ -f "${sft_dataset_dir}/dataset_info.json" ]] || {
  echo "Missing LlamaFactory dataset info: ${sft_dataset_dir}/dataset_info.json" >&2
  exit 1
}

export PATH="${project_root}/.venv-sft/bin:${PATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
export FORCE_TORCHRUN=1
export MASTER_PORT="${MASTER_PORT:-29500}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export NCCL_NET="${SFT_NCCL_NET:-Socket}"
export TENSORBOARD_LOGGING_DIR="${tensorboard_path}"

"${project_root}/.venv-sft/bin/python" -c "import fla" >/dev/null
"${project_root}/.venv-sft/bin/python" -c "import tensorboard" >/dev/null

printf 'model=qwen3.5-9b method=lora config=%s\n' "${config}"
printf 'gpus=%s processes=%s nccl_net=%s\n' "${CUDA_VISIBLE_DEVICES}" "${NPROC_PER_NODE}" "${NCCL_NET}"
printf 'dataset_dir=%s dataset=%s eval_dataset=%s\n' \
  "${sft_dataset_dir}" "${sft_dataset_name}" "${SFT_EVAL_DATASET_NAME:-internal split}"
printf 'output_dir=%s tensorboard=%s\n' "${output_dir}" "${tensorboard_path}"

if [[ "${SFT_DRY_RUN:-0}" == "1" ]]; then
  exit 0
fi

mkdir -p "${output_dir}"
chmod 700 "${output_dir}"
train_args=(
  "${config}"
  "output_dir=${output_dir}"
  "dataset_dir=${sft_dataset_dir}"
  "dataset=${sft_dataset_name}"
)
for setting in RUN_NAME EVAL_DATASET_NAME MAX_STEPS SAVE_STEPS EVAL_STEPS SAVE_TOTAL_LIMIT VAL_SIZE WARMUP_STEPS ADAPTER_NAME_OR_PATH LEARNING_RATE; do
  variable="SFT_${setting}"
  value="${!variable:-}"
  [[ -n "${value}" ]] || continue
  key="$(printf '%s' "${setting}" | tr '[:upper:]' '[:lower:]')"
  train_args+=("${key}=${value}")
done

"${project_root}/.venv-sft/bin/llamafactory-cli" train "${train_args[@]}"
"${project_root}/.venv-sft/bin/python" \
  -m mem_router.training.promote_checkpoint --output-dir "${output_dir}"
)

_mr_run_grpo_variant() (
set -euo pipefail

mode="${1:-}"
case "${mode}" in
  filtered_binary | unfiltered_binary | filtered_shaped | filtered_evidence_aware | no_sft_binary | unfiltered_shaped | no_sft_filtered_shaped | no_sft_unfiltered_shaped) ;;
  *)
    echo "Unsupported GRPO mode: ${mode}" >&2
    exit 2
    ;;
esac

project_root="${MEM_ROUTER_ROOT:?}"
cd "${project_root}"
# shellcheck disable=SC1091
_mr_synthesis_env
if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi
[[ -n "${GEMINI_API_KEY:-${LLM_API_KEY:-}}" ]] || {
  echo "GEMINI_API_KEY or LLM_API_KEY is required." >&2
  exit 1
}

matrix_root="${FINAL_CODE_ONLY_GRPO_MATRIX_ROOT:-/mnt/mem_router_checkpoints/prepared_data/final_code_only_grpo_matrix_seed42}"
data_variant="${mode}"
if [[ "${mode}" == filtered_evidence_aware ]]; then
  data_variant=filtered_binary
fi
data_root="${FINAL_CODE_ONLY_GRPO_DATA_ROOT:-${matrix_root}/${data_variant}}"
checkpoint="${FINAL_CODE_ONLY_SFT_CHECKPOINT:-/mnt/mem_router_checkpoints/sft_direct_compose_final/neutral_direct_v1_full_sixbench_code_only_seed42/checkpoint-212}"
checkpoint_root="${FINAL_CODE_ONLY_GRPO_CHECKPOINT_ROOT:-/mnt/mem_router_checkpoints/grpo_code_only_final}"
run_seed="${FINAL_CODE_ONLY_GRPO_SEED:-42}"
run_tag="${FINAL_CODE_ONLY_GRPO_RUN_TAG:-final-code-only-${mode}-seed${run_seed}}"
no_sft=0
[[ "${mode}" == no_sft_* ]] && no_sft=1
run_dir="${checkpoint_root}/qwen3.5-9b/from-$([[ "${no_sft}" == 1 ]] && echo raw || echo lora)/lora/hotpotqa-router-grpo-${run_tag}"
validation_parquet="${data_root}/grpo/validation.parquet"

[[ -s "${data_root}/grpo/train.parquet" && -s "${validation_parquet}" ]] || {
  echo "Missing GRPO variant data under ${data_root}." >&2
  exit 1
}
if [[ "${no_sft}" == 0 ]]; then
  [[ -s "${checkpoint}/adapter_model.safetensors" && -s "${checkpoint}/adapter_config.json" ]] || {
    echo "Missing exact code-only checkpoint 212 under ${checkpoint}." >&2
    exit 1
  }
fi

case "${mode}" in
  filtered_binary | unfiltered_binary | no_sft_binary)
    reward_mode=binary
    ;;
  filtered_shaped | unfiltered_shaped | no_sft_filtered_shaped | no_sft_unfiltered_shaped)
    reward_mode=light_shaped
    ;;
  filtered_evidence_aware)
    reward_mode=evidence_aware
    ;;
esac
variant_summary="${data_root}/summary.json"
[[ -s "${variant_summary}" ]] || { echo "Missing ${variant_summary}." >&2; exit 1; }
[[ "$(jq -r .framework "${variant_summary}")" == "direct-code-minimal" ]] || {
  echo "Variant summary is not direct-code-minimal." >&2; exit 1;
}
summary_reward_mode="$(jq -r .reward_mode "${variant_summary}")"
if [[ "${mode}" == filtered_evidence_aware ]]; then
  [[ "${summary_reward_mode}" == binary || "${summary_reward_mode}" == evidence_aware ]] || {
    echo "Evidence-aware GRPO requires binary-frozen or evidence-aware-labeled data." >&2
    exit 1
  }
elif [[ "${summary_reward_mode}" != "${reward_mode}" ]]; then
  echo "Variant reward mode does not match ${reward_mode}." >&2
  exit 1
fi
.venv-rl/bin/python -m mem_router.training.experiments audit \
  --data-root "${data_root}"

export TRAJECTORY_FRAMEWORK=direct-code-minimal
export TRAJECTORY_REWARD_MODE="${reward_mode}"
export TRAJECTORY_COMPACT_ROUTER_STATE="${TRAJECTORY_COMPACT_ROUTER_STATE:-0}"
export TRAJECTORY_ROUTER_MAX_TOKENS=1600
export TRAJECTORY_ROUTER_MAX_REPAIRS=1
export TRAJECTORY_MAX_EVIDENCE_CHARS=4000
export TRAJECTORY_MAX_ROUTER_ROUNDS=6
export TRAJECTORY_COMPILER_MODEL=gemini-3.5-flash
export TRAJECTORY_EXECUTOR_MODEL=gemini-3.5-flash
export TRAJECTORY_JUDGE_MODEL=gemini-3.5-flash
# Every external request is transmitted by TrackedModel with temperature 0.0.
export TRAJECTORY_API_REQUESTS_PER_SECOND="${TRAJECTORY_API_REQUESTS_PER_SECOND:-0.25}"
export TRAJECTORY_API_MAX_RETRIES="${TRAJECTORY_API_MAX_RETRIES:-8}"
export GRPO_MAX_ROLLOUT_EXCEPTION_RATE="${GRPO_MAX_ROLLOUT_EXCEPTION_RATE:-0.25}"

export GRPO_DATA_DIR="${data_root}/grpo"
export GRPO_CHECKPOINT_ROOT="${checkpoint_root}"
export GRPO_RUN_TAG="${run_tag}"
export GRPO_SEED="${run_seed}"
export GRPO_FINETUNING=lora
export GRPO_TOTAL_STEPS="${FINAL_CODE_ONLY_GRPO_STEPS:-150}"
export TOTAL_EPOCHS=1000
export TRAIN_BATCH_SIZE=8
export PPO_MINI_BATCH_SIZE=8
export ROLLOUT_N=4
export ROLLOUT_TP=1
export ROLLOUT_TEMPERATURE="${ROLLOUT_TEMPERATURE:-0.8}"
export ROLLOUT_TOP_P="${ROLLOUT_TOP_P:-0.95}"
export ACTOR_LR="${ACTOR_LR:-2e-6}"
export MAX_PROMPT_LENGTH=4096
export MAX_RESPONSE_LENGTH=12288
export PPO_MAX_TOKEN_LEN_PER_GPU=16384
export MAX_NUM_BATCHED_TOKENS=8192
export ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.35}"
export USE_FUSED_KERNELS="${USE_FUSED_KERNELS:-True}"
export FUSED_KERNEL_BACKEND="${FUSED_KERNEL_BACKEND:-torch}"
export USE_REMOVE_PADDING=True
export TRAJECTORY_AGENT_WORKERS="${TRAJECTORY_AGENT_WORKERS:-16}"
export VAL_ROLLOUT_N=1
export VAL_ROLLOUT_TEMPERATURE=0.0
export VAL_ROLLOUT_TOP_P=1.0
export VAL_ROLLOUT_DO_SAMPLE=false
export VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-true}"
export TEST_FREQ="${TEST_FREQ:-10}"
export SAVE_FREQ="${SAVE_FREQ:-10}"
# Verl retains the latest two; the watcher hardlinks the best two outside this pool.
export MAX_ACTOR_CHECKPOINTS="${MAX_ACTOR_CHECKPOINTS:-2}"
export LOG_VAL_GENERATIONS="${LOG_VAL_GENERATIONS:-32}"

if [[ "${no_sft}" == 1 ]]; then
  unset SFT_CHECKPOINT_DIR SFT_EXACT_CHECKPOINT
  initialization=raw
else
  export SFT_CHECKPOINT_DIR="${checkpoint}"
  export SFT_EXACT_CHECKPOINT=1
  initialization=lora
fi

printf 'Final code-only GRPO: mode=%s framework=%s initialization=%s reward=%s steps=%s\n' \
  "${mode}" "${TRAJECTORY_FRAMEWORK}" "${initialization}" "${TRAJECTORY_REWARD_MODE}" "${GRPO_TOTAL_STEPS}"
printf 'No thinking=true; compact_router_state=%s; Qwen rollout temperature=%s; Gemini compiler/executor/judge temperature=0.0\n' \
  "${TRAJECTORY_COMPACT_ROUTER_STATE}" "${ROLLOUT_TEMPERATURE}"
printf 'Data=%s\nRun=%s\n' "${data_root}" "${run_dir}"
printf 'TensorBoard: tensorboard --logdir %q --host 0.0.0.0 --port 6006\n' "${run_dir}/tensorboard"

if [[ "${FINAL_CODE_ONLY_GRPO_DRY_RUN:-0}" == "1" ]]; then
  export GRPO_DRY_RUN=1
  _mr_run_grpo_8gpu "${initialization}"
fi
command -v docker >/dev/null || { echo "Docker is required for code execution." >&2; exit 1; }
docker info >/dev/null 2>&1 || { echo "Cannot access Docker." >&2; exit 1; }
docker image inspect "${SYNTHESIS_DOCKER_IMAGE}" >/dev/null 2>&1 || {
  echo "Missing synthesis image ${SYNTHESIS_DOCKER_IMAGE}." >&2
  echo "Build it once with: bash scripts/setup.sh synthesis" >&2
  exit 1
}

embedding_port="${BGE_M3_PORT:-8090}"
embedding_url="http://127.0.0.1:${embedding_port}"
embedding_pid=""
retention_pid=""
mkdir -p "${run_dir}"
if ! curl -fsS "${embedding_url}/health" >/dev/null 2>&1; then
  _mr_serve_embeddings >"${run_dir}/bge-m3.log" 2>&1 &
  embedding_pid="$!"
fi
cleanup() {
  if [[ -n "${retention_pid}" ]]; then
    kill "${retention_pid}" >/dev/null 2>&1 || true
    wait "${retention_pid}" >/dev/null 2>&1 || true
  fi
  if [[ -n "${embedding_pid}" ]]; then
    kill "${embedding_pid}" >/dev/null 2>&1 || true
    wait "${embedding_pid}" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT INT TERM
for _ in $(seq 1 300); do
  curl -fsS "${embedding_url}/health" >/dev/null 2>&1 && break
  [[ -z "${embedding_pid}" || -e "/proc/${embedding_pid}" ]] || {
    echo "BGE-M3 exited; inspect ${run_dir}/bge-m3.log" >&2
    exit 1
  }
  sleep 2
done
curl -fsS "${embedding_url}/health" >/dev/null
export EMBEDDING_MODEL="${BGE_M3_SERVED_NAME:-bge-m3}"
export EMBEDDING_BASE_URL="${embedding_url}/v1"
export EMBEDDING_API_KEY=local
export EMBEDDING_CACHE_PATH="${EMBEDDING_CACHE_PATH:-/mnt/mem_router_checkpoints/embedding/cache/bge-m3-dense.sqlite3}"
export EMBEDDING_CACHE_NAMESPACE="${EMBEDDING_CACHE_NAMESPACE:-BAAI/bge-m3:dense:v1}"

.venv-rl/bin/python -m mem_router.training.retention \
  --run-dir "${run_dir}" \
  --validation-parquet "${validation_parquet}" \
  --best-count 2 \
  --poll-seconds 30 \
  >"${run_dir}/checkpoint-retention.log" 2>&1 &
retention_pid="$!"

set +e
_mr_run_grpo_8gpu "${initialization}"
training_status=$?
set -e
if find "${run_dir}/validation" -maxdepth 1 -type f -name '*.jsonl' -print -quit 2>/dev/null | grep -q .; then
  .venv-rl/bin/python -m mem_router.training.retention \
    --run-dir "${run_dir}" \
    --validation-parquet "${validation_parquet}" \
    --best-count 2 \
    --once || true
fi
exit "${training_status}"
)

_mr_run_grpo_8gpu() (
set -euo pipefail

initialization="${1:-lora}"
if [[ $# -ge 1 ]]; then
  shift
fi
case "${initialization}" in
  raw | lora) ;;
  *)
    echo "Usage: $0 [raw|lora] [verl Hydra overrides ...]" >&2
    exit 2
    ;;
esac

project_root="${MEM_ROUTER_ROOT:?}"
cd "${project_root}"
export GRPO_DATA_DIR="${GRPO_DATA_DIR:-${project_root}/data/verl/multibench_trajectory_grpo}"
if [[ ! -f "${GRPO_DATA_DIR}/train.parquet" || ! -f "${GRPO_DATA_DIR}/validation.parquet" ]]; then
  echo "Missing mixed-benchmark parquet files under ${GRPO_DATA_DIR}." >&2
  echo "Run scripts/train_grpo.sh prepare first." >&2
  exit 1
fi
if [[ -z "${GEMINI_API_KEY:-${LLM_API_KEY:-}}" ]]; then
  echo "Export GEMINI_API_KEY before trajectory GRPO." >&2
  exit 1
fi

export TRAJECTORY_COMPILER_MODEL="${TRAJECTORY_COMPILER_MODEL:-gemini-3.5-flash}"
export TRAJECTORY_EXECUTOR_MODEL="${TRAJECTORY_EXECUTOR_MODEL:-gemini-3.5-flash}"
export TRAJECTORY_JUDGE_MODEL="${TRAJECTORY_JUDGE_MODEL:-gemini-3.5-flash}"
export GRPO_CHECKPOINT_ROOT="${GRPO_CHECKPOINT_ROOT:-/mnt/mem_router_checkpoints/grpo_multibench_self}"
export GRPO_RUN_TAG="${GRPO_RUN_TAG:-multibench-self-gemini35-flash}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-8}"
export PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-8}"
export ROLLOUT_N="${ROLLOUT_N:-4}"
export ROLLOUT_TP="${ROLLOUT_TP:-1}"
export MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-8192}"
export MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-16384}"
export PPO_MAX_TOKEN_LEN_PER_GPU="${PPO_MAX_TOKEN_LEN_PER_GPU:-24576}"
export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-16384}"
export TRAJECTORY_AGENT_WORKERS="${TRAJECTORY_AGENT_WORKERS:-8}"

echo "Mixed-benchmark Qwen3.5-9B trajectory GRPO"
echo "  initialization: ${initialization}"
echo "  data:           ${GRPO_DATA_DIR}"
echo "  compiler:       ${TRAJECTORY_COMPILER_MODEL}"
echo "  executor:       ${TRAJECTORY_EXECUTOR_MODEL}"
echo "  judge:          ${TRAJECTORY_JUDGE_MODEL}"
echo "  rollout_n:      ${ROLLOUT_N}"

_mr_run_verl \
  qwen3.5-9b "${initialization}" \
  "data.dataloader_num_workers=${GRPO_DATALOADER_NUM_WORKERS:-0}" \
  "data.seed=${GRPO_SEED:-42}" \
  "actor_rollout_ref.actor.data_loader_seed=${GRPO_SEED:-42}" \
  "actor_rollout_ref.actor.fsdp_config.seed=${GRPO_SEED:-42}" \
  "+actor_rollout_ref.rollout.engine_kwargs.vllm.seed=${GRPO_SEED:-42}" \
  "+data.apply_chat_template_kwargs.enable_thinking=False" \
  "actor_rollout_ref.rollout.agent.default_agent_loop=multibench_trajectory" \
  "actor_rollout_ref.rollout.agent.agent_loop_config_path=${project_root}/configs/grpo.yaml" \
  "actor_rollout_ref.rollout.agent.num_workers=${TRAJECTORY_AGENT_WORKERS}" \
  "actor_rollout_ref.rollout.val_kwargs.n=${VAL_ROLLOUT_N:-1}" \
  "actor_rollout_ref.rollout.val_kwargs.temperature=${VAL_ROLLOUT_TEMPERATURE:-0.0}" \
  "actor_rollout_ref.rollout.val_kwargs.top_p=${VAL_ROLLOUT_TOP_P:-1.0}" \
  "actor_rollout_ref.rollout.val_kwargs.do_sample=${VAL_ROLLOUT_DO_SAMPLE:-false}" \
  "$@"
)

_mr_run_verl() (
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 qwen3.5-9b {raw|lora} [verl hydra overrides ...]" >&2
  exit 2
fi

model="$1"
sft_method="$2"
shift 2
case "${model}:${sft_method}" in
  qwen3.5-9b:raw|qwen3.5-9b:lora) ;;
  *)
    echo "Unsupported initialization source: ${model}:${sft_method}" >&2
    exit 2
    ;;
esac

project_root="${MEM_ROUTER_ROOT:?}"
cd "${project_root}"
rl_python="${project_root}/.venv-rl/bin/python"
if [[ ! -x "${rl_python}" ]]; then
  echo "Missing .venv-rl. Run: bash scripts/setup.sh training rl" >&2
  exit 1
fi
if [[ ! -d third_party/verl/verl ]]; then
  echo "Missing pinned third_party/verl checkout." >&2
  exit 1
fi
if ! grep -q "Padding does not require fused attention kernels" third_party/verl/verl/utils/attention_utils.py \
  || ! grep -q "calculate_entropy = actor_config.calculate_entropy" third_party/verl/verl/trainer/ppo/ray_trainer.py \
  || ! grep -q "remaps its sleeping weights" third_party/verl/verl/workers/engine_workers.py \
  || ! grep -q "Actor updates can leave large, unused blocks" third_party/verl/verl/workers/engine_workers.py; then
  echo "The pinned Verl checkout is missing the required router GRPO compatibility patch." >&2
  echo "Run: bash scripts/setup.sh training rl" >&2
  exit 1
fi

resolver_args=("${model}" "${sft_method}" --format shell)
if [[ "${sft_method}" == "raw" && ( -n "${SFT_CHECKPOINT_DIR:-}" || "${SFT_EXACT_CHECKPOINT:-0}" == "1" ) ]]; then
  echo "Raw-base GRPO cannot use SFT_CHECKPOINT_DIR or SFT_EXACT_CHECKPOINT." >&2
  exit 2
fi
if [[ -n "${SFT_CHECKPOINT_DIR:-}" ]]; then
  resolver_args+=(--checkpoint-dir "${SFT_CHECKPOINT_DIR}")
fi
if [[ "${SFT_EXACT_CHECKPOINT:-0}" == "1" ]]; then
  resolver_args+=(--exact-checkpoint)
fi
resolved_shell="$("${rl_python}" -m mem_router.training.checkpoints "${resolver_args[@]}")"
eval "${resolved_shell}"

data_dir="${GRPO_DATA_DIR:-${project_root}/data/verl/hotpotqa_router_grpo}"
train_file="${data_dir}/train.parquet"
validation_file="${data_dir}/validation.parquet"
if [[ ! -f "${train_file}" || ! -f "${validation_file}" ]]; then
  echo "Missing GRPO parquet files under ${data_dir}. Run the documented GRPO data-preparation step first." >&2
  exit 1
fi

checkpoint_mount="${SFT_CHECKPOINT_ROOT:-/mnt/mem_router_checkpoints}"
checkpoint_root="${GRPO_CHECKPOINT_ROOT:-${checkpoint_mount}/grpo}"
if [[ "${GRPO_ALLOW_NONLOCAL_OUTPUT:-0}" != "1" ]] && ! mountpoint -q "${checkpoint_mount}"; then
  echo "GRPO requires the Local SSD mount at ${checkpoint_mount}." >&2
  echo "Set GRPO_ALLOW_NONLOCAL_OUTPUT=1 only if GRPO_CHECKPOINT_ROOT is durable and large." >&2
  exit 1
fi

grpo_finetuning="${GRPO_FINETUNING:-lora}"
if [[ "${grpo_finetuning}" != "lora" ]]; then
  echo "This public pipeline supports LoRA GRPO only." >&2
  exit 2
fi

run_tag="${GRPO_RUN_TAG:-m1}"
run_name="${model}-from-${sft_method}-grpo-${grpo_finetuning}-${run_tag}"
run_dir="${checkpoint_root}/${model}/from-${sft_method}/${grpo_finetuning}/hotpotqa-router-grpo-${run_tag}"
mkdir -p "${run_dir}"
chmod 700 "${run_dir}"
export TENSORBOARD_DIR="${TENSORBOARD_DIR:-${run_dir}/tensorboard}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-true}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export NCCL_NET="${GRPO_NCCL_NET:-Socket}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"

n_gpus="${N_GPUS_PER_NODE:-8}"
train_batch_size="${TRAIN_BATCH_SIZE:-16}"
rollout_n="${ROLLOUT_N:-4}"
ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE:-8}"
max_prompt_length="${MAX_PROMPT_LENGTH:-8192}"
max_response_length="${MAX_RESPONSE_LENGTH:-512}"
max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN_PER_GPU:-9216}"
rollout_tp="${ROLLOUT_TP:-2}"
rollout_gpu_memory="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.45}"
total_epochs="${TOTAL_EPOCHS:-1}"
save_freq="${SAVE_FREQ:-5}"
test_freq="${TEST_FREQ:-5}"
val_before_train="${VAL_BEFORE_TRAIN:-true}"
actor_lr="${ACTOR_LR:-3e-6}"

if [[ "${GRPO_SMOKE:-0}" == "1" ]]; then
  train_batch_size="${TRAIN_BATCH_SIZE:-8}"
  ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE:-8}"
  max_prompt_length="${MAX_PROMPT_LENGTH:-2048}"
  max_response_length="${MAX_RESPONSE_LENGTH:-64}"
  max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN_PER_GPU:-2304}"
  save_freq="${SAVE_FREQ:--1}"
  test_freq="${TEST_FREQ:--1}"
  val_before_train="${VAL_BEFORE_TRAIN:-false}"
  export GRPO_TOTAL_STEPS="${GRPO_TOTAL_STEPS:-1}"
fi

total_trajectories=$((train_batch_size * rollout_n))
if (( rollout_n < 2 )); then
  echo "ROLLOUT_N must be at least 2 for GRPO." >&2
  exit 2
fi
if (( train_batch_size % ppo_mini_batch_size != 0 )); then
  echo "PPO_MINI_BATCH_SIZE is measured in prompts and must divide TRAIN_BATCH_SIZE." >&2
  echo "Got PPO_MINI_BATCH_SIZE=${ppo_mini_batch_size} and TRAIN_BATCH_SIZE=${train_batch_size}." >&2
  exit 2
fi
if (( (ppo_mini_batch_size * rollout_n) % n_gpus != 0 )); then
  echo "PPO_MINI_BATCH_SIZE * ROLLOUT_N must be divisible by N_GPUS_PER_NODE." >&2
  exit 2
fi
if (( n_gpus % rollout_tp != 0 )); then
  echo "ROLLOUT_TP must divide N_GPUS_PER_NODE." >&2
  exit 2
fi

model_args=(
  "actor_rollout_ref.model.path=${RESOLVED_MODEL_PATH}"
  "actor_rollout_ref.model.tokenizer_path=${RESOLVED_TOKENIZER_PATH}"
  "actor_rollout_ref.model.trust_remote_code=True"
  "actor_rollout_ref.model.use_remove_padding=${USE_REMOVE_PADDING:-False}"
  "actor_rollout_ref.model.use_fused_kernels=${USE_FUSED_KERNELS:-False}"
  "actor_rollout_ref.model.enable_gradient_checkpointing=True"
  "+actor_rollout_ref.model.override_config.attn_implementation=sdpa"
)
if [[ "${USE_FUSED_KERNELS:-False}" =~ ^([Tt][Rr][Uu][Ee]|1)$ ]]; then
  model_args+=(
    "actor_rollout_ref.model.fused_kernel_options.impl_backend=${FUSED_KERNEL_BACKEND:-torch}"
  )
fi
if [[ "${grpo_finetuning}" == "lora" ]]; then
  if [[ "${sft_method}" == "lora" ]]; then
    model_args+=(
      "actor_rollout_ref.model.lora_adapter_path=${RESOLVED_ADAPTER_PATH}"
      "actor_rollout_ref.model.lora_rank=${RESOLVED_LORA_RANK}"
      "actor_rollout_ref.model.lora_alpha=${RESOLVED_LORA_ALPHA}"
    )
  else
    model_args+=(
      "actor_rollout_ref.model.lora_rank=${GRPO_LORA_RANK:-32}"
      "actor_rollout_ref.model.lora_alpha=${GRPO_LORA_ALPHA:-64}"
      "actor_rollout_ref.model.target_modules=all-linear"
      "actor_rollout_ref.model.exclude_modules='.*(visual|vision_tower|multi_modal_projector).*'"
    )
  fi
fi

data_args=(
  "algorithm.adv_estimator=grpo"
  "algorithm.use_kl_in_reward=False"
  "data.train_files=${train_file}"
  "data.val_files=${validation_file}"
  "data.train_batch_size=${train_batch_size}"
  "data.max_prompt_length=${max_prompt_length}"
  "data.max_response_length=${max_response_length}"
  "data.filter_overlong_prompts=True"
  "data.truncation=error"
  "data.shuffle=True"
)

actor_args=(
  "actor_rollout_ref.actor.optim.lr=${actor_lr}"
  "actor_rollout_ref.actor.ppo_mini_batch_size=${ppo_mini_batch_size}"
  "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1"
  "actor_rollout_ref.actor.use_dynamic_bsz=True"
  "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${max_token_len_per_gpu}"
  "actor_rollout_ref.actor.use_kl_loss=True"
  "actor_rollout_ref.actor.kl_loss_coef=${KL_LOSS_COEF:-0.01}"
  "actor_rollout_ref.actor.kl_loss_type=low_var_kl"
  "actor_rollout_ref.actor.entropy_coeff=${ENTROPY_COEFF:-0.0}"
  "actor_rollout_ref.actor.use_torch_compile=False"
  "actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16"
  "actor_rollout_ref.actor.fsdp_config.param_offload=False"
  "actor_rollout_ref.actor.fsdp_config.optimizer_offload=False"
)

rollout_args=(
  "actor_rollout_ref.rollout.name=vllm"
  "actor_rollout_ref.rollout.tensor_model_parallel_size=${rollout_tp}"
  "actor_rollout_ref.rollout.gpu_memory_utilization=${rollout_gpu_memory}"
  "actor_rollout_ref.rollout.n=${rollout_n}"
  "actor_rollout_ref.rollout.temperature=${ROLLOUT_TEMPERATURE:-1.0}"
  "actor_rollout_ref.rollout.top_p=${ROLLOUT_TOP_P:-1.0}"
  "actor_rollout_ref.rollout.dtype=bfloat16"
  "actor_rollout_ref.rollout.enforce_eager=True"
  "actor_rollout_ref.rollout.free_cache_engine=True"
  "actor_rollout_ref.rollout.enable_chunked_prefill=True"
  "actor_rollout_ref.rollout.enable_prefix_caching=True"
  "actor_rollout_ref.rollout.max_model_len=$((max_prompt_length + max_response_length))"
  "actor_rollout_ref.rollout.max_num_batched_tokens=${MAX_NUM_BATCHED_TOKENS:-16384}"
  "actor_rollout_ref.rollout.load_format=safetensors"
  "actor_rollout_ref.rollout.layered_summon=True"
  "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1"
  "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True"
  "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${max_token_len_per_gpu}"
)

reference_args=(
  "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1"
  "actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True"
  "actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${max_token_len_per_gpu}"
  "actor_rollout_ref.ref.fsdp_config.param_offload=True"
)

reward_args=(
  "reward.custom_reward_function.path=${project_root}/src/mem_router/training/reward.py"
  "reward.custom_reward_function.name=compute_score"
  "reward.num_workers=${REWARD_WORKERS:-8}"
)

trainer_args=(
  "trainer.logger=[console,tensorboard]"
  "trainer.project_name=mem_router_hotpotqa_grpo"
  "trainer.experiment_name=${run_name}"
  "trainer.n_gpus_per_node=${n_gpus}"
  "trainer.nnodes=1"
  "trainer.total_epochs=${total_epochs}"
  "trainer.save_freq=${save_freq}"
  "trainer.test_freq=${test_freq}"
  "trainer.val_before_train=${val_before_train}"
  "trainer.log_val_generations=${LOG_VAL_GENERATIONS:-8}"
  "trainer.default_local_dir=${run_dir}/checkpoints"
  "trainer.rollout_data_dir=${run_dir}/rollouts"
  "trainer.validation_data_dir=${run_dir}/validation"
  "trainer.max_actor_ckpt_to_keep=${MAX_ACTOR_CHECKPOINTS:-3}"
  "trainer.resume_mode=${GRPO_RESUME_MODE:-auto}"
)

extra_args=()
if [[ -n "${GRPO_TOTAL_STEPS:-}" ]]; then
  extra_args+=("trainer.total_training_steps=${GRPO_TOTAL_STEPS}")
fi
if [[ -n "${GRPO_RESUME_FROM_PATH:-}" ]]; then
  extra_args+=("trainer.resume_from_path=${GRPO_RESUME_FROM_PATH}")
fi

echo "model=${model}"
echo "sft_method=${sft_method}"
echo "grpo_finetuning=${grpo_finetuning}"
echo "sft_initialization=${RESOLVED_INITIALIZATION}"
echo "model_path=${RESOLVED_MODEL_PATH}"
echo "adapter_path=${RESOLVED_ADAPTER_PATH:-none}"
echo "train_file=${train_file}"
echo "validation_file=${validation_file}"
echo "run_dir=${run_dir}"
echo "tensorboard=${TENSORBOARD_DIR}"
echo "gpus=${CUDA_VISIBLE_DEVICES}"
echo "train_batch_size=${train_batch_size}"
echo "rollout_n=${rollout_n}"
echo "total_training_steps=${GRPO_TOTAL_STEPS:-derived from epochs}"

# Verl v0.8's main_ppo_sync currently looks up a separate reference worker even
# when LoRA correctly keeps the reference policy inside the actor. The pinned
# release's own LoRA examples use main_ppo, whose ref-in-actor path is sound.
command=(
  "${rl_python}" -m verl.trainer.main_ppo
  "${data_args[@]}"
  "${model_args[@]}"
  "${actor_args[@]}"
  "${rollout_args[@]}"
  "${reference_args[@]}"
  "${reward_args[@]}"
  "${trainer_args[@]}"
  "${extra_args[@]}"
  "$@"
)
if [[ "${GRPO_DRY_RUN:-0}" == "1" ]]; then
  printf '%q ' "${command[@]}"
  printf '\n'
  exit 0
fi
exec "${command[@]}"
)

_mr_run_policy_screen_shard() (
set -euo pipefail

machine="${1:-}"
project_root="${MEM_ROUTER_ROOT:?}"
cd "${project_root}"
# shellcheck disable=SC1091
_mr_synthesis_env
if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi
[[ -n "${GEMINI_API_KEY:-${LLM_API_KEY:-}}" ]] || {
  echo "GEMINI_API_KEY or LLM_API_KEY is required." >&2
  exit 1
}
command -v docker >/dev/null || { echo "Docker is required." >&2; exit 1; }
docker info >/dev/null 2>&1 || { echo "Cannot access Docker." >&2; exit 1; }

screen_root="${FINAL_CODE_ONLY_SCREEN_ROOT:-/mnt/mem_router_checkpoints/prepared_data/final_code_only_ckpt212_pass4_screen1200_seed42}"
checkpoint="${FINAL_CODE_ONLY_CHECKPOINT:-/mnt/mem_router_checkpoints/sft_direct_compose_final/neutral_direct_v1_full_sixbench_code_only_seed42/checkpoint-212}"
summary="${screen_root}/summary.json"
[[ -s "${summary}" ]] || { echo "Missing screen summary: ${summary}" >&2; exit 1; }
machine_count="$(jq -r .machines "${summary}")"
[[ "${machine_count}" =~ ^[1-9][0-9]*$ ]] || {
  echo "Invalid machine count in ${summary}: ${machine_count}" >&2
  exit 1
}
[[ "${machine}" =~ ^[1-9][0-9]*$ ]] && (( machine <= machine_count )) || {
  echo "Usage: $0 MACHINE_ID, where 1 <= MACHINE_ID <= ${machine_count}" >&2
  exit 2
}
manifest="${screen_root}/shards/machine-${machine}.questions.jsonl"
output_dir="${screen_root}/results/machine-${machine}"
[[ -s "${manifest}" ]] || { echo "Missing screen shard: ${manifest}" >&2; exit 1; }
for name in adapter_model.safetensors adapter_config.json; do
  [[ -s "${checkpoint}/${name}" ]] || {
    echo "Missing checkpoint file: ${checkpoint}/${name}" >&2
    exit 1
  }
done

compact_state="${TRAJECTORY_COMPACT_ROUTER_STATE:-0}"
expected_compact="$(jq -r '.policy.compact_router_state // false' "${summary}")"
[[ "${expected_compact}" == "true" ]] && expected_compact=1 || expected_compact=0
[[ "${compact_state}" == "${expected_compact}" ]] || {
  echo "Compact prompt mismatch: summary=${expected_compact}, runtime=${compact_state}" >&2
  exit 1
}
adapter_sha="$(sha256sum "${checkpoint}/adapter_model.safetensors" | awk '{print $1}')"
config_sha="$(sha256sum "${checkpoint}/adapter_config.json" | awk '{print $1}')"
expected_adapter_sha="$(jq -r '.policy.checkpoint_adapter_sha256 // empty' "${summary}")"
expected_config_sha="$(jq -r '.policy.checkpoint_config_sha256 // empty' "${summary}")"
[[ -n "${expected_adapter_sha}" && "${adapter_sha}" == "${expected_adapter_sha}" ]] || {
  echo "Checkpoint adapter hash does not match screen summary." >&2
  exit 1
}
[[ -n "${expected_config_sha}" && "${config_sha}" == "${expected_config_sha}" ]] || {
  echo "Checkpoint config hash does not match screen summary." >&2
  exit 1
}
manifest_sha="$(sha256sum "${manifest}" | awk '{print $1}')"
expected_manifest_sha="$(jq -r --arg machine "${machine}" '.shards[$machine].sha256' "${summary}")"
[[ "${manifest_sha}" == "${expected_manifest_sha}" ]] || {
  echo "Machine-${machine} shard hash does not match screen summary." >&2
  exit 1
}

embedding_port="${BGE_M3_PORT:-8090}"
embedding_url="http://127.0.0.1:${embedding_port}"
embedding_pid=""
mkdir -p "${output_dir}"
{
  printf 'git_commit %s\n' "$(git rev-parse HEAD)"
  printf 'screen_method %s\n' "$(jq -r .method "${summary}")"
  printf 'screen_candidates_sha256 %s\n' "$(jq -r .candidates.sha256 "${summary}")"
  printf 'screen_validation_sha256 %s\n' "$(jq -r .validation.sha256 "${summary}")"
  printf 'policy_name %s\n' "$(jq -r '.policy.name // "legacy"' "${summary}")"
  printf 'compact_router_state %s\n' "${compact_state}"
  printf 'checkpoint_adapter_sha256 %s\n' "${adapter_sha}"
  printf 'checkpoint_config_sha256 %s\n' "${config_sha}"
  printf 'qwen_sampling temperature=%s top_p=%s thinking=0\n' \
    "${FINAL_SCREEN_ROUTER_TEMPERATURE:-0.8}" "${FINAL_SCREEN_ROUTER_TOP_P:-0.95}"
  printf 'gemini models=gemini-3.5-flash temperature=0.0\n'
  printf 'router_limits tokens=%s repairs=1 evidence_chars=4000 rounds=6\n' \
    "${TRAJECTORY_ROUTER_MAX_TOKENS:-1600}"
  sha256sum \
    src/mem_router/policy/compact.py \
    src/mem_router/runtime/tools.py \
    src/mem_router/evaluation/policy.py
} >"${output_dir}/runtime.sha256"
if [[ "${FINAL_SCREEN_PREFLIGHT_ONLY:-0}" == "1" ]]; then
  echo "Preflight passed: machine=${machine}/${machine_count}"
  echo "Policy=$(jq -r '.policy.name // "legacy"' "${summary}") compact_router_state=${compact_state}"
  echo "Checkpoint adapter sha256=${adapter_sha}"
  cat "${output_dir}/runtime.sha256"
  exit 0
fi
if ! curl -fsS "${embedding_url}/health" >/dev/null 2>&1; then
  _mr_serve_embeddings >"${output_dir}/bge-m3.log" 2>&1 &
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
  [[ -z "${embedding_pid}" || -e "/proc/${embedding_pid}" ]] || {
    echo "BGE-M3 exited; inspect ${output_dir}/bge-m3.log" >&2
    exit 1
  }
  sleep 2
done
curl -fsS "${embedding_url}/health" >/dev/null

export EMBEDDING_MODEL="${BGE_M3_SERVED_NAME:-bge-m3}"
export EMBEDDING_BASE_URL="${embedding_url}/v1"
export EMBEDDING_API_KEY=local
export EMBEDDING_CACHE_PATH="${EMBEDDING_CACHE_PATH:-/mnt/mem_router_checkpoints/embedding/cache/bge-m3-dense.sqlite3}"
export EMBEDDING_CACHE_NAMESPACE="${EMBEDDING_CACHE_NAMESPACE:-BAAI/bge-m3:dense:v1}"
export SFT_CHECKPOINT_DIR="${checkpoint}"
export SFT_EXACT_CHECKPOINT=1
export EVAL_MANIFEST="${manifest}"
export EVAL_LIMIT=0
export EVAL_OUTPUT_DIR="${output_dir}"
export EVAL_OUTPUT_NAME=pass4
# GPU 7 serves BGE-M3; run seven independent router engines on GPUs 0-6.
export EVAL_CUDA_VISIBLE_DEVICES="${EVAL_CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6}"
export EVAL_WORKERS_PER_GPU="${FINAL_SCREEN_WORKERS_PER_GPU:-3}"
# Two machines at the default 4 RPS each preserve an aggregate 8 RPS budget.
export EVAL_TOTAL_REQUESTS_PER_SECOND="${FINAL_SCREEN_RPS_PER_MACHINE:-4}"
export EVAL_SAMPLES_PER_EXAMPLE=4
export EVAL_ROUTER_ENABLE_THINKING=0
export EVAL_ROUTER_TEMPERATURE="${FINAL_SCREEN_ROUTER_TEMPERATURE:-0.8}"
export EVAL_ROUTER_TOP_P="${FINAL_SCREEN_ROUTER_TOP_P:-0.95}"
export EVAL_MAX_MODEL_LEN=32768
export EVAL_OMIT_GOLDEN_ANSWER=1
export EVAL_RETRY_ERRORS=1
export TRAJECTORY_FRAMEWORK=direct-code-minimal
export TRAJECTORY_COMPACT_ROUTER_STATE="${compact_state}"
export TRAJECTORY_ROUTER_MAX_TOKENS="${TRAJECTORY_ROUTER_MAX_TOKENS:-1600}"
export TRAJECTORY_ROUTER_MAX_REPAIRS=1
export TRAJECTORY_MAX_EVIDENCE_CHARS=4000
export TRAJECTORY_MAX_ROUTER_ROUNDS=6
export TRAJECTORY_COMPILER_MODEL=gemini-3.5-flash
export TRAJECTORY_EXECUTOR_MODEL=gemini-3.5-flash
export TRAJECTORY_JUDGE_MODEL=gemini-3.5-flash

echo "Code-only pass@4 screen: machine=${machine}/${machine_count}"
echo "Policy=$(jq -r '.policy.name // "legacy"' "${summary}") compact_router_state=${compact_state}"
echo "Checkpoint adapter sha256=${adapter_sha}"
echo "Qwen temperature=${EVAL_ROUTER_TEMPERATURE}; Gemini compiler/executor/judge temperature=0.0"
echo "Manifest=${manifest} output=${output_dir}/pass4.jsonl"
_mr_evaluate_policy_8gpu qwen3.5-9b lora
)


_mr_export_grpo_checkpoint() (
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 GRPO_GLOBAL_STEP_DIR OUTPUT_HF_DIR" >&2
  exit 2
fi
project_root="${MEM_ROUTER_ROOT:?}"
cd "${project_root}"
checkpoint="$1"
output="$2"
actor="${checkpoint}/actor"
[[ -s "${actor}/fsdp_config.json" ]] || {
  echo "Missing FSDP actor checkpoint: ${actor}" >&2
  exit 1
}
if [[ -s "${output}/config.json" ]] && compgen -G "${output}/model*.safetensors" >/dev/null; then
  echo "Merged Hugging Face model already exists: ${output}"
  exit 0
fi
mkdir -p "$(dirname "${output}")"
echo "Merging ${actor} into ${output}; allow roughly 40 GB CPU RAM."
PYTHONPATH="${project_root}/third_party/verl${PYTHONPATH:+:${PYTHONPATH}}" \
  .venv-rl/bin/python -m verl.model_merger merge \
    --backend fsdp \
    --local_dir "${actor}" \
    --target_dir "${output}" \
    --use_cpu_initialization
[[ -s "${output}/config.json" ]] || {
  echo "Merge finished without config.json: ${output}" >&2
  exit 1
}
compgen -G "${output}/model*.safetensors" >/dev/null || {
  echo "Merge finished without model safetensors: ${output}" >&2
  exit 1
}
)
