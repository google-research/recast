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

_mr_evaluate_main() (
set -euo pipefail

reward="${1:-}"
step="${2:-}"
explicit_checkpoint="${3:-}"
case "${reward}" in
  accuracy)
    variant=filtered_binary
    label=accuracy
    ;;
  light-shaped)
    variant=filtered_shaped
    label=light-shaped
    ;;
  evidence-aware)
    variant=filtered_evidence_aware
    label=evidence-aware
    ;;
  *)
    echo "Usage: $0 {accuracy|light-shaped|evidence-aware} STEP [CHECKPOINT_PATH]" >&2
    exit 2
    ;;
esac
[[ "${step}" =~ ^[1-9][0-9]*$ ]] || {
  echo "STEP must be a positive integer." >&2
  exit 2
}

matrix="${FINAL_COMPACT_REWARD_MATRIX_ROOT:-/mnt/mem_router_checkpoints/prepared_data/final_compact_grpo_reward_screen_seed42}"
sft_root="${SIXBENCH_COMPACT_SFT_OUTPUT_DIR:-/mnt/mem_router_checkpoints/sft/compact_router_state_full_sixbench_seed42}"
selection="${COMPACT_SFT_SELECTION_MANIFEST:-${sft_root}/selected_external_checkpoint.json}"
sft_checkpoint="${FINAL_COMPACT_SFT_CHECKPOINT:-$(jq -r .selected_checkpoint "${selection}")}"
run="/mnt/mem_router_checkpoints/grpo_code_only_final/qwen3.5-9b/from-lora/lora/hotpotqa-router-grpo-final-code-only-compact-filtered-${label}-seed42"

if [[ -n "${explicit_checkpoint}" ]]; then
  checkpoint="${explicit_checkpoint}"
elif [[ -d "${run}/protected_best/global_step_${step}" ]]; then
  checkpoint="${run}/protected_best/global_step_${step}"
else
  checkpoint="${run}/checkpoints/global_step_${step}"
fi

export TRAJECTORY_COMPACT_ROUTER_STATE=1
export FINAL_CODE_ONLY_TRAIN_PARQUET="${matrix}/${variant}/grpo/train.parquet"
export FINAL_CODE_ONLY_SFT_CHECKPOINT="${sft_checkpoint}"
export FINAL_CODE_ONLY_GRPO_TEST_CHECKPOINT="${checkpoint}"
export FINAL_CODE_ONLY_GRPO_TEST_STEP="${step}"
export FINAL_CODE_ONLY_TEST_EVAL_ROOT="${FINAL_CODE_ONLY_TEST_EVAL_ROOT:-/mnt/mem_router_checkpoints/evaluations/final_compact_sealed_test/${label}_step${step}}"

echo "Compact held-out evaluation: reward=${label} step=${step} checkpoint=${checkpoint}"
_mr_evaluate_grpo_checkpoint
)

_mr_evaluate_grpo_only() (
set -euo pipefail

flavor="${1:-}"
if [[ "${flavor}" =~ ^[1-9][0-9]*$ ]]; then
  step="${flavor}"
  flavor=clean
  explicit_checkpoint="${2:-}"
else
  step="${2:-}"
  explicit_checkpoint="${3:-}"
fi
[[ "${step}" =~ ^[1-9][0-9]*$ ]] || {
  echo "Usage: $0 [clean|filtered-light-shaped|legacy-binary] STEP [CHECKPOINT_PATH]" >&2
  exit 2
}
case "${flavor}" in
  clean | unfiltered-light-shaped)
    variant=no_sft_unfiltered_shaped
    slug=compact-no-sft-unfiltered-light-shaped
    matrix_root="${FINAL_COMPACT_REWARD_MATRIX_ROOT:-/mnt/mem_router_checkpoints/prepared_data/final_compact_grpo_reward_screen_seed42}"
    ;;
  filtered-light-shaped)
    variant=no_sft_filtered_shaped
    slug=compact-no-sft-filtered-light-shaped
    matrix_root="${FINAL_COMPACT_REWARD_MATRIX_ROOT:-/mnt/mem_router_checkpoints/prepared_data/final_compact_grpo_reward_screen_seed42}"
    ;;
  legacy-binary)
    variant=no_sft_binary
    slug=no_sft_binary
    matrix_root="${FINAL_CODE_ONLY_GRPO_MATRIX_ROOT:-/mnt/mem_router_checkpoints/prepared_data/final_code_only_grpo_matrix_seed42}"
    ;;
  *)
    echo "Unknown GRPO-only flavor: ${flavor}" >&2
    exit 2
    ;;
esac
run="${FINAL_GRPO_ONLY_RUN_DIR:-/mnt/mem_router_checkpoints/grpo_code_only_final/qwen3.5-9b/from-raw/lora/hotpotqa-router-grpo-final-code-only-${slug}-seed42}"
if [[ -n "${explicit_checkpoint}" ]]; then
  checkpoint="${explicit_checkpoint}"
elif [[ -d "${run}/protected_best/global_step_${step}" ]]; then
  checkpoint="${run}/protected_best/global_step_${step}"
else
  checkpoint="${run}/checkpoints/global_step_${step}"
fi
export TRAJECTORY_COMPACT_ROUTER_STATE=1
export FINAL_CODE_ONLY_TRAIN_PARQUET="${FINAL_GRPO_ONLY_TRAIN_PARQUET:-${matrix_root}/${variant}/grpo/train.parquet}"
export FINAL_CODE_ONLY_GRPO_TEST_CHECKPOINT="${checkpoint}"
export FINAL_CODE_ONLY_GRPO_TEST_STEP="${step}"
export FINAL_CODE_ONLY_TEST_EVAL_ROOT="${FINAL_GRPO_ONLY_EVAL_ROOT:-/mnt/mem_router_checkpoints/evaluations/final_compact_sealed_test/grpo_only_${flavor}_step${step}}"
printf 'Compact GRPO-only evaluation: flavor=%s step=%s checkpoint=%s\n' "${flavor}" "${step}" "${checkpoint}"
_mr_evaluate_grpo_checkpoint raw
)

_mr_evaluate_training_ablation() (
set -euo pipefail

if [[ $# -ne 1 || ! "$1" =~ ^(sft|raw)$ ]]; then
  echo "Usage: $0 {sft|raw}" >&2
  exit 2
fi

target="$1"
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
if pgrep -f '[v]erl.trainer.main_ppo' >/dev/null; then
  echo "A VERL process is using the GPUs." >&2
  exit 1
fi

test_root="${FINAL_CODE_ONLY_FRESH_TEST_ROOT:-/mnt/mem_router_checkpoints/prepared_data/final_code_only_fresh_test300_seed20260816}"
manifest="${FINAL_CODE_ONLY_TEST_MANIFEST:-${test_root}/fresh_test.questions.jsonl}"
sft_root="${SIXBENCH_COMPACT_SFT_OUTPUT_DIR:-/mnt/mem_router_checkpoints/sft/compact_router_state_full_sixbench_seed42}"
sft_selection="${COMPACT_SFT_SELECTION_MANIFEST:-${sft_root}/selected_external_checkpoint.json}"
sft_checkpoint="${FINAL_COMPACT_SFT_CHECKPOINT:-}"
eval_root="${FINAL_CODE_ONLY_TEST_EVAL_ROOT:-/mnt/mem_router_checkpoints/evaluations/final_compact_sealed_test}"
output_dir="${eval_root}/${target}_compact"

if [[ "${target}" == "sft" && -z "${sft_checkpoint}" ]]; then
  [[ -s "${sft_selection}" ]] || {
    echo "Missing compact SFT checkpoint selection: ${sft_selection}" >&2
    exit 1
  }
  sft_checkpoint="$(jq -r .selected_checkpoint "${sft_selection}")"
fi
[[ -s "${manifest}" ]] || { echo "Missing evaluation manifest: ${manifest}" >&2; exit 1; }
if [[ "${target}" == "sft" ]]; then
  [[ -s "${sft_checkpoint}/adapter_model.safetensors" ]] || {
    echo "Missing SFT adapter: ${sft_checkpoint}" >&2
    exit 1
  }
fi
mkdir -p "${output_dir}"

embedding_port="${BGE_M3_PORT:-8090}"
embedding_url="http://127.0.0.1:${embedding_port}"
embedding_pid=""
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
export EVAL_MANIFEST="${manifest}"
export EVAL_LIMIT="${FINAL_CODE_ONLY_TEST_LIMIT:-300}"
export EVAL_OUTPUT_DIR="${output_dir}"
export EVAL_OUTPUT_NAME="${FINAL_CODE_ONLY_TEST_OUTPUT_NAME:-fresh_test_300}"
export EVAL_CUDA_VISIBLE_DEVICES="${EVAL_CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export EVAL_WORKERS_PER_GPU="${EVAL_WORKERS_PER_GPU:-2}"
export EVAL_TOTAL_REQUESTS_PER_SECOND="${EVAL_TOTAL_REQUESTS_PER_SECOND:-2.5}"
export EVAL_ROUTER_ENABLE_THINKING=0
export EVAL_ROUTER_TEMPERATURE=0.0
export EVAL_ROUTER_TOP_P=1.0
export EVAL_MAX_MODEL_LEN=32768
export EVAL_OMIT_GOLDEN_ANSWER=1
export EVAL_RETRY_ERRORS=1
export TRAJECTORY_FRAMEWORK=direct-code-minimal
export TRAJECTORY_COMPACT_ROUTER_STATE=1
export TRAJECTORY_REWARD_MODE=binary
export TRAJECTORY_ROUTER_MAX_TOKENS=1600
export TRAJECTORY_ROUTER_MAX_REPAIRS=1
export TRAJECTORY_MAX_EVIDENCE_CHARS=4000
export TRAJECTORY_MAX_ROUTER_ROUNDS=6
export TRAJECTORY_COMPILER_MODEL=gemini-3.5-flash
export TRAJECTORY_EXECUTOR_MODEL=gemini-3.5-flash
export TRAJECTORY_JUDGE_MODEL=gemini-3.5-flash
export TRAJECTORY_API_MAX_RETRIES="${TRAJECTORY_API_MAX_RETRIES:-8}"

method=raw
if [[ "${target}" == "sft" ]]; then
  export SFT_CHECKPOINT_DIR="${sft_checkpoint}"
  export SFT_EXACT_CHECKPOINT=1
  method=lora
else
  unset SFT_CHECKPOINT_DIR SFT_EXACT_CHECKPOINT
fi

echo "Evaluating ${target} policy on 300 sealed held-out examples"
_mr_evaluate_policy_8gpu qwen3.5-9b "${method}"
)

_mr_evaluate_baseline() (
set -euo pipefail

baseline="${1:-}"
case "${baseline}" in
  direct|long_context|standard_rag|ir_cot|interact_rag|primitive_only) ;;
  *)
    echo "Usage: $0 {direct|long_context|standard_rag|ir_cot|interact_rag|primitive_only}" >&2
    exit 2
    ;;
esac

project_root="${MEM_ROUTER_ROOT:?}"
cd "${project_root}"
rl_python="${project_root}/.venv-rl/bin/python"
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

if [[ "${baseline}" == "ir_cot" ]]; then
  if ! "${rl_python}" -c 'import spacy; spacy.load("en_core_web_sm"); import mem_router.baselines.ircot' >/dev/null 2>&1; then
    echo "IRCoT requires spaCy sentence segmentation." >&2
    echo "Run: bash scripts/setup.sh ircot" >&2
    exit 1
  fi
fi

test_root="${FINAL_BASELINE_TEST_ROOT:-/mnt/mem_router_checkpoints/prepared_data/final_code_only_fresh_test300_seed20260816}"
test_manifest="${FINAL_BASELINE_MANIFEST:-${test_root}/fresh_test.questions.jsonl}"
output_root="${FINAL_BASELINE_OUTPUT_ROOT:-/mnt/mem_router_checkpoints/evaluations/final_inference_baselines}"
output_name="${baseline}"
if [[ "${baseline}" == "ir_cot" ]]; then
  output_name="ir_cot_official_zero_shot"
elif [[ "${baseline}" == "interact_rag" ]]; then
  output_name="interact_rag_training_free_matched"
fi
output_dir="${output_root}/${output_name}"
[[ -s "${test_manifest}" ]] || {
  echo "Missing baseline manifest: ${test_manifest}" >&2
  exit 1
}
mkdir -p "${output_dir}"

resolved_shell="$("${rl_python}" -m mem_router.training.checkpoints qwen3.5-9b raw --format shell)"
eval "${resolved_shell}"

embedding_pid=""
embedding_port="${BGE_M3_PORT:-8090}"
embedding_url="http://127.0.0.1:${embedding_port}"
needs_embedding=0
case "${baseline}" in
  standard_rag|ir_cot|interact_rag|primitive_only) needs_embedding=1 ;;
esac
if (( needs_embedding )); then
  if ! curl -fsS "${embedding_url}/health" >/dev/null 2>&1; then
    BGE_M3_CUDA_VISIBLE_DEVICES="${BGE_M3_CUDA_VISIBLE_DEVICES:-7}" \
      _mr_serve_embeddings \
      >"${output_dir}/bge-m3.log" 2>&1 &
    embedding_pid="$!"
  fi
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
fi

cleanup() {
  if [[ -n "${embedding_pid}" ]]; then
    kill "${embedding_pid}" >/dev/null 2>&1 || true
    wait "${embedding_pid}" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT INT TERM

export TRAJECTORY_COMPILER_MODEL=gemini-3.5-flash
export TRAJECTORY_EXECUTOR_MODEL=gemini-3.5-flash
export TRAJECTORY_JUDGE_MODEL=gemini-3.5-flash
export TRAJECTORY_EXECUTOR_MAX_TOKENS="${TRAJECTORY_EXECUTOR_MAX_TOKENS:-800}"
export TRAJECTORY_ROUTER_MAX_TOKENS="${TRAJECTORY_ROUTER_MAX_TOKENS:-1600}"
export TRAJECTORY_ROUTER_MAX_REPAIRS=1
export BASELINE_INTERACT_MAX_REPAIRS="${BASELINE_INTERACT_MAX_REPAIRS:-1}"
export TRAJECTORY_MAX_EVIDENCE_CHARS="${TRAJECTORY_MAX_EVIDENCE_CHARS:-4000}"
export TRAJECTORY_MAX_ROUTER_ROUNDS="${TRAJECTORY_MAX_ROUTER_ROUNDS:-6}"
export TRAJECTORY_API_MAX_RETRIES="${TRAJECTORY_API_MAX_RETRIES:-8}"
export EVAL_ROUTER_ENABLE_THINKING=0
export EVAL_ROUTER_TEMPERATURE=0.0
export EVAL_ROUTER_TOP_P=1.0
export EVAL_BASELINE_MAX_INPUT_TOKENS="${EVAL_BASELINE_MAX_INPUT_TOKENS:-16384}"

if [[ "${baseline}" == "ir_cot" || "${baseline}" == "interact_rag" || "${baseline}" == "primitive_only" ]]; then
  if pgrep -f '[v]erl.trainer.main_ppo' >/dev/null; then
    echo "A VERL process is using the GPUs." >&2
    exit 1
  fi
  export EVAL_BASELINE_MODE="${baseline}"
  export EVAL_MANIFEST="${test_manifest}"
  export EVAL_LIMIT="${FINAL_BASELINE_LIMIT:-300}"
  export EVAL_OUTPUT_DIR="${output_dir}"
  export EVAL_OUTPUT_NAME="${FINAL_BASELINE_OUTPUT_NAME:-fresh_test_300}"
  # GPU 7 hosts BGE-M3; raw Qwen is sharded independently on GPUs 0-6.
  export EVAL_CUDA_VISIBLE_DEVICES="${EVAL_CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6}"
  export EVAL_WORKERS_PER_GPU="${EVAL_WORKERS_PER_GPU:-3}"
  export EVAL_TOTAL_REQUESTS_PER_SECOND="${EVAL_TOTAL_REQUESTS_PER_SECOND:-6}"
  # Controller baselines carry structured metadata, evidence, and execution
  # feedback across rounds. Their state can legitimately exceed the
  # 16k launch default even though each individual router response is capped
  # at 1,600 tokens. Qwen3.5-9B natively supports 262k; 64k avoids false
  # pipeline errors while remaining well within the per-GPU KV budget.
  if [[ -z "${EVAL_MAX_MODEL_LEN:-}" ]]; then
    if [[ "${baseline}" == "primitive_only" ]]; then
      EVAL_MAX_MODEL_LEN=65536
    else
      EVAL_MAX_MODEL_LEN=16384
    fi
  fi
  export EVAL_MAX_MODEL_LEN
  export EVAL_OMIT_GOLDEN_ANSWER=1
  export EVAL_RETRY_ERRORS=1
  _mr_evaluate_policy_8gpu qwen3.5-9b raw
  exit 0
fi

retry_args=()
[[ "${EVAL_RETRY_ERRORS:-1}" == "1" ]] && retry_args+=(--retry-errors)
omit_args=()
[[ "${EVAL_OMIT_GOLDEN_ANSWER:-1}" == "1" ]] && omit_args+=(--omit-golden-answer)
"${rl_python}" -m mem_router.baselines.evaluate \
  --baseline "${baseline}" \
  --manifest "${test_manifest}" \
  --output "${output_dir}/${FINAL_BASELINE_OUTPUT_NAME:-fresh_test_300}.jsonl" \
  --summary-output "${output_dir}/${FINAL_BASELINE_OUTPUT_NAME:-fresh_test_300}.summary.json" \
  --tokenizer "${RESOLVED_MODEL_PATH}" \
  --max-input-tokens "${EVAL_BASELINE_MAX_INPUT_TOKENS}" \
  --limit "${FINAL_BASELINE_LIMIT:-300}" \
  --workers "${EVAL_WORKERS:-16}" \
  --requests-per-second "${EVAL_TOTAL_REQUESTS_PER_SECOND:-6}" \
  "${retry_args[@]}" \
  "${omit_args[@]}"
)

_mr_verify_reproduction() (
set -euo pipefail

phase="${1:-all}"
case "${phase}" in
  offline|dataset|sft|grpo|evaluation|all) ;;
  *) echo "Usage: $0 {offline|dataset|sft|grpo|evaluation|all}" >&2; exit 2 ;;
esac

root="${MEM_ROUTER_ROOT:?}"
cd "${root}"
export PYTHONPATH="${root}/src:${root}/third_party/ircot${PYTHONPATH:+:${PYTHONPATH}}"
lightweight_python="${VERIFY_PYTHON:-${root}/.venv/bin/python}"
rl_python="${VERIFY_RL_PYTHON:-${root}/.venv-rl/bin/python}"
[[ -x "${lightweight_python}" ]] || {
  echo "Missing lightweight environment. Run: bash scripts/setup.sh base" >&2
  exit 1
}

run_group() {
  local name="$1"
  local group_python="$2"
  shift 2
  if [[ "${phase}" == all || "${phase}" == "${name}" ]]; then
    echo "== ${name} verification =="
    [[ -x "${group_python}" ]] || {
      echo "Missing environment for ${name}. Run: bash scripts/setup.sh base_training rl" >&2
      exit 1
    }
    "${group_python}" -m pytest -q "$@"
  fi
}

run_group offline "${lightweight_python}" \
  tests/runtime/test_offline.py \
  tests/data/test_manifest.py \
  tests/runtime/test_direct_code_minimal.py \
  tests/runtime/test_direct_compose_minimal.py \
  tests/runtime/test_external_temperature.py \
  tests/runtime/test_router_collection_controls.py

run_group dataset "${lightweight_python}" \
  tests/data/test_prepare_collection.py \
  tests/data/test_extend_validation.py \
  tests/data/test_table_qa_benchmarks.py \
  tests/data/test_extended_adapters.py \
  tests/data/test_generalization.py

run_group sft "${rl_python}" \
  tests/data/test_llamafactory_export.py \
  tests/data/test_compact_sft.py \
  tests/data/test_prepare_sft_data.py

run_group grpo "${rl_python}" \
  tests/training/test_grpo.py \
  tests/training/test_grpo_workflows.py \
  tests/training/test_reward_screen.py \
  tests/training/test_policy_screen.py \
  tests/training/test_summarize_grpo_validation.py

run_group evaluation "${rl_python}" \
  tests/evaluation/test_final_baselines.py \
  tests/evaluation/test_compiler_swap.py \
  tests/evaluation/test_policy_summary.py \
  tests/runtime/test_embedding_cache.py

if [[ "${VERIFY_ARTIFACTS:-0}" == 1 && ("${phase}" == all || "${phase}" == grpo || "${phase}" == sft) ]]; then
  sft_python="${root}/.venv-sft/bin/python"
  [[ -x "${rl_python}" && -x "${sft_python}" ]] || {
    echo "Artifact preflight requires bash scripts/setup.sh training all." >&2
    exit 1
  }
  matrix="${FINAL_CODE_ONLY_GRPO_MATRIX_ROOT:-/mnt/mem_router_checkpoints/prepared_data/final_code_only_grpo_matrix_seed42}"
  "${rl_python}" -m mem_router.training.experiments audit \
    --data-root "${matrix}/filtered_binary"
  if [[ "${phase}" == all || "${phase}" == sft ]]; then
    SFT_DRY_RUN=1 _mr_run_sft
  fi
  if [[ "${phase}" == all || "${phase}" == grpo ]]; then
    GEMINI_API_KEY=preflight-only FINAL_CODE_ONLY_GRPO_DRY_RUN=1 \
      _mr_run_grpo_variant filtered_binary
    GEMINI_API_KEY=preflight-only FINAL_CODE_ONLY_GRPO_DRY_RUN=1 \
      _mr_run_grpo accuracy
  fi
fi

if [[ "${phase}" == all || "${phase}" == evaluation ]]; then
  "${rl_python}" -m mem_router.baselines.evaluate --help >/dev/null
fi

echo "Verification complete: ${phase}"
)

_mr_synthesis_env() {
# Source this file before DAcode collection or evaluation. These settings only
# change the generated-code container; the router action schema is unchanged.
export SYNTHESIS_DOCKER_IMAGE="${SYNTHESIS_DOCKER_IMAGE:-adaptive-router-synthesis:latest}"
export SYNTHESIS_DOCKER_CPUS="${SYNTHESIS_DOCKER_CPUS:-2}"
export SYNTHESIS_DOCKER_MEMORY="${SYNTHESIS_DOCKER_MEMORY:-4g}"
export SYNTHESIS_DOCKER_PIDS_LIMIT="${SYNTHESIS_DOCKER_PIDS_LIMIT:-256}"
export SYNTHESIS_DOCKER_TMPFS="${SYNTHESIS_DOCKER_TMPFS:-512m}"
export SYNTHESIS_DOCKER_TIMEOUT_SECONDS="${SYNTHESIS_DOCKER_TIMEOUT_SECONDS:-300}"
export TRAJECTORY_COMPILER_MAX_TOKENS="${TRAJECTORY_COMPILER_MAX_TOKENS:-16384}"
export TRAJECTORY_EXECUTOR_MAX_TOKENS="${TRAJECTORY_EXECUTOR_MAX_TOKENS:-8192}"
export TRAJECTORY_COMPILER_REASONING_EFFORT="${TRAJECTORY_COMPILER_REASONING_EFFORT:-low}"
export TRAJECTORY_EXECUTOR_REASONING_EFFORT="${TRAJECTORY_EXECUTOR_REASONING_EFFORT:-low}"
export TRAJECTORY_JUDGE_REASONING_EFFORT="${TRAJECTORY_JUDGE_REASONING_EFFORT:-low}"
export SYNTHESIS_RUNTIME_DESCRIPTION="${SYNTHESIS_RUNTIME_DESCRIPTION:-Python 3.11 with pandas, NumPy, SciPy, scikit-learn, statsmodels, XGBoost, matplotlib, seaborn, Plotly, DuckDB, OpenPyXL, PyYAML, PyArrow, BigQuery/db-dtypes, Snowflake connector, tabulate, and the standard library}"
}

_mr_serve_embeddings() (
set -euo pipefail

project_root="${MEM_ROUTER_ROOT:?}"
cd "${project_root}"

model="${BGE_M3_MODEL:-BAAI/bge-m3}"
served_name="${BGE_M3_SERVED_NAME:-bge-m3}"
port="${BGE_M3_PORT:-8090}"
export CUDA_VISIBLE_DEVICES="${BGE_M3_CUDA_VISIBLE_DEVICES:-7}"
export HF_HOME="${BGE_M3_HF_HOME:-/mnt/mem_router_checkpoints/embedding/models/huggingface}"
mkdir -p "${HF_HOME}"

exec .venv-rl/bin/python -m vllm.entrypoints.cli.main serve "${model}" \
  --host 127.0.0.1 \
  --port "${port}" \
  --served-model-name "${served_name}" \
  --runner pooling \
  --dtype float16 \
  --max-model-len "${BGE_M3_MAX_MODEL_LEN:-8192}" \
  --gpu-memory-utilization "${BGE_M3_GPU_MEMORY_UTILIZATION:-0.12}" \
  --enforce-eager
)

_mr_evaluate_policy() (
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 qwen3.5-9b {raw|lora}" >&2
  exit 2
fi
model="$1"
sft_method="$2"
project_root="${MEM_ROUTER_ROOT:?}"
cd "${project_root}"
rl_python="${project_root}/.venv-rl/bin/python"
if [[ -z "${GEMINI_API_KEY:-${LLM_API_KEY:-}}" ]]; then
  echo "Export GEMINI_API_KEY before evaluation." >&2
  exit 1
fi

manifest_path="${EVAL_MANIFEST:-}"
[[ -n "${manifest_path}" && -f "${manifest_path}" ]] || {
  echo "Set EVAL_MANIFEST to an existing evaluation JSONL manifest." >&2
  exit 1
}

resolver_args=("${model}" "${sft_method}" --format shell)
if [[ -n "${SFT_CHECKPOINT_DIR:-}" ]]; then
  resolver_args+=(--checkpoint-dir "${SFT_CHECKPOINT_DIR}")
fi
if [[ "${SFT_EXACT_CHECKPOINT:-0}" == "1" ]]; then
  resolver_args+=(--exact-checkpoint)
fi
resolved_shell="$("${rl_python}" -m mem_router.training.checkpoints "${resolver_args[@]}")"
eval "${resolved_shell}"

port="${EVAL_VLLM_PORT:-8100}"
served_name="router-sft"
output_dir="${EVAL_OUTPUT_DIR:-${project_root}/outputs/trajectory_eval/${model}/${sft_method}}"
output_name="${EVAL_OUTPUT_NAME:-evaluation}"
mkdir -p "${output_dir}"
output_path="${output_dir}/${output_name}.jsonl"
summary_path="${output_dir}/${output_name}.summary.json"
server_log="${output_dir}/${output_name}.vllm-server.log"

serve_model="${RESOLVED_MODEL_PATH}"
lora_args=()
if [[ "${sft_method}" == "lora" ]]; then
  lora_args=(
    --enable-lora
    --max-lora-rank "${RESOLVED_LORA_RANK}"
    --lora-modules "${served_name}=${RESOLVED_ADAPTER_PATH}"
  )
fi

export CUDA_VISIBLE_DEVICES="${EVAL_CUDA_VISIBLE_DEVICES:-0}"
export NCCL_NET="${EVAL_NCCL_NET:-Socket}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
"${rl_python}" -m vllm.entrypoints.cli.main serve "${serve_model}" \
  --host 127.0.0.1 \
  --port "${port}" \
  --served-model-name "${served_name}" \
  --tensor-parallel-size "${EVAL_TP:-1}" \
  --gpu-memory-utilization "${EVAL_GPU_MEMORY_UTILIZATION:-0.80}" \
  --max-model-len "${EVAL_MAX_MODEL_LEN:-16384}" \
  --dtype bfloat16 \
  --trust-remote-code \
  --skip-mm-profiling \
  --enforce-eager \
  "${lora_args[@]}" \
  >"${server_log}" 2>&1 &
server_pid=$!
cleanup() {
  kill "${server_pid}" >/dev/null 2>&1 || true
  wait "${server_pid}" >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM

for _ in $(seq 1 180); do
  if curl -fsS "http://127.0.0.1:${port}/health" >/dev/null; then
    break
  fi
  if ! kill -0 "${server_pid}" 2>/dev/null; then
    echo "vLLM exited before becoming healthy. See ${server_log}" >&2
    exit 1
  fi
  sleep 2
done
if ! curl -fsS "http://127.0.0.1:${port}/health" >/dev/null; then
  echo "Timed out waiting for vLLM. See ${server_log}" >&2
  exit 1
fi

retry_args=()
if [[ "${EVAL_RETRY_ERRORS:-0}" == "1" ]]; then
  retry_args+=(--retry-errors)
fi
if [[ "${EVAL_OMIT_GOLDEN_ANSWER:-0}" == "1" ]]; then
  retry_args+=(--omit-golden-answer)
fi
if [[ -z "${EVAL_BASELINE_MODE:-}" ]]; then
"${rl_python}" -m mem_router.evaluation.policy \
  --framework "${TRAJECTORY_FRAMEWORK:-direct-code-minimal}" \
  --manifest "${manifest_path}" \
  --output "${output_path}" \
  --summary-output "${summary_path}" \
  --router-model "${served_name}" \
  --router-base-url "http://127.0.0.1:${port}/v1" \
  --router-temperature "${EVAL_ROUTER_TEMPERATURE:-0.0}" \
  --router-top-p "${EVAL_ROUTER_TOP_P:-1.0}" \
  --start "${EVAL_START:-0}" \
  --limit "${EVAL_LIMIT:-100}" \
  --shard-id "${EVAL_SHARD_ID:-0}" \
  --num-shards "${EVAL_NUM_SHARDS:-1}" \
  --workers "${EVAL_WORKERS:-2}" \
  --sample-start-index "${EVAL_SAMPLE_START_INDEX:-0}" \
  --samples-per-example "${EVAL_SAMPLES_PER_EXAMPLE:-1}" \
  --max-router-rounds "${TRAJECTORY_MAX_ROUTER_ROUNDS:-6}" \
  --requests-per-second "${EVAL_REQUESTS_PER_SECOND:-3.0}" \
  "${retry_args[@]}"
else
  "${rl_python}" -m mem_router.baselines.evaluate \
    --baseline "${EVAL_BASELINE_MODE}" \
    --manifest "${manifest_path}" \
    --output "${output_path}" \
    --summary-output "${summary_path}" \
    --router-model "${served_name}" \
    --router-base-url "http://127.0.0.1:${port}/v1" \
    --tokenizer "${RESOLVED_MODEL_PATH}" \
    --max-input-tokens "${EVAL_BASELINE_MAX_INPUT_TOKENS:-16384}" \
    --start "${EVAL_START:-0}" \
    --limit "${EVAL_LIMIT:-100}" \
    --shard-id "${EVAL_SHARD_ID:-0}" \
    --num-shards "${EVAL_NUM_SHARDS:-1}" \
    --workers "${EVAL_WORKERS:-2}" \
    --max-router-rounds "${TRAJECTORY_MAX_ROUTER_ROUNDS:-6}" \
    --requests-per-second "${EVAL_REQUESTS_PER_SECOND:-3.0}" \
    "${retry_args[@]}"
fi
)

_mr_evaluate_policy_8gpu() (
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 qwen3.5-9b {raw|lora}" >&2
  exit 2
fi

project_root="${MEM_ROUTER_ROOT:?}"
cd "${project_root}"
rl_python="${project_root}/.venv-rl/bin/python"
if [[ -z "${GEMINI_API_KEY:-${LLM_API_KEY:-}}" ]]; then
  echo "Export GEMINI_API_KEY before evaluation." >&2
  exit 1
fi

gpu_csv="${EVAL_CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
IFS=',' read -r -a gpu_ids <<< "${gpu_csv}"
num_shards="${#gpu_ids[@]}"
if (( num_shards < 1 )); then
  echo "EVAL_CUDA_VISIBLE_DEVICES must contain at least one GPU." >&2
  exit 2
fi
for gpu in "${gpu_ids[@]}"; do
  if [[ ! "${gpu}" =~ ^[0-9]+$ ]]; then
    echo "Invalid GPU id '${gpu}' in EVAL_CUDA_VISIBLE_DEVICES." >&2
    exit 2
  fi
done

max_existing_memory_mib="${EVAL_MAX_EXISTING_GPU_MEMORY_MIB:-2048}"
busy_gpus=()
if [[ "${EVAL_ALLOW_BUSY_GPUS:-0}" != "1" ]]; then
  declare -A memory_by_gpu=()
  while IFS="," read -r gpu_index used_memory; do
    gpu_index="${gpu_index//[[:space:]]/}"
    used_memory="${used_memory//[[:space:]]/}"
    if [[ "${gpu_index}" =~ ^[0-9]+$ && "${used_memory}" =~ ^[0-9]+$ ]]; then
      memory_by_gpu["${gpu_index}"]="${used_memory}"
    fi
  done < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits)
  for gpu in "${gpu_ids[@]}"; do
    used_memory="${memory_by_gpu[${gpu}]:-}"
    if [[ ! "${used_memory}" =~ ^[0-9]+$ ]]; then
      echo "Could not read existing memory usage for GPU ${gpu}." >&2
      exit 1
    fi
    if (( used_memory > max_existing_memory_mib )); then
      busy_gpus+=("${gpu}:${used_memory}MiB")
    fi
  done
fi
if (( ${#busy_gpus[@]} > 0 )); then
  echo "Refusing to start because selected GPUs are busy: ${busy_gpus[*]}" >&2
  echo "Wait for training to finish, or set EVAL_ALLOW_BUSY_GPUS=1 to override (not recommended)." >&2
  exit 1
fi

model="$1"
sft_method="$2"
base_port="${EVAL_VLLM_PORT:-8100}"
output_dir="${EVAL_OUTPUT_DIR:-${project_root}/outputs/trajectory_eval/${model}/${sft_method}}"
output_name="${EVAL_OUTPUT_NAME:-evaluation}"
workers_per_gpu="${EVAL_WORKERS_PER_GPU:-4}"
total_rps="${EVAL_TOTAL_REQUESTS_PER_SECOND:-3.0}"
if [[ ! "${workers_per_gpu}" =~ ^[1-9][0-9]*$ ]]; then
  echo "EVAL_WORKERS_PER_GPU must be a positive integer." >&2
  exit 2
fi
per_shard_rps="$("${rl_python}" -c 'import sys; print(float(sys.argv[1]) / int(sys.argv[2]))' "${total_rps}" "${num_shards}")"
mkdir -p "${output_dir}"
echo "Evaluation concurrency: ${workers_per_gpu} worker(s)/GPU, $((workers_per_gpu * num_shards)) total; external API limit: ${total_rps} request(s)/second total"


pids=()
runner_logs=()
cleanup() {
  local pid
  for pid in "${pids[@]}"; do
    kill "${pid}" >/dev/null 2>&1 || true
  done
  for pid in "${pids[@]}"; do
    wait "${pid}" >/dev/null 2>&1 || true
  done
  exit 130
}
trap cleanup INT TERM

for ((shard_id = 0; shard_id < num_shards; shard_id++)); do
  gpu="${gpu_ids[${shard_id}]}"
  shard_name="${output_name}.shard-${shard_id}"
  runner_log="${output_dir}/${shard_name}.runner.log"
  runner_logs+=("${runner_log}")
  echo "Starting shard ${shard_id}/${num_shards} on GPU ${gpu}, port $((base_port + shard_id))"
  # Concurrent vLLM engines otherwise race while probing ephemeral PyTorch
  # rendezvous ports. Give every shard a disjoint internal port range.
  VLLM_PORT="$(( ${EVAL_VLLM_INTERNAL_PORT_BASE:-20000} + shard_id * 100 ))" \
  VLLM_DP_MASTER_PORT="$(( ${EVAL_VLLM_DP_PORT_BASE:-30000} + shard_id * 100 ))" \
  EVAL_CUDA_VISIBLE_DEVICES="${gpu}" \
  EVAL_VLLM_PORT="$((base_port + shard_id))" \
  EVAL_OUTPUT_DIR="${output_dir}" \
  EVAL_OUTPUT_NAME="${shard_name}" \
  EVAL_SHARD_ID="${shard_id}" \
  EVAL_NUM_SHARDS="${num_shards}" \
  EVAL_WORKERS="${workers_per_gpu}" \
  EVAL_REQUESTS_PER_SECOND="${per_shard_rps}" \
    _mr_evaluate_policy "${model}" "${sft_method}" \
      >"${runner_log}" 2>&1 &
  pids+=("$!")
done

failures=0
for ((shard_id = 0; shard_id < num_shards; shard_id++)); do
  if ! wait "${pids[${shard_id}]}"; then
    echo "Shard ${shard_id} failed; see ${runner_logs[${shard_id}]}." >&2
    failures=$((failures + 1))
  fi
done
trap - INT TERM

if (( failures > 0 )); then
  echo "${failures} shard(s) failed. Rerun the same command to resume." >&2
  exit 1
fi

inputs=()
for ((shard_id = 0; shard_id < num_shards; shard_id++)); do
  inputs+=("${output_dir}/${output_name}.shard-${shard_id}.jsonl")
done
"${rl_python}" -m mem_router.evaluation.merge \
  --input "${inputs[@]}" \
  --output "${output_dir}/${output_name}.jsonl" \
  --summary-output "${output_dir}/${output_name}.summary.json"

echo "Merged ${num_shards} shards into ${output_dir}/${output_name}.jsonl"
)

_mr_evaluate_grpo_checkpoint() (
set -euo pipefail

initialization="${1:-lora}"
case "${initialization}" in
  raw | lora) ;;
  *) echo "Usage: $0 [raw|lora]" >&2; exit 2 ;;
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
if pgrep -f '[v]erl.trainer.main_ppo' >/dev/null; then
  echo "Another VERL process is using the GPUs." >&2
  exit 1
fi

test_root="${FINAL_CODE_ONLY_FRESH_TEST_ROOT:-/mnt/mem_router_checkpoints/prepared_data/final_code_only_fresh_test300_seed20260816}"
train_parquet="${FINAL_CODE_ONLY_TRAIN_PARQUET:-/mnt/mem_router_checkpoints/prepared_data/final_code_only_grpo_matrix_seed42/filtered_binary/grpo/train.parquet}"
test_parquet="${FINAL_CODE_ONLY_TEST_PARQUET:-${test_root}/grpo/test.parquet}"
sft_checkpoint="${FINAL_CODE_ONLY_SFT_CHECKPOINT:-/mnt/mem_router_checkpoints/sft_direct_compose_final/neutral_direct_v1_full_sixbench_code_only_seed42/checkpoint-212}"
selected_checkpoint="${FINAL_CODE_ONLY_GRPO_TEST_CHECKPOINT:-/mnt/mem_router_checkpoints/grpo_code_only_final/qwen3.5-9b/from-lora/lora/hotpotqa-router-grpo-final-code-only-filtered_binary-seed42/protected_best/global_step_220}"
selected_step="${FINAL_CODE_ONLY_GRPO_TEST_STEP:-220}"
eval_root="${FINAL_CODE_ONLY_TEST_EVAL_ROOT:-/mnt/mem_router_checkpoints/evaluations/final_code_only_sealed_test/grpo_step220}"
eval_data="${eval_root}/data"

for path in "${train_parquet}" "${test_parquet}" "${selected_checkpoint}/actor"; do
  [[ -e "${path}" ]] || { echo "Missing: ${path}" >&2; exit 1; }
done
if [[ "${initialization}" == "lora" ]]; then
  [[ -e "${sft_checkpoint}/adapter_model.safetensors" ]] || {
    echo "Missing: ${sft_checkpoint}/adapter_model.safetensors" >&2
    exit 1
  }
fi
[[ "${selected_step}" =~ ^[1-9][0-9]*$ ]] || {
  echo "FINAL_CODE_ONLY_GRPO_TEST_STEP must be a positive integer." >&2
  exit 2
}

mkdir -p "${eval_data}" "${eval_root}"
ln -sfn "${train_parquet}" "${eval_data}/train.parquet"
ln -sfn "${test_parquet}" "${eval_data}/validation.parquet"

embedding_port="${BGE_M3_PORT:-8090}"
embedding_url="http://127.0.0.1:${embedding_port}"
embedding_pid=""
if ! curl -fsS "${embedding_url}/health" >/dev/null 2>&1; then
  _mr_serve_embeddings >"${eval_root}/bge-m3.log" 2>&1 &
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
    echo "BGE-M3 exited; inspect ${eval_root}/bge-m3.log" >&2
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
if [[ "${initialization}" == "lora" ]]; then
  export SFT_CHECKPOINT_DIR="${sft_checkpoint}"
  export SFT_EXACT_CHECKPOINT=1
else
  unset SFT_CHECKPOINT_DIR SFT_EXACT_CHECKPOINT
fi
export TRAJECTORY_FRAMEWORK=direct-code-minimal
export TRAJECTORY_COMPACT_ROUTER_STATE="${TRAJECTORY_COMPACT_ROUTER_STATE:-1}"
export TRAJECTORY_REWARD_MODE=binary
export TRAJECTORY_ROUTER_MAX_TOKENS=1600
export TRAJECTORY_ROUTER_MAX_REPAIRS=1
export TRAJECTORY_MAX_EVIDENCE_CHARS=4000
export TRAJECTORY_MAX_ROUTER_ROUNDS=6
export TRAJECTORY_COMPILER_MODEL=gemini-3.5-flash
export TRAJECTORY_EXECUTOR_MODEL=gemini-3.5-flash
export TRAJECTORY_JUDGE_MODEL=gemini-3.5-flash
export TRAJECTORY_API_REQUESTS_PER_SECOND="${TRAJECTORY_API_REQUESTS_PER_SECOND:-0.25}"
export TRAJECTORY_API_MAX_RETRIES="${TRAJECTORY_API_MAX_RETRIES:-8}"
export GRPO_MAX_ROLLOUT_EXCEPTION_RATE="${GRPO_MAX_ROLLOUT_EXCEPTION_RATE:-0.25}"

export GRPO_DATA_DIR="${eval_data}"
export GRPO_CHECKPOINT_ROOT="${eval_root}"
export GRPO_RUN_TAG="sealed-test-selected-step${selected_step}"
export GRPO_SEED=42
export GRPO_FINETUNING=lora
export GRPO_TOTAL_STEPS="${selected_step}"
export TOTAL_EPOCHS=1
export TRAIN_BATCH_SIZE=8
export PPO_MINI_BATCH_SIZE=8
export ROLLOUT_N=4
export ROLLOUT_TP=1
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
export VAL_BEFORE_TRAIN=true
export SAVE_FREQ=-1
export TEST_FREQ=-1

echo "Evaluating selected direct-code-minimal GRPO checkpoint ${selected_checkpoint} on ${test_parquet}"
_mr_run_grpo_8gpu "${initialization}" \
  trainer.val_only=true \
  trainer.resume_mode=resume_path \
  "trainer.resume_from_path=${selected_checkpoint}"
)

_mr_evaluate_sft_checkpoint() (
set -euo pipefail

target="${1:-best}"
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

data_root="${NEUTRAL_DIRECT_HALF_SFT_DATA_ROOT:-/mnt/mem_router_checkpoints/prepared_data/neutral_direct_v1_half_machine1_sft_seed42}"
sft_root="${NEUTRAL_DIRECT_HALF_SFT_OUTPUT_DIR:-/mnt/mem_router_checkpoints/sft_direct_compose_pilots/neutral_direct_v1_half_machine1_soft_family_stageb_seed42}"
eval_root="${NEUTRAL_DIRECT_HALF_SFT_EVAL_ROOT:-/mnt/mem_router_checkpoints/evaluations/neutral_direct_v1_half_machine1_soft_family_stageb_seed42}"
manifest="${NEUTRAL_DIRECT_HALF_SFT_EVAL_MANIFEST:-${data_root}/external_validation_300.questions.jsonl}"

if [[ "${target}" == "best" ]]; then
  checkpoint="${sft_root}"
  tag=best
elif [[ "${target}" =~ ^[0-9]+$ ]]; then
  checkpoint="${sft_root}/checkpoint-${target}"
  tag="checkpoint-${target}"
else
  echo "Usage: $0 {best|CHECKPOINT_STEP}" >&2
  exit 2
fi
[[ -s "${manifest}" ]] || { echo "Missing evaluation manifest: ${manifest}" >&2; exit 1; }
[[ -s "${checkpoint}/adapter_model.safetensors" ]] || {
  echo "Missing adapter: ${checkpoint}" >&2
  exit 1
}

embedding_port="${BGE_M3_PORT:-8090}"
embedding_url="http://127.0.0.1:${embedding_port}"
embedding_pid=""
output_dir="${eval_root}/${tag}"
mkdir -p "${output_dir}"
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
export EVAL_LIMIT="${NEUTRAL_DIRECT_HALF_SFT_EVAL_LIMIT:-300}"
export EVAL_OUTPUT_DIR="${output_dir}"
export EVAL_OUTPUT_NAME="${EVAL_OUTPUT_NAME:-external_validation_300}"
export EVAL_CUDA_VISIBLE_DEVICES="${EVAL_CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6}"
export EVAL_WORKERS_PER_GPU="${EVAL_WORKERS_PER_GPU:-2}"
export EVAL_TOTAL_REQUESTS_PER_SECOND="${EVAL_TOTAL_REQUESTS_PER_SECOND:-2.5}"
export EVAL_ROUTER_ENABLE_THINKING=0
export EVAL_ROUTER_TEMPERATURE=0.0
export EVAL_ROUTER_TOP_P=1.0
export EVAL_MAX_MODEL_LEN=32768
export EVAL_OMIT_GOLDEN_ANSWER=1
export EVAL_RETRY_ERRORS=1
export TRAJECTORY_FRAMEWORK="${TRAJECTORY_FRAMEWORK:-direct-compose-minimal}"
export TRAJECTORY_ROUTER_MAX_TOKENS=1600
export TRAJECTORY_ROUTER_MAX_REPAIRS=1
export TRAJECTORY_MAX_EVIDENCE_CHARS=4000
export TRAJECTORY_COMPILER_MODEL=gemini-3.5-flash
export TRAJECTORY_EXECUTOR_MODEL=gemini-3.5-flash
export TRAJECTORY_JUDGE_MODEL=gemini-3.5-flash

echo "Evaluating half-full SFT ${tag} on ${EVAL_LIMIT} held-out questions"
_mr_evaluate_policy_8gpu qwen3.5-9b lora
)

_mr_evaluate_sft_landmark() (
set -euo pipefail

target="${1:-}"
[[ -n "${target}" ]] || { echo "Usage: $0 {best|CHECKPOINT_STEP}" >&2; exit 2; }
export NEUTRAL_DIRECT_HALF_SFT_DATA_ROOT="${SIXBENCH_COMPACT_SFT_DATA_ROOT:-/mnt/mem_router_checkpoints/prepared_data/compact_router_state_full_sixbench_code_only_sft_seed42}"
export NEUTRAL_DIRECT_HALF_SFT_OUTPUT_DIR="${SIXBENCH_COMPACT_SFT_OUTPUT_DIR:-/mnt/mem_router_checkpoints/sft/compact_router_state_full_sixbench_seed42}"
export NEUTRAL_DIRECT_HALF_SFT_EVAL_ROOT="${SIXBENCH_COMPACT_SFT_EVAL_ROOT:-/mnt/mem_router_checkpoints/evaluations/compact_router_state_full_sixbench_seed42}"
export TRAJECTORY_FRAMEWORK=direct-code-minimal
export TRAJECTORY_COMPACT_ROUTER_STATE=1

_mr_evaluate_sft_checkpoint "${target}"
)

_mr_evaluate_sft_landmarks() (
set -euo pipefail

data_root="${SIXBENCH_COMPACT_SFT_DATA_ROOT:-/mnt/mem_router_checkpoints/prepared_data/compact_router_state_full_sixbench_code_only_sft_seed42}"
sft_root="${SIXBENCH_COMPACT_SFT_OUTPUT_DIR:-/mnt/mem_router_checkpoints/sft/compact_router_state_full_sixbench_seed42}"
steps_per_epoch="$(jq -r '.sft.steps_per_epoch_global_batch_16' "${data_root}/summary.json")"
targets=($(( (steps_per_epoch + 3) / 4 )) $(( (steps_per_epoch + 1) / 2 )) "${steps_per_epoch}" $((steps_per_epoch * 2)))
mapfile -t available < <(
  find "${sft_root}" -maxdepth 1 -type d -name 'checkpoint-*' -printf '%f\n' |
    sed 's/checkpoint-//' |
    sort -n
)
(( ${#available[@]} > 0 )) || { echo "No checkpoints found under ${sft_root}" >&2; exit 1; }

selected=()
for target in "${targets[@]}"; do
  nearest=""
  distance=""
  for step in "${available[@]}"; do
    delta=$((step - target))
    (( delta < 0 )) && delta=$((-delta))
    if [[ -z "${distance}" ]] || (( delta < distance )); then
      nearest="${step}"
      distance="${delta}"
    fi
  done
  [[ " ${selected[*]} " =~ " ${nearest} " ]] || selected+=("${nearest}")
done

echo "Evaluating compact checkpoints: ${selected[*]}"
for step in "${selected[@]}"; do
  _mr_evaluate_sft_landmark "${step}"
done
)


_mr_evaluate_generalization() (
set -euo pipefail

method="${1:-}"
[[ $# -eq 0 ]] || shift
case "${method}" in
  direct|long_context|standard_rag|ir_cot|interact_rag|primitive_only|ours_raw|ours_sft|ours_grpo) ;;
  *)
    echo "Usage: $0 {direct|long_context|standard_rag|ir_cot|interact_rag|primitive_only|ours_raw|ours_sft|ours_grpo} [arguments]" >&2
    exit 2
    ;;
esac
suite="${ZERO_SHOT_SUITE_ROOT:-/mnt/mem_router_checkpoints/prepared_data/zero_shot_generalization_3bench100_v2_dev_seed20260821}"
manifest="${suite}/zero_shot_300.questions.jsonl"
test_parquet="${suite}/grpo/test.parquet"
summary="${suite}/summary.json"
eval_root="${ZERO_SHOT_EVAL_ROOT:-/mnt/mem_router_checkpoints/evaluations/zero_shot_generalization_3bench100_v2_dev_seed20260821}"
for path in "${manifest}" "${test_parquet}" "${summary}"; do
  [[ -s "${path}" ]] || { echo "Missing zero-shot artifact: ${path}" >&2; exit 1; }
done
[[ "$(jq -r .schema_version "${summary}")" == 2 ]] || {
  echo "Refusing the obsolete unlabeled generalization suite." >&2; exit 1;
}
[[ "$(jq -r .rows "${summary}")" == 300 && "$(jq -r .label_audit.empty_references "${summary}")" == 0 ]] || {
  echo "Generalization suite is not the sealed labeled 300-example cohort." >&2; exit 1;
}

export TRAJECTORY_COMPILER_MODEL=gemini-3.5-flash
export TRAJECTORY_EXECUTOR_MODEL=gemini-3.5-flash
export TRAJECTORY_JUDGE_MODEL=gemini-3.5-flash
export EVAL_ROUTER_ENABLE_THINKING=0
export EVAL_ROUTER_TEMPERATURE=0.0
export EVAL_ROUTER_TOP_P=1.0
export TRAJECTORY_COMPACT_ROUTER_STATE=1
export TRAJECTORY_FRAMEWORK=direct-code-minimal
export FINAL_CODE_ONLY_TEST_MANIFEST="${manifest}"
export FINAL_CODE_ONLY_TEST_PARQUET="${test_parquet}"
export FINAL_CODE_ONLY_TEST_LIMIT=300
export FINAL_CODE_ONLY_TEST_OUTPUT_NAME=zero_shot_300
export FINAL_BASELINE_MANIFEST="${manifest}"
export FINAL_BASELINE_LIMIT=300
export FINAL_BASELINE_OUTPUT_NAME=zero_shot_300

case "${method}" in
  direct|long_context|standard_rag|ir_cot|interact_rag|primitive_only)
    export FINAL_BASELINE_OUTPUT_ROOT="${eval_root}/baselines"
    _mr_evaluate_baseline "${method}"
    ;;
  ours_raw|ours_sft)
    target="${method#ours_}"
    export FINAL_CODE_ONLY_TEST_EVAL_ROOT="${eval_root}/policies"
    _mr_evaluate_training_ablation "${target}"
    ;;
  ours_grpo)
    reward="${1:-light-shaped}"
    step="${2:-}"
    checkpoint="${3:-}"
    [[ "${step}" =~ ^[1-9][0-9]*$ && -n "${checkpoint}" ]] || {
      echo "Usage: $0 ours_grpo {accuracy|light-shaped|evidence-aware} STEP CHECKPOINT_PATH" >&2
      exit 2
    }
    export FINAL_CODE_ONLY_TEST_EVAL_ROOT="${eval_root}/policies/ours_grpo_${reward}_step${step}"
    _mr_evaluate_main "${reward}" "${step}" "${checkpoint}"
    ;;
esac
)
