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

# Stage 2: GRPO of the RouterLM (LoRA) with verl on 8 GPUs, starting from the SFT adapter.
#
# Usage: scripts/train_grpo.sh /path/to/sft/checkpoint-212 [extra verl Hydra overrides ...]
#
# Each rollout runs the full RECAST loop: the RouterLM routes for up to six rounds,
# CompilerLM-generated programs execute in the Docker sandbox, the AnswerLM answers
# from the accepted evidence, and the judge scores the answer. Only RouterLM tokens
# are optimized. Requires a chat-completions endpoint for the CompilerLM, AnswerLM and
# judge (LLM_BASE_URL/LLM_MODEL/LLM_API_KEY, default: a local Qwen3.5-9B server at
# http://127.0.0.1:8000/v1), Docker, and a BGE-M3 server (scripts/serve_embeddings.sh).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
ROOT="$(pwd)"

for f in data/grpo/train.parquet data/grpo/validation.parquet; do
  [[ -s "${f}" ]] || { echo "GRPO training data not found: ${f} (see the Data section of README.md)." >&2; exit 1; }
done

SFT_CHECKPOINT="${1:?Usage: $0 /path/to/sft/checkpoint [verl overrides ...]}"
shift
[[ -s "${SFT_CHECKPOINT}/adapter_model.safetensors" ]] || { echo "No LoRA adapter in ${SFT_CHECKPOINT}" >&2; exit 1; }
RUN_DIR="${RUN_DIR:-${ROOT}/saves/grpo/qwen3.5-9b}"
SEED="${SEED:-42}"
mkdir -p "${RUN_DIR}"

# --- RECAST environment (router, CompilerLM, AnswerLM, judge) ---
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export TRAJECTORY_FRAMEWORK=direct-code-minimal
export TRAJECTORY_REWARD_MODE=light_shaped        # 0.90 accuracy + 0.08 answer F1 + 0.02 validity
export TRAJECTORY_COMPACT_ROUTER_STATE=1
export TRAJECTORY_MAX_ROUTER_ROUNDS=6
export TRAJECTORY_ROUTER_MAX_TOKENS=1600
export TRAJECTORY_ROUTER_MAX_REPAIRS=1
export TRAJECTORY_MAX_EVIDENCE_CHARS=4000
export TRAJECTORY_COMPILER_MAX_TOKENS=16384
export TRAJECTORY_EXECUTOR_MAX_TOKENS=8192
export TRAJECTORY_COMPILER_REASONING_EFFORT=low
export TRAJECTORY_EXECUTOR_REASONING_EFFORT=low
export TRAJECTORY_JUDGE_REASONING_EFFORT=low
export TRAJECTORY_API_REQUESTS_PER_SECOND="${TRAJECTORY_API_REQUESTS_PER_SECOND:-0.25}"
export TRAJECTORY_API_MAX_RETRIES=8
export TRAJECTORY_MAX_FILE_RECORDS=100000
export GRPO_MAX_ROLLOUT_EXCEPTION_RATE=0.25

# --- Code sandbox (scripts/build_sandbox_image.sh) ---
export SYNTHESIS_DOCKER_IMAGE="${SYNTHESIS_DOCKER_IMAGE:-recast-synthesis:latest}"
export SYNTHESIS_DOCKER_CPUS=2 SYNTHESIS_DOCKER_MEMORY=4g SYNTHESIS_DOCKER_PIDS_LIMIT=256
export SYNTHESIS_DOCKER_TMPFS=512m SYNTHESIS_DOCKER_TIMEOUT_SECONDS=300
export SYNTHESIS_RUNTIME_DESCRIPTION="Python 3.11 with pandas, NumPy, SciPy, scikit-learn, statsmodels, XGBoost, matplotlib, seaborn, Plotly, DuckDB, OpenPyXL, PyYAML, PyArrow, tabulate, and the standard library"
docker image inspect "${SYNTHESIS_DOCKER_IMAGE}" >/dev/null 2>&1 || { echo "Build the sandbox first: scripts/build_sandbox_image.sh" >&2; exit 1; }

# --- Semantic retrieval (BGE-M3) ---
EMBEDDING_PORT="${BGE_M3_PORT:-8090}"
curl -fsS "http://127.0.0.1:${EMBEDDING_PORT}/health" >/dev/null || { echo "Start scripts/serve_embeddings.sh first." >&2; exit 1; }
export EMBEDDING_MODEL=bge-m3 EMBEDDING_BASE_URL="http://127.0.0.1:${EMBEDDING_PORT}/v1" EMBEDDING_API_KEY=local
export EMBEDDING_CACHE_PATH="${EMBEDDING_CACHE_PATH:-${RUN_DIR}/bge-m3-cache.sqlite3}"
export EMBEDDING_CACHE_NAMESPACE="BAAI/bge-m3:dense:v1"

# --- Keep the two best checkpoints by validation accuracy (verl keeps only the latest two) ---
python -m runner.retain_best_grpo_checkpoints --run-dir "${RUN_DIR}" \
  --validation-parquet "${ROOT}/data/grpo/validation.parquet" --best-count 2 --poll-seconds 30 \
  >"${RUN_DIR}/checkpoint-retention.log" 2>&1 &
RETAIN_PID=$!
trap 'kill "${RETAIN_PID}" 2>/dev/null || true' EXIT

export TENSORBOARD_DIR="${RUN_DIR}/tensorboard" VLLM_WORKER_MULTIPROC_METHOD=spawn
read -r LORA_RANK LORA_ALPHA < <(python -c "import json,sys; c=json.load(open(sys.argv[1])); print(c['r'], c['lora_alpha'])" "${SFT_CHECKPOINT}/adapter_config.json")
MAX_TOKENS_PER_GPU=16384

python -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  data.train_files="${ROOT}/data/grpo/train.parquet" \
  data.val_files="${ROOT}/data/grpo/validation.parquet" \
  data.train_batch_size=8 \
  data.max_prompt_length=4096 \
  data.max_response_length=12288 \
  data.filter_overlong_prompts=True \
  data.truncation=error \
  data.shuffle=True \
  data.dataloader_num_workers=0 \
  data.seed="${SEED}" \
  +data.apply_chat_template_kwargs.enable_thinking=False \
  actor_rollout_ref.model.path=Qwen/Qwen3.5-9B \
  actor_rollout_ref.model.tokenizer_path="${SFT_CHECKPOINT}" \
  actor_rollout_ref.model.lora_adapter_path="${SFT_CHECKPOINT}" \
  actor_rollout_ref.model.lora_rank="${LORA_RANK}" \
  actor_rollout_ref.model.lora_alpha="${LORA_ALPHA}" \
  actor_rollout_ref.model.trust_remote_code=True \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.use_fused_kernels=True \
  actor_rollout_ref.model.fused_kernel_options.impl_backend=torch \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
  actor_rollout_ref.actor.optim.lr=2e-6 \
  actor_rollout_ref.actor.ppo_mini_batch_size=8 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.use_dynamic_bsz=True \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${MAX_TOKENS_PER_GPU}" \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.01 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.entropy_coeff=0.0 \
  actor_rollout_ref.actor.use_torch_compile=False \
  actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
  actor_rollout_ref.actor.fsdp_config.param_offload=False \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
  actor_rollout_ref.actor.data_loader_seed="${SEED}" \
  actor_rollout_ref.actor.fsdp_config.seed="${SEED}" \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.35 \
  actor_rollout_ref.rollout.n=4 \
  actor_rollout_ref.rollout.temperature=0.8 \
  actor_rollout_ref.rollout.top_p=0.95 \
  actor_rollout_ref.rollout.dtype=bfloat16 \
  actor_rollout_ref.rollout.enforce_eager=True \
  actor_rollout_ref.rollout.free_cache_engine=True \
  actor_rollout_ref.rollout.enable_chunked_prefill=True \
  actor_rollout_ref.rollout.enable_prefix_caching=True \
  actor_rollout_ref.rollout.max_model_len=16384 \
  actor_rollout_ref.rollout.max_num_batched_tokens=8192 \
  actor_rollout_ref.rollout.load_format=safetensors \
  actor_rollout_ref.rollout.layered_summon=True \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="${MAX_TOKENS_PER_GPU}" \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.seed="${SEED}" \
  actor_rollout_ref.rollout.agent.default_agent_loop=multibench_trajectory \
  actor_rollout_ref.rollout.agent.agent_loop_config_path="${ROOT}/configs/multibench_trajectory_agent_loop.yaml" \
  actor_rollout_ref.rollout.agent.num_workers=16 \
  actor_rollout_ref.rollout.val_kwargs.n=1 \
  actor_rollout_ref.rollout.val_kwargs.temperature=0.0 \
  actor_rollout_ref.rollout.val_kwargs.top_p=1.0 \
  actor_rollout_ref.rollout.val_kwargs.do_sample=false \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="${MAX_TOKENS_PER_GPU}" \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  reward.custom_reward_function.path="${ROOT}/runner/router_grpo_reward.py" \
  reward.custom_reward_function.name=compute_score \
  reward.num_workers=8 \
  trainer.logger='[console,tensorboard]' \
  trainer.project_name=recast \
  trainer.experiment_name=recast-qwen3.5-9b-grpo \
  trainer.n_gpus_per_node=8 \
  trainer.nnodes=1 \
  trainer.total_epochs=1000 \
  trainer.total_training_steps=228 \
  trainer.save_freq=10 \
  trainer.test_freq=10 \
  trainer.val_before_train=True \
  trainer.log_val_generations=32 \
  trainer.default_local_dir="${RUN_DIR}/checkpoints" \
  trainer.rollout_data_dir="${RUN_DIR}/rollouts" \
  trainer.validation_data_dir="${RUN_DIR}/validation" \
  trainer.max_actor_ckpt_to_keep=2 \
  trainer.resume_mode=auto \
  "$@"
