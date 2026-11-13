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

_mr_setup() (
set -euo pipefail

repo_dir="${MEM_ROUTER_ROOT:?}"
python_bin="${PYTHON_BIN:-python3}"

"${python_bin}" -m venv "${repo_dir}/.venv"
"${repo_dir}/.venv/bin/python" -m pip install --upgrade pip wheel
"${repo_dir}/.venv/bin/pip" install -e "${repo_dir}[dev]"

echo "Environment created at ${repo_dir}/.venv"
)

_mr_setup_training() (
set -euo pipefail

ROOT_DIR="${MEM_ROUTER_ROOT:?}"
THIRD_PARTY_DIR="${ROOT_DIR}/third_party"
PYTHON_BIN="${PYTHON_BIN:-python3}"
TARGET="${1:-all}"

LLAMAFACTORY_TAG="v0.9.5"
LLAMAFACTORY_COMMIT="7af909522a951e3ad9f022ea6f88b6755257eaa5"
VERL_TAG="v0.8.0"
VERL_COMMIT="7aed6b230776f963fa09509c10d9c3a767d1102c"

if [[ "${TARGET}" != "all" && "${TARGET}" != "sft" && "${TARGET}" != "rl" ]]; then
  echo "Usage: $0 [all|sft|rl]" >&2
  exit 2
fi

clone_pinned() {
  local url="$1"
  local tag="$2"
  local commit="$3"
  local destination="$4"

  if [[ ! -d "${destination}/.git" ]]; then
    mkdir -p "$(dirname "${destination}")"
    git clone --branch "${tag}" --depth 1 "${url}" "${destination}"
  fi

  local actual
  actual="$(git -C "${destination}" rev-parse HEAD)"
  if [[ "${actual}" != "${commit}" ]]; then
    echo "Refusing to use ${destination}: expected ${commit}, found ${actual}." >&2
    echo "Move that checkout aside and rerun this script." >&2
    exit 1
  fi
}


apply_pinned_patch() {
  local source_dir="$1"
  local patch_file="$2"

  if git -C "${source_dir}" apply --reverse --check "${patch_file}" >/dev/null 2>&1; then
    return
  fi
  if ! git -C "${source_dir}" apply --check "${patch_file}"; then
    echo "Cannot apply required patch ${patch_file} to ${source_dir}." >&2
    exit 1
  fi
  git -C "${source_dir}" apply "${patch_file}"
}

create_venv() {
  local destination="$1"
  if [[ ! -x "${destination}/bin/python" ]]; then
    "${PYTHON_BIN}" -m venv "${destination}"
  fi
  "${destination}/bin/python" -m pip install \
    pip==26.1.1 setuptools==80.10.2 wheel==0.46.3
}

setup_sft() {
  local source_dir="${THIRD_PARTY_DIR}/LlamaFactory"
  local venv_dir="${ROOT_DIR}/.venv-sft"

  clone_pinned \
    https://github.com/hiyouga/LlamaFactory.git \
    "${LLAMAFACTORY_TAG}" "${LLAMAFACTORY_COMMIT}" "${source_dir}"
  create_venv "${venv_dir}"

  "${venv_dir}/bin/python" -m pip install \
    torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 \
    --index-url https://download.pytorch.org/whl/cu130
  "${venv_dir}/bin/python" -m pip install hatchling==1.28.0 editables==0.5
  "${venv_dir}/bin/python" -m pip install \
    --no-build-isolation -e "${source_dir}"
  # Qwen3.5's linear-attention layers import `fla` during model loading.
  "${venv_dir}/bin/python" -m pip install flash-linear-attention==0.5.2 tensorboard==2.21.0

  "${venv_dir}/bin/python" -m pip install --no-deps -e "${ROOT_DIR}"
  "${venv_dir}/bin/python" -m pip check
  "${venv_dir}/bin/llamafactory-cli" version
  "${venv_dir}/bin/python" -c \
    "import fla, torch, transformers; print('SFT CUDA:', torch.cuda.is_available(), 'Transformers:', transformers.__version__, 'FLA import: OK')"
}

setup_rl() {
  local source_dir="${THIRD_PARTY_DIR}/verl"
  local venv_dir="${ROOT_DIR}/.venv-rl"

  clone_pinned \
    https://github.com/verl-project/verl.git \
    "${VERL_TAG}" "${VERL_COMMIT}" "${source_dir}"
  apply_pinned_patch "${source_dir}" "${ROOT_DIR}/patches/verl-v0.8.0-router-grpo-compat.patch"
  create_venv "${venv_dir}"

  # Version pairing validated with Qwen3.5, verl v0.8.0, and the compatibility patch.
  "${venv_dir}/bin/python" -m pip install \
    vllm==0.20.2 transformers==5.6.0 opencv-python-headless==5.0.0.93

  # TransferQueue and verl require NumPy 1.x. OpenCV 5 declares NumPy >=2,
  # although its wheel imports successfully with 1.26.4 on this stack.
  "${venv_dir}/bin/python" -m pip install \
    'ray[default]==2.53.0' \
    accelerate==1.14.0 \
    datasets==4.0.0 \
    peft==0.18.1 \
    tensordict==0.10.0 \
    torchdata==0.11.0 \
    pandas==2.3.3 \
    pyarrow==21.0.0 \
    codetiming==1.4.0 \
    hydra-core==1.3.2 \
    pybind11==3.0.1 \
    pylatexenc==2.10 \
    wandb==0.21.4 \
    tensorboard==2.20.0 \
    scikit-learn==1.7.2 \
    scipy==1.14.1 \
    liger-kernel==0.7.0 \
    math-verify==0.9.0 \
    TransferQueue==0.1.7 \
    qwen-vl-utils==0.0.14 \
    numpy==1.26.4
  "${venv_dir}/bin/python" -m pip install \
    beautifulsoup4==4.14.3 lxml==6.0.2 gdown==5.2.0
  "${venv_dir}/bin/python" -m pip install \
    pytest==8.4.2 -r "${ROOT_DIR}/requirements-ircot.txt"

  "${venv_dir}/bin/python" -m pip install \
    --no-deps --no-build-isolation -e "${source_dir}"

  "${venv_dir}/bin/python" -m pip install --no-deps -e "${ROOT_DIR}"
  "${venv_dir}/bin/python" -c \
    "import cv2, ray, torch, verl, vllm; from verl.trainer.ppo.core_algos import AdvantageEstimator; assert AdvantageEstimator.GRPO.value == 'grpo'; print('RL CUDA:', torch.cuda.is_available(), 'verl:', verl.__version__, 'vLLM:', vllm.__version__, 'Ray:', ray.__version__, 'NumPy/OpenCV import: OK')"
}

case "${TARGET}" in
  all)
    setup_sft
    setup_rl
    ;;
  sft)
    setup_sft
    ;;
  rl)
    setup_rl
    ;;
esac
)

_mr_setup_ircot() (
set -euo pipefail

project_root="${MEM_ROUTER_ROOT:?}"
python_bin="${IRCOT_PYTHON:-${project_root}/.venv-rl/bin/python}"

"${python_bin}" -m pip install -r "${project_root}/requirements-ircot.txt"
"${python_bin}" -m spacy download en_core_web_sm
"${python_bin}" - <<'PY'
import spacy
from mem_router.baselines.ircot import run_zero_shot_ircot

spacy.load("en_core_web_sm")
assert callable(run_zero_shot_ircot)
print("Official IRCoT sentence segmenter is ready.")
PY
)

_mr_build_synthesis_image() (
set -euo pipefail

repo_dir="${MEM_ROUTER_ROOT:?}"
image_name="${SYNTHESIS_DOCKER_IMAGE:-adaptive-router-synthesis:latest}"
minimum_free_gib="${SYNTHESIS_BUILD_MIN_FREE_GIB:-8}"

docker_cmd=(docker)
if ! docker info >/dev/null 2>&1; then
  if command -v sudo >/dev/null 2>&1 && sudo -n docker info >/dev/null 2>&1; then
    docker_cmd=(sudo -n docker)
  else
    echo "Cannot access the Docker daemon with docker or passwordless sudo." >&2
    exit 1
  fi
fi

docker_root="$("${docker_cmd[@]}" info --format '{{.DockerRootDir}}')"
available_kib="$(df -Pk "${docker_root}" | awk 'NR == 2 {print $4}')"
required_kib="$((minimum_free_gib * 1024 * 1024))"
if (( available_kib < required_kib )); then
  available_gib="$((available_kib / 1024 / 1024))"
  echo "Docker storage at ${docker_root} has about ${available_gib} GiB free; at least ${minimum_free_gib} GiB is required to build the synthesis image safely." >&2
  echo "Free space or move Docker's data root, then rerun this script." >&2
  exit 1
fi

"${docker_cmd[@]}" build \
  -f "${repo_dir}/docker/Dockerfile.synthesis" \
  -t "${image_name}" \
  "${repo_dir}"

"${docker_cmd[@]}" run --rm --network none --read-only \
  --tmpfs /tmp:rw,nosuid,size=512m \
  -e HOME=/tmp -e XDG_CACHE_HOME=/tmp/.cache \
  "${image_name}" python -c \
  'import db_dtypes, duckdb, matplotlib, numpy, openpyxl, pandas, plotly, scipy, seaborn, sklearn, statsmodels, tabulate, xgboost, xlrd, yaml; from google.cloud import bigquery; import snowflake.connector; duckdb.connect(); print("Synthesis runtime imports and writable cache: OK")'
)
