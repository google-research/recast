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

"""Framework registry and embedding factory used by the RECAST GRPO agent loop."""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Any

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
FRAMEWORK_ROOT = PACKAGE_ROOT / "frameworks"
sys.path.insert(0, str(FRAMEWORK_ROOT))
sys.path.insert(0, str(PACKAGE_ROOT))

from runner.embedding_cache import SQLiteCachedEmbeddingModel  # noqa: E402

# RECAST's router (the version reported in the paper).
FRAMEWORKS = {
    "direct-code-minimal": "recast",
}

_EMBEDDING_MODELS: dict[tuple[str, ...], Any] = {}
_EMBEDDING_MODELS_LOCK = threading.Lock()


def make_embedding(framework: Any) -> Any | None:
    if not os.getenv("EMBEDDING_MODEL"):
        return None
    model = str(os.environ["EMBEDDING_MODEL"])
    cache_path = os.getenv("EMBEDDING_CACHE_PATH", "")
    namespace = os.getenv("EMBEDDING_CACHE_NAMESPACE", model)
    key = (
        str(framework.__name__),
        model,
        str(os.getenv("EMBEDDING_BASE_URL", "")),
        cache_path,
        namespace,
    )
    with _EMBEDDING_MODELS_LOCK:
        cached = _EMBEDDING_MODELS.get(key)
        if cached is not None:
            return cached
        embedding = framework.OpenAICompatibleEmbeddingModel.from_env()
        if cache_path:
            embedding = SQLiteCachedEmbeddingModel(
                embedding,
                path=cache_path,
                namespace=namespace,
            )
        _EMBEDDING_MODELS[key] = embedding
        return embedding
