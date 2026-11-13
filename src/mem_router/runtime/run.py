#!/usr/bin/env python3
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

"""Run either current router framework on a domain-neutral JSONL manifest."""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import importlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable

from mem_router.data import manifest
from mem_router.runtime.cache import SQLiteCachedEmbeddingModel
FRAMEWORKS = {
    # Collection teacher used to generate the retained training trajectories.
    "direct-compose-minimal": "mem_router.policy.collection_teacher",
    # Public learned policy: compact state with direct code, never compose.
    "direct-code-minimal": "mem_router.policy.compact",
    # No-synthesis ablation.
    "primitive-only": "mem_router.policy.primitive_only",
}


class TrackedChatModel:
    """Composition wrapper that accumulates usage across framework calls."""

    def __init__(
        self,
        client: Any,
        role: str,
        request_limiter: Callable[[], None] | None = None,
    ) -> None:
        self.client = client
        self.role = role
        self.request_limiter = request_limiter
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def complete(self, **kwargs: Any) -> str:
        if self.request_limiter is not None:
            self.request_limiter()
        value = self.client.complete(**kwargs)
        self.calls += 1
        usage = self.client.last_usage or {}
        self.input_tokens += int(usage.get("input_tokens", 0))
        self.output_tokens += int(usage.get("output_tokens", 0))
        return value

    def usage(self) -> dict[str, int]:
        return {
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.input_tokens + self.output_tokens,
        }


def role_value(role: str, suffix: str, default: str = "") -> str:
    return os.getenv(f"{role.upper()}_{suffix}") or os.getenv(
        f"LLM_{suffix}", default
    )


def make_model(
    framework: Any,
    role: str,
    request_limiter: Callable[[], None] | None = None,
) -> TrackedChatModel:
    model = role_value(role, "MODEL")
    base_url = role_value(role, "BASE_URL")
    api_key = role_value(role, "API_KEY", "local")
    if not model or not base_url:
        raise RuntimeError(
            f"Configure {role.upper()}_MODEL/BASE_URL or LLM_MODEL/BASE_URL."
        )
    include_temperature = os.getenv(
        "LLM_INCLUDE_TEMPERATURE", "0"
    ).casefold() not in {"0", "false", "no", "off"}
    client = framework.OpenAICompatibleChatModel(
        model=model,
        api_key=api_key,
        base_url=base_url,
        include_temperature=include_temperature,
        max_retries=int(os.getenv("LLM_MAX_RETRIES", "4")),
    )
    return TrackedChatModel(client, role, request_limiter)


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


def run_one(
    example: dict[str, Any],
    *,
    framework_name: str,
    max_router_rounds: int,
    request_limiter: Callable[[], None] | None = None,
) -> dict[str, Any]:
    framework = importlib.import_module(FRAMEWORKS[framework_name])
    router = make_model(framework, "router", request_limiter)
    compiler = make_model(framework, "compiler", request_limiter)
    executor = make_model(framework, "executor", request_limiter)
    records = [
        framework.ContextRecord(
            id=row["record_id"],
            text=row["text"],
            metadata=row["metadata"],
        )
        for row in example["records"]
    ]
    retriever = framework.Retriever(
        records,
        source_description=example["source_description"],
        source_schema=example["source_schema"],
        embedding_model=make_embedding(framework),
    )
    agent = framework.AdaptiveContextRouter(
        router_llm=router,
        abstraction_llm=compiler,
        operator_llm=compiler,
        execution_llm=executor,
        retriever=retriever,
        max_router_rounds=max_router_rounds,
    )
    started = time.monotonic()
    try:
        output = agent.run(example["task"])
        error = None
        answer = output.answer
        working_memory = output.working_memory
        trace = output.trace
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        answer = ""
        working_memory = {}
        trace = list(getattr(agent, "trace", []))
    return {
        "uid": example["uid"],
        "benchmark": example["benchmark"],
        "question_type": example["question_type"],
        "framework": framework_name,
        "task": example["task"],
        "golden_answer": example["golden_answer"],
        "prediction": answer,
        "error": error,
        "router_turns": len(trace),
        "trace": trace,
        "compact_trace": framework.compact_trace(trace),
        "working_memory": working_memory,
        "usage": {
            "router": router.usage(),
            "compiler": compiler.usage(),
            "executor": executor.usage(),
        },
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--framework", choices=sorted(FRAMEWORKS), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-router-rounds", type=int, default=8)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    examples = manifest.load(args.manifest, start=args.start, limit=args.limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    completed: set[str] = set()
    if args.output.exists() and not args.overwrite:
        with args.output.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    completed.add(str(json.loads(line)["uid"]))
                except Exception:
                    pass
    elif args.output.exists():
        args.output.unlink()
    examples = [row for row in examples if row["uid"] not in completed]
    lock = threading.Lock()

    def process(example: dict[str, Any]) -> None:
        row = run_one(
            example,
            framework_name=args.framework,
            max_router_rounds=args.max_router_rounds,
        )
        with lock, args.output.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        print(
            f"[{args.framework}] {row['uid']}: "
            f"turns={row['router_turns']} error={bool(row['error'])}",
            flush=True,
        )

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=max(1, args.workers)
    ) as executor:
        list(executor.map(process, examples))


if __name__ == "__main__":
    main()
