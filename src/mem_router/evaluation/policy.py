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

"""Evaluate a served router checkpoint with terminal Gemini judgments."""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from mem_router.data import manifest
from mem_router.evaluation.benchmarks import benchmark_family
from mem_router.evaluation.metrics import normalize, obvious_abstention, token_f1
from mem_router.evaluation.judge import (
    DEFAULT_GEMINI_BASE_URL,
    DEFAULT_GEMINI_MODEL,
    SharedRequestRateLimiter,
    TrackedModel,
    Usage,
    judge_answer,
)
from mem_router.runtime.run import FRAMEWORKS, make_embedding
from mem_router.data.records import expand_source_records


FRAMEWORK_NAME = os.getenv("TRAJECTORY_FRAMEWORK", "direct-code-minimal")
if FRAMEWORK_NAME not in FRAMEWORKS:
    raise RuntimeError(
        f"Unsupported TRAJECTORY_FRAMEWORK={FRAMEWORK_NAME!r}; "
        f"choose one of {sorted(FRAMEWORKS)}."
    )
framework = importlib.import_module(FRAMEWORKS[FRAMEWORK_NAME])


class StatefulOpenAIChatModel:
    """OpenAI-compatible client that retains router history across rounds."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str,
        timeout_seconds: int | None = None,
        max_retries: int = 4,
        sampling_temperature: float = 0.0,
        sampling_top_p: float = 1.0,
        enable_thinking: bool | None = None,
        json_object_mode: bool = True,
        before_request: Callable[[], None] | None = None,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = (
            int(os.getenv("EVAL_ROUTER_TIMEOUT_SECONDS", "180"))
            if timeout_seconds is None
            else timeout_seconds
        )
        if self.timeout_seconds <= 0:
            raise ValueError("Router timeout must be positive.")
        self.max_retries = max_retries
        self.sampling_temperature = sampling_temperature
        self.sampling_top_p = sampling_top_p
        self.enable_thinking = enable_thinking
        self.json_object_mode = json_object_mode
        self.before_request = before_request
        self.messages: list[dict[str, str]] = []
        self.last_usage: dict[str, int] | None = None
        self.usage_totals = Usage()

    def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 512,
        stop: str | list[str] | None = None,
    ) -> str:
        if not self.messages:
            self.messages.append({"role": "system", "content": system_prompt})
        self.messages.append({"role": "user", "content": user_prompt})
        payload = {
            "model": self.model,
            "messages": self.messages,
            "temperature": self.sampling_temperature,
            "top_p": self.sampling_top_p,
            "max_tokens": max_tokens,
        }
        if stop is not None:
            payload["stop"] = stop
        if self.enable_thinking is not None:
            payload["chat_template_kwargs"] = {
                "enable_thinking": self.enable_thinking
            }
        if self.json_object_mode:
            payload["response_format"] = {"type": "json_object"}
        retryable = {429, 500, 502, 503, 504}
        value: dict[str, Any] | None = None
        # Reserve one additional attempt for a context-length adjustment. A
        # context error can arrive after the ordinary retry budget was spent
        # on transient HTTP failures; reducing max_tokens must still be
        # followed by an actual request rather than falling out of the loop.
        for attempt in range(self.max_retries + 2):
            if self.before_request is not None:
                self.before_request()
            request = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=json.dumps(payload).encode(),
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(
                    request, timeout=self.timeout_seconds
                ) as response:
                    value = json.loads(response.read().decode())
                break
            except urllib.error.HTTPError as exc:
                body = exc.read().decode(errors="replace")
                if exc.code == 400:
                    # A later stateful round can leave too little room for the
                    # configured output reservation. Retry only that round
                    # with the largest safe output instead of losing it.
                    context = re.search(
                        r"maximum context length is (\d+) tokens.*?"
                        r"prompt contains at least (\d+) input tokens",
                        body,
                        flags=re.IGNORECASE,
                    )
                    if context:
                        safe_tokens = max(
                            1, int(context.group(1)) - int(context.group(2)) - 8
                        )
                        if safe_tokens < int(payload["max_tokens"]):
                            payload["max_tokens"] = safe_tokens
                            continue
                if exc.code not in retryable or attempt >= self.max_retries:
                    raise RuntimeError(f"router HTTP error {exc.code}: {body}") from exc
                time.sleep(min(30.0, 2.0**attempt))
            except urllib.error.URLError as exc:
                if attempt >= self.max_retries:
                    raise RuntimeError(f"router connection error: {exc}") from exc
                time.sleep(min(30.0, 2.0**attempt))
        if value is None:
            raise RuntimeError("router request exhausted retries without a response")
        raw_usage = value.get("usage", {})
        input_tokens = int(
            raw_usage.get("prompt_tokens", raw_usage.get("input_tokens", 0)) or 0
        )
        output_tokens = int(
            raw_usage.get("completion_tokens", raw_usage.get("output_tokens", 0)) or 0
        )
        total = int(raw_usage.get("total_tokens", 0) or 0)
        if total > input_tokens + output_tokens:
            output_tokens += total - input_tokens - output_tokens
        self.last_usage = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        }
        self.usage_totals.add(self.last_usage)
        text = str(value["choices"][0]["message"]["content"])
        self.messages.append({"role": "assistant", "content": text})
        return text

    def usage(self) -> dict[str, int]:
        return self.usage_totals.as_dict()


def external_model(role: str, limiter: SharedRequestRateLimiter) -> TrackedModel:
    key = (
        os.getenv(f"TRAJECTORY_{role.upper()}_API_KEY")
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("LLM_API_KEY")
    )
    if not key:
        raise RuntimeError("GEMINI_API_KEY or LLM_API_KEY is required")
    model = os.getenv(f"TRAJECTORY_{role.upper()}_MODEL", DEFAULT_GEMINI_MODEL)
    base_url = os.getenv(f"TRAJECTORY_{role.upper()}_BASE_URL", DEFAULT_GEMINI_BASE_URL)
    thinking_value = os.getenv(f"TRAJECTORY_{role.upper()}_ENABLE_THINKING")
    enable_thinking = None
    if thinking_value is not None:
        enable_thinking = thinking_value.casefold() not in {
            "0", "false", "no", "off"
        }
    limiter_value = os.getenv(
        f"TRAJECTORY_{role.upper()}_USE_SHARED_LIMITER", "1"
    )
    use_shared_limiter = limiter_value.casefold() not in {
        "0", "false", "no", "off"
    }
    client = framework.OpenAICompatibleChatModel(
        model=model,
        api_key=key,
        base_url=base_url,
        include_temperature=True,
        reasoning_effort=(
            os.getenv(f"TRAJECTORY_{role.upper()}_REASONING_EFFORT")
            or os.getenv("LLM_REASONING_EFFORT")
        ),
        enable_thinking=enable_thinking,
        max_retries=int(os.getenv("TRAJECTORY_API_MAX_RETRIES", "6")),
    )
    return TrackedModel(
        client,
        role=role,
        before_request=limiter.acquire if use_shared_limiter else None,
        forced_temperature=0.0,
    )


def evaluate_one(
    example: dict[str, Any],
    *,
    sample_index: int = 0,
    router_model: str,
    router_base_url: str,
    router_api_key: str,
    router_temperature: float,
    router_top_p: float,
    max_router_rounds: int,
    limiter: SharedRequestRateLimiter,
) -> dict[str, Any]:
    thinking_value = os.getenv("EVAL_ROUTER_ENABLE_THINKING")
    enable_thinking = None
    if thinking_value is not None:
        enable_thinking = thinking_value.casefold() not in {
            "0", "false", "no", "off"
        }
    json_object_mode = os.getenv(
        "EVAL_ROUTER_JSON_OBJECT", "1"
    ).casefold() not in {"0", "false", "no", "off"}
    max_repairs = int(os.getenv("TRAJECTORY_ROUTER_MAX_REPAIRS", "1"))
    if max_repairs < 0:
        raise ValueError("TRAJECTORY_ROUTER_MAX_REPAIRS must be nonnegative")
    router_model_client = StatefulOpenAIChatModel(
        model=router_model,
        api_key=router_api_key,
        base_url=router_base_url,
        sampling_temperature=router_temperature,
        sampling_top_p=router_top_p,
        enable_thinking=enable_thinking,
        json_object_mode=json_object_mode,
        before_request=(
            limiter.acquire
            if os.getenv("EVAL_ROUTER_USE_SHARED_LIMITER", "0").casefold()
            not in {"0", "false", "no", "off"}
            else None
        ),
    )
    compiler = external_model("compiler", limiter)
    executor = external_model("executor", limiter)
    judge = external_model("judge", limiter)
    source_records = expand_source_records(
        example["records"],
        max_file_records=int(os.getenv("TRAJECTORY_MAX_FILE_RECORDS", "100000")),
    )
    records = [
        framework.ContextRecord(
            id=row["record_id"],
            text=row["text"],
            metadata=row["metadata"],
        )
        for row in source_records
    ]
    retriever = framework.Retriever(
        records,
        source_description=example["source_description"],
        source_schema=example["source_schema"],
        embedding_model=make_embedding(framework),
    )
    agent = framework.AdaptiveContextRouter(
        router_llm=router_model_client,
        abstraction_llm=compiler,
        operator_llm=compiler,
        execution_llm=executor,
        retriever=retriever,
        max_router_rounds=max_router_rounds,
        max_repairs=max_repairs,
        max_evidence_chars=int(
            os.getenv("TRAJECTORY_MAX_EVIDENCE_CHARS", "14000")
        ),
    )
    started = time.monotonic()
    judge_error = None
    try:
        output = agent.run(example["task"])
    except Exception as exc:
        judgment = {
            "correct": False,
            "reason": "pipeline error",
            "raw": "",
            "exact_match": False,
            "answer_f1": 0.0,
        }
        error = f"{type(exc).__name__}: {exc}"
        prediction = ""
        trace = list(getattr(agent, "trace", []))
        working_memory = {}
    else:
        error = None
        prediction = output.answer
        trace = output.trace
        working_memory = output.working_memory
        if obvious_abstention(prediction, example["golden_answer"]):
            judgment = {
                "correct": False,
                "reason": "explicit abstention; LLM judge skipped",
                "raw": "",
                "exact_match": False,
                "answer_f1": token_f1(
                    prediction, example["golden_answer"]
                ),
            }
        else:
            try:
                judgment = judge_answer(
                    judge,
                    question=example["task"],
                    reference_answer=example["golden_answer"],
                    candidate_answer=prediction,
                )
            except Exception as exc:
                judge_error = f"{type(exc).__name__}: {exc}"
                judgment = {
                    "correct": False,
                    "reason": "terminal judge error; prediction preserved",
                    "raw": "",
                    "exact_match": (
                        normalize(prediction)
                        == normalize(example["golden_answer"])
                    ),
                    "answer_f1": token_f1(
                        prediction, example["golden_answer"]
                    ),
                }

    return {
        "uid": example["uid"],
        "benchmark": example["benchmark"],
        "question_type": example["question_type"],
        "framework": FRAMEWORK_NAME,
        "sample_index": sample_index,
        "task": example["task"],
        "golden_answer": example["golden_answer"],
        "prediction": prediction,
        "judge": judgment,
        "reward": float(bool(judgment["correct"])),
        "answer_exact": normalize(prediction) == normalize(example["golden_answer"]),
        "answer_f1": token_f1(prediction, example["golden_answer"]),
        "router_turns": len(trace),
        "trace": trace,
        "compact_trace": framework.compact_trace(trace),
        "working_memory": working_memory,
        "router_validation_events": list(
            getattr(agent, "router_validation_events", [])
        ),
        "collection_controls": {
            "json_object_mode": json_object_mode,
            "max_repairs": max_repairs,
            "forced_first_action_mode": os.getenv(
                "TRAJECTORY_FORCE_FIRST_ACTION_MODE", "neutral"
            ),
        },
        "usage": {
            "router": router_model_client.usage(),
            "compiler": compiler.usage(),
            "executor": executor.usage(),
            "judge": judge.usage(),
        },
        "error": error,
        "judge_error": judge_error,
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    unique_examples = len(
        {str(row["uid"]) for row in rows if row.get("uid") is not None}
    )
    usage: dict[str, dict[str, int]] = {
        role: {
            "calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
        }
        for role in ("router", "compiler", "executor", "judge")
    }
    actions: Counter[str] = Counter()
    synthesis_levels: Counter[str] = Counter()
    repaired_trajectories = 0
    total_router_repairs = 0
    failed_validation_events = 0
    families: dict[str, dict[str, int]] = {}
    for row in rows:
        family = benchmark_family(str(row.get("benchmark", "unknown")))
        family_values = families.setdefault(family, {"correct": 0, "total": 0})
        family_values["correct"] += int(bool(row.get("reward")))
        family_values["total"] += 1
        events = row.get("router_validation_events", []) or []
        repairs = sum(int(event.get("repair_count", 0) or 0) for event in events)
        repaired_trajectories += int(repairs > 0)
        total_router_repairs += repairs
        failed_validation_events += sum(
            not bool(event.get("success")) for event in events
        )
        for role, values in row.get("usage", {}).items():
            for name in usage[role]:
                usage[role][name] += int(values.get(name, 0) or 0)
        for item in row.get("trace", []):
            action = item.get("action", {})
            actions[str(action.get("action", "UNKNOWN"))] += 1
            if action.get("action") == "SYNTHESIZE":
                synthesis_levels[str(action.get("level", "UNKNOWN"))] += 1
    external = {
        name: sum(usage[role][name] for role in ("compiler", "executor", "judge"))
        for name in next(iter(usage.values()))
    }
    all_roles = {
        name: sum(usage[role][name] for role in usage)
        for name in next(iter(usage.values()))
    }
    family_metrics = {
        name: {**values, "accuracy": values["correct"] / values["total"]}
        for name, values in sorted(families.items())
    }
    return {
        "examples": count,
        "unique_examples": unique_examples,
        "trajectories": count,
        "llm_judge_accuracy": (
            sum(float(row["reward"]) for row in rows) / count if count else None
        ),
        "macro_llm_judge_accuracy": (
            sum(values["accuracy"] for values in family_metrics.values())
            / len(family_metrics)
            if family_metrics
            else None
        ),
        "families": family_metrics,
        "normalized_exact_match": (
            sum(float(row["answer_exact"]) for row in rows) / count if count else None
        ),
        "token_f1": (
            sum(float(row["answer_f1"]) for row in rows) / count if count else None
        ),
        "pipeline_error_rate": (
            sum(bool(row.get("error")) for row in rows) / count if count else None
        ),
        "judge_error_rate": (
            sum(bool(row.get("judge_error")) for row in rows) / count
            if count
            else None
        ),
        "mean_router_turns": (
            sum(int(row["router_turns"]) for row in rows) / count if count else None
        ),
        "actions": dict(sorted(actions.items())),
        "synthesis_levels": dict(sorted(synthesis_levels.items())),
        "router_validation": {
            "repaired_trajectories": repaired_trajectories,
            "total_repairs": total_router_repairs,
            "failed_events": failed_validation_events,
        },
        "usage": {**usage, "external": external, "all": all_roles},
        "mean_usage_per_example": {
            role: {
                name: round(value / count, 3) if count else None
                for name, value in values.items()
            }
            for role, values in {
                **usage,
                "external": external,
                "all": all_roles,
            }.items()
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--framework",
        choices=sorted(FRAMEWORKS),
        default=FRAMEWORK_NAME,
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path)
    parser.add_argument("--router-model", required=True)
    parser.add_argument("--router-base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--router-api-key", default="local")
    parser.add_argument("--router-temperature", type=float, default=0.0)
    parser.add_argument("--router-top-p", type=float, default=1.0)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--sample-start-index", type=int, default=0)
    parser.add_argument("--samples-per-example", type=int, default=1)
    parser.add_argument("--max-router-rounds", type=int, default=6)
    parser.add_argument("--requests-per-second", type=float, default=3.0)
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument(
        "--omit-golden-answer",
        action="store_true",
        help=(
            "Do not persist golden_answer in trajectory rows. The answer is "
            "still used for judging and remains available in the manifest."
        ),
    )
    return parser.parse_args()


def select_shard(
    examples: list[dict[str, Any]],
    *,
    shard_id: int,
    num_shards: int,
) -> list[dict[str, Any]]:
    """Select a stable modulo shard, preserving manifest order."""
    if num_shards < 1:
        raise ValueError("num-shards must be at least 1")
    if shard_id < 0 or shard_id >= num_shards:
        raise ValueError("shard-id must satisfy 0 <= shard-id < num-shards")
    return examples[shard_id::num_shards]


def evaluation_plan(
    examples: list[dict[str, Any]],
    existing: dict[tuple[str, int], dict[str, Any]],
    *,
    samples_per_example: int,
    sample_start_index: int = 0,
    retry_errors: bool,
) -> list[tuple[dict[str, Any], int]]:
    """Return missing trajectory samples without repeating completed work."""
    if sample_start_index < 0 or sample_start_index >= samples_per_example:
        raise ValueError(
            "sample-start-index must satisfy 0 <= start < samples-per-example"
        )
    if samples_per_example < 1:
        raise ValueError("samples-per-example must be at least 1")
    completed = {
        key
        for key, row in existing.items()
        if not (
            retry_errors
            and (row.get("error") or row.get("judge_error"))
        )
    }
    return [
        (example, sample_index)
        for example in examples
        for sample_index in range(sample_start_index, samples_per_example)
        if (str(example["uid"]), sample_index) not in completed
    ]


def rewrite_rows(output: Path, rows: list[dict[str, Any]]) -> None:
    """Atomically compact an output to one row per trajectory key."""
    temporary = output.with_name(f".{output.name}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in sorted(
            rows,
            key=lambda value: (
                str(value["uid"]), int(value.get("sample_index", 0))
            ),
        ):
            handle.write(
                json.dumps(row, ensure_ascii=False, default=str) + "\n"
            )
    temporary.replace(output)


def main() -> int:
    global FRAMEWORK_NAME, framework
    args = parse_args()
    FRAMEWORK_NAME = args.framework
    framework = importlib.import_module(FRAMEWORKS[FRAMEWORK_NAME])
    examples = manifest.load_shard(
        args.manifest,
        start=args.start,
        limit=args.limit,
        shard_id=args.shard_id,
        num_shards=args.num_shards,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    by_key: dict[tuple[str, int], dict[str, Any]] = {}
    if args.output.exists():
        for line in args.output.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                key = (str(row["uid"]), int(row.get("sample_index", 0)))
                by_key[key] = row
    if args.omit_golden_answer and by_key:
        for row in by_key.values():
            row.pop("golden_answer", None)
        rewrite_rows(args.output, list(by_key.values()))
    plan = evaluation_plan(
        examples,
        by_key,
        samples_per_example=args.samples_per_example,
        sample_start_index=args.sample_start_index,
        retry_errors=args.retry_errors,
    )
    limiter = SharedRequestRateLimiter(args.requests_per_second)
    lock = threading.Lock()

    def process(item: tuple[dict[str, Any], int]) -> None:
        example, sample_index = item
        row = evaluate_one(
            example,
            sample_index=sample_index,
            router_model=args.router_model,
            router_base_url=args.router_base_url,
            router_api_key=args.router_api_key,
            router_temperature=args.router_temperature,
            router_top_p=args.router_top_p,
            max_router_rounds=args.max_router_rounds,
            limiter=limiter,
        )
        if args.omit_golden_answer:
            row.pop("golden_answer", None)
        key = (str(row["uid"]), sample_index)
        with lock, args.output.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            handle.flush()
            by_key[key] = row
        status = "correct" if row["reward"] else "wrong"
        print(
            f"{row['uid']} sample={sample_index} {status} "
            f"turns={row['router_turns']} error={bool(row['error'])}",
            flush=True,
        )

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=max(1, args.workers)
    ) as pool:
        list(pool.map(process, plan))

    rows = list(by_key.values())
    summary = summarize(rows)
    summary_path = args.summary_output or args.output.with_suffix(".summary.json")
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
