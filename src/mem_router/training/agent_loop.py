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

"""Closed-loop benchmark-neutral trajectory environment for verl GRPO."""

from __future__ import annotations

import asyncio
import dataclasses
import importlib
import json
import os
import time
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from uuid import uuid4

from mem_router.runtime.run import FRAMEWORKS, make_embedding
from mem_router.data.records import expand_source_records


FRAMEWORK_NAME = os.getenv("TRAJECTORY_FRAMEWORK", "direct-code-minimal")
if FRAMEWORK_NAME not in FRAMEWORKS:
    raise RuntimeError(
        f"Unsupported TRAJECTORY_FRAMEWORK={FRAMEWORK_NAME!r}; "
        f"choose one of {sorted(FRAMEWORKS)}."
    )
framework = importlib.import_module(FRAMEWORKS[FRAMEWORK_NAME])
from verl.experimental.agent_loop.agent_loop import (
    AgentLoopBase,
    AgentLoopOutput,
    register,
)
from verl.utils.profiler import simple_timer
from verl.utils.rollout_trace import rollout_trace_op
from verl.workers.rollout.replica import TokenOutput

from mem_router.evaluation.metrics import normalize, obvious_abstention, token_f1
from mem_router.evaluation.judge import (
    DEFAULT_GEMINI_BASE_URL,
    DEFAULT_GEMINI_MODEL,
    SharedRequestRateLimiter,
    TrackedModel,
    Usage,
    extract_json_object,
    judge_answer,
    judge_answer_with_evidence,
    usage_metrics,
)


_PROCESS_LIMITER: SharedRequestRateLimiter | None = None


def compute_trajectory_reward(
    *,
    correct: bool,
    answer_f1: float,
    trajectory_valid: bool,
    mode: str,
    evidence_sufficient: bool = False,
) -> tuple[float, dict[str, float]]:
    """Return the controlled terminal reward and auditable components."""
    accuracy = float(bool(correct))
    evidence = float(bool(evidence_sufficient))
    bounded_f1 = min(1.0, max(0.0, float(answer_f1)))
    validity = float(bool(trajectory_valid))
    if mode == "binary":
        components = {
            "reward_accuracy_component": accuracy,
            "reward_evidence_component": 0.0,
            "reward_f1_component": 0.0,
            "reward_validity_component": 0.0,
        }
    elif mode == "light_shaped":
        components = {
            "reward_accuracy_component": 0.90 * accuracy,
            "reward_evidence_component": 0.0,
            "reward_f1_component": 0.08 * bounded_f1,
            "reward_validity_component": 0.02 * validity,
        }
    elif mode == "evidence_aware":
        components = {
            "reward_accuracy_component": 0.85 * accuracy,
            "reward_evidence_component": 0.10 * evidence,
            "reward_f1_component": 0.03 * bounded_f1,
            "reward_validity_component": 0.02 * validity,
        }
    else:
        raise ValueError(
            f"Unsupported TRAJECTORY_REWARD_MODE={mode!r}; choose binary, "
            "light_shaped, or evidence_aware."
        )
    return round(sum(components.values()), 6), components


def _process_limiter() -> SharedRequestRateLimiter:
    global _PROCESS_LIMITER
    if _PROCESS_LIMITER is None:
        _PROCESS_LIMITER = SharedRequestRateLimiter(
            float(os.getenv("TRAJECTORY_API_REQUESTS_PER_SECOND", "0.75"))
        )
    return _PROCESS_LIMITER


def _role_value(role: str, suffix: str, default: str = "") -> str:
    return (
        os.getenv(f"TRAJECTORY_{role.upper()}_{suffix}")
        or os.getenv(f"{role.upper()}_{suffix}")
        or default
    )


def make_external_model(role: str) -> TrackedModel:
    model = _role_value(role, "MODEL", DEFAULT_GEMINI_MODEL)
    base_url = _role_value(role, "BASE_URL", DEFAULT_GEMINI_BASE_URL)
    api_key = (
        _role_value(role, "API_KEY")
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("LLM_API_KEY")
    )
    if not api_key:
        raise RuntimeError(
            f"Missing TRAJECTORY_{role.upper()}_API_KEY, GEMINI_API_KEY, "
            "or LLM_API_KEY."
        )
    client = framework.OpenAICompatibleChatModel(
        model=model,
        api_key=api_key,
        base_url=base_url,
        include_temperature=True,
        max_retries=int(os.getenv("TRAJECTORY_API_MAX_RETRIES", "6")),
        retry_base_seconds=float(
            os.getenv("TRAJECTORY_API_RETRY_BASE_SECONDS", "2")
        ),
    )
    return TrackedModel(
        client,
        role=role,
        before_request=_process_limiter().acquire,
        forced_temperature=0.0,
    )


class _PolicyPlaceholder:
    def complete(self, **_: Any) -> str:
        raise RuntimeError("The trainable router must be generated by verl.")


def _plain(value: Any) -> Any:
    if hasattr(value, "item"):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    return value


def _example_from_kwargs(kwargs: Mapping[str, Any]) -> dict[str, Any]:
    extra_info = _plain(kwargs.get("extra_info", {}))
    if not isinstance(extra_info, Mapping):
        raise ValueError("trajectory dataset row has no extra_info object")
    example = _plain(extra_info.get("trajectory_example", extra_info))
    if isinstance(example, str):
        example = json.loads(example)
    if not isinstance(example, Mapping):
        raise ValueError("extra_info.trajectory_example must be an object")
    required_nonempty = ("uid", "task", "records")
    missing = [key for key in required_nonempty if not example.get(key)]
    if "golden_answer" not in example or example["golden_answer"] is None:
        missing.append("golden_answer")
    if missing:
        raise ValueError(f"trajectory example is missing: {missing}")
    return dict(example)


def build_router(example: Mapping[str, Any]) -> tuple[Any, TrackedModel, TrackedModel]:
    compiler = make_external_model("compiler")
    executor = make_external_model("executor")
    source_records = expand_source_records(
        example["records"],
        max_file_records=int(os.getenv("TRAJECTORY_MAX_FILE_RECORDS", "100000")),
    )
    records = [
        framework.ContextRecord(
            id=str(row["record_id"]),
            text=str(row["text"]),
            metadata=dict(row.get("metadata", {})),
        )
        for row in source_records
    ]
    retriever = framework.Retriever(
        records,
        source_description=str(example.get("source_description", "")),
        source_schema=dict(example.get("source_schema", {})),
        embedding_model=make_embedding(framework),
    )
    router = framework.AdaptiveContextRouter(
        router_llm=_PolicyPlaceholder(),
        abstraction_llm=compiler,
        operator_llm=compiler,
        execution_llm=executor,
        retriever=retriever,
        max_router_rounds=int(
            os.getenv("TRAJECTORY_MAX_ROUTER_ROUNDS", "6")
        ),
        max_repairs=0,
    )
    return router, compiler, executor


def _trace_item(round_index: int, router_input: str, raw: str, action: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "round": round_index,
        "router_input": json.loads(router_input),
        "router_output": raw,
        "action": dict(action),
        "program": {
            "operations": [
                {
                    "op": str(action["action"]).lower(),
                    **{key: value for key, value in action.items() if key != "action"},
                }
            ]
        },
        "results": [],
    }


def execute_action(
    router: Any,
    *,
    task: str,
    round_index: int,
    router_input: str,
    raw: str,
    action: Mapping[str, Any],
) -> bool:
    """Apply one validated non-accept action and update router state."""
    trace_item = _trace_item(round_index, router_input, raw, action)
    synthesized_program = None
    if action["action"] == framework.parent.base.ACTION_CALL_PRIMITIVE:
        feedback = router.tools.execute(action["primitive"], action["arguments"])
        result_kind = "primitive"
        origin = str(action["primitive"])
    else:
        synthesized_program, feedback = router._synthesize(task, action)
        trace_item["synthesized_program"] = synthesized_program
        result_kind = "synthesize"
        origin = str(
            (synthesized_program or {}).get("name", "synthesized_program")
        )

    added = 0
    if feedback["status"] == "SUCCESS":
        added = router._retain(feedback.get("content", []), origin=origin)
    feedback["new_evidence_count"] = added
    temporary = framework.parent.base.previous.fixed.base.TemporaryResult(
        id=framework.parent.base.previous.fixed.base.new_id("result"),
        kind=result_kind,
        content=feedback,
    )
    trace_item["results"].append(dataclasses.asdict(temporary))
    router.feedback_history.append(
        {
            "round": round_index,
            "action": dict(action),
            "result": router._feedback_summary(feedback),
        }
    )
    router.trace.append(trace_item)
    return feedback.get("status") == "SUCCESS"


@register("trajectory")
class TrajectoryAgentLoop(AgentLoopBase):
    """Generate all router rounds and score only final answer correctness."""

    def __init__(
        self,
        *args: Any,
        max_router_rounds: int = 6,
        router_max_tokens: int = 512,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.max_router_rounds = int(
            os.getenv("TRAJECTORY_MAX_ROUTER_ROUNDS", str(max_router_rounds))
        )
        self.router_max_tokens = int(
            os.getenv("TRAJECTORY_ROUTER_MAX_TOKENS", str(router_max_tokens))
        )
        self.max_repairs = int(
            os.getenv("TRAJECTORY_ROUTER_MAX_REPAIRS", "1")
        )
        if self.max_repairs < 0:
            raise ValueError("TRAJECTORY_ROUTER_MAX_REPAIRS must be nonnegative")
        self.prompt_length = self.rollout_config.prompt_length
        self.response_length = self.rollout_config.response_length

    async def _append_next_router_input(
        self,
        sequence_ids: list[int],
        response_ids: list[int],
        response_mask: list[int],
        response_logprobs: list[float],
        router_input: str,
    ) -> bool:
        observation_ids = await self.apply_chat_template(
            [{"role": "user", "content": router_input}],
            remove_system_prompt=True,
        )
        if len(response_ids) + len(observation_ids) >= self.response_length:
            return False
        sequence_ids.extend(observation_ids)
        response_ids.extend(observation_ids)
        response_mask.extend([0] * len(observation_ids))
        if response_logprobs:
            response_logprobs.extend([0.0] * len(observation_ids))
        return True

    async def _generate_router_action(
        self,
        *,
        request_id: str,
        sequence_ids: list[int],
        response_ids: list[int],
        response_mask: list[int],
        response_logprobs: list[float],
        sampling_params: Mapping[str, Any],
        router_usage: Usage,
        metrics: dict[str, Any],
    ) -> tuple[str, bool]:
        remaining = self.response_length - len(response_ids)
        if remaining <= 1:
            return "", False
        params = dict(sampling_params)
        params["max_tokens"] = min(self.router_max_tokens, remaining)
        router_usage.calls += 1
        router_usage.input_tokens += len(sequence_ids)
        with simple_timer("generate_sequences", metrics):
            output: TokenOutput = await self.server_manager.generate(
                # Verl uses this key only to keep every turn of one trajectory
                # on the same rollout replica. The server client still creates
                # a distinct vLLM request ID for every turn.
                request_id=request_id,
                prompt_ids=sequence_ids,
                sampling_params=params,
            )
        token_ids = list(output.token_ids[:remaining])
        router_usage.output_tokens += len(token_ids)
        if not token_ids:
            return "", False
        sequence_ids.extend(token_ids)
        response_ids.extend(token_ids)
        response_mask.extend([1] * len(token_ids))
        if output.log_probs:
            response_logprobs.extend(output.log_probs[: len(token_ids)])
        raw = self.tokenizer.decode(token_ids, skip_special_tokens=True).strip()
        return raw, True

    @rollout_trace_op
    async def run(
        self, sampling_params: dict[str, Any], **kwargs: Any
    ) -> AgentLoopOutput:
        started = time.monotonic()
        metrics: dict[str, Any] = {}
        router_usage = Usage()
        action_counts: Counter[str] = Counter()
        synthesis_level_counts: Counter[str] = Counter()
        primitive_successes = 0
        router_repairs = 0
        router_validation_failures = 0
        trajectory_valid = True
        normal_accept = False
        budget_termination = False
        prediction = ""
        judge_result: dict[str, Any] = {
            "correct": False,
            "evidence_sufficient": False,
            "exact_match": False,
            "answer_f1": 0.0,
        }
        error = ""
        reward_mode = os.getenv("TRAJECTORY_REWARD_MODE", "binary")

        try:
            example = _example_from_kwargs(kwargs)
            router, compiler, executor = build_router(example)
            judge = make_external_model("judge")
            router.max_router_rounds = self.max_router_rounds
            router.reset_task_state()
            task = str(example["task"])
            reference = str(example["golden_answer"])

            initial_router_input = router._router_input(task, 0)
            prompt_ids = await self.apply_chat_template(
                [
                    {"role": "system", "content": framework.ROUTER_PROMPT},
                    {"role": "user", "content": initial_router_input},
                ]
            )
            sequence_ids = list(prompt_ids)
            response_ids: list[int] = []
            response_mask: list[int] = []
            response_logprobs: list[float] = []
            # Reuse one load-balancer key across rounds so vLLM can reuse the
            # exact token prefix accumulated by this trajectory. This does not
            # alter prompts, sampling parameters, generated-token limits, or
            # policy masks.
            trajectory_request_id = uuid4().hex

            for round_index in range(self.max_router_rounds):
                current_input = router._router_input(task, round_index)
                raw, generated = await self._generate_router_action(
                    request_id=trajectory_request_id,
                    sequence_ids=sequence_ids,
                    response_ids=response_ids,
                    response_mask=response_mask,
                    response_logprobs=response_logprobs,
                    sampling_params=sampling_params,
                    router_usage=router_usage,
                    metrics=metrics,
                )
                if not generated:
                    trajectory_valid = False
                    error = "router generation was empty or exceeded token budget"
                    break
                action = None
                for repair_index in range(self.max_repairs + 1):
                    try:
                        action = router._validate_router_action(
                            extract_json_object(raw)
                        )
                        break
                    except Exception as exc:
                        if repair_index >= self.max_repairs:
                            router_validation_failures += 1
                            error = (
                                "invalid router action after "
                                f"{repair_index} repair(s): "
                                f"{type(exc).__name__}: {exc}"
                            )
                            break
                        repair_prompt = json.dumps(
                            {
                                "repair_instruction": (
                                    "Correct the previous output while preserving "
                                    "the original request. Return JSON only."
                                ),
                                "validation_error": str(exc),
                                "previous_output": raw[:8000],
                                "original_request": current_input,
                            },
                            ensure_ascii=False,
                            indent=2,
                        )
                        appended = await self._append_next_router_input(
                            sequence_ids,
                            response_ids,
                            response_mask,
                            response_logprobs,
                            repair_prompt,
                        )
                        if not appended:
                            error = "router repair exceeded trajectory response budget"
                            break
                        router_repairs += 1
                        raw, generated = await self._generate_router_action(
                            request_id=trajectory_request_id,
                            sequence_ids=sequence_ids,
                            response_ids=response_ids,
                            response_mask=response_mask,
                            response_logprobs=response_logprobs,
                            sampling_params=sampling_params,
                            router_usage=router_usage,
                            metrics=metrics,
                        )
                        if not generated:
                            error = "router repair generation was empty"
                            break
                if action is None:
                    trajectory_valid = False
                    break

                action_name = str(action["action"])
                action_counts[action_name] += 1
                if action_name == framework.parent.base.ACTION_SYNTHESIZE:
                    synthesis_level_counts[str(action.get("level", ""))] += 1
                if action_name == framework.parent.base.ACTION_ACCEPT:
                    item = _trace_item(
                        round_index,
                        router._router_input(task, round_index),
                        raw,
                        action,
                    )
                    item["accepted_evidence_count"] = len(router.evidence)
                    router.trace.append(item)
                    normal_accept = True
                    prediction = await asyncio.to_thread(router._answer, task)
                    break

                succeeded = await asyncio.to_thread(
                    execute_action,
                    router,
                    task=task,
                    round_index=round_index,
                    router_input=current_input,
                    raw=raw,
                    action=action,
                )
                primitive_successes += int(succeeded)

                if round_index + 1 >= self.max_router_rounds:
                    continue
                next_input = router._router_input(task, round_index + 1)
                appended = await self._append_next_router_input(
                    sequence_ids,
                    response_ids,
                    response_mask,
                    response_logprobs,
                    next_input,
                )
                if not appended:
                    trajectory_valid = False
                    error = "next router state exceeded trajectory response budget"
                    break
            else:
                budget_termination = True
                router.trace.append(
                    {
                        "round": self.max_router_rounds,
                        "action": {
                            "action": framework.parent.base.ACTION_ACCEPT,
                            "reason": "router round budget exhausted",
                        },
                        "results": [],
                        "accepted_evidence_count": len(router.evidence),
                        "automatic_budget_termination": True,
                    }
                )
                prediction = await asyncio.to_thread(router._answer, task)

            if prediction and reward_mode == "evidence_aware":
                judge_result = await asyncio.to_thread(
                    judge_answer_with_evidence,
                    judge,
                    question=task,
                    reference_answer=reference,
                    candidate_answer=prediction,
                    retained_evidence=router._bounded_evidence(),
                )
            elif prediction and obvious_abstention(prediction, reference):
                judge_result = {
                    "correct": False,
                    "evidence_sufficient": False,
                    "reason": "explicit abstention; LLM judge skipped",
                    "exact_match": False,
                    "answer_f1": token_f1(prediction, reference),
                }
            elif prediction:
                judge_result = await asyncio.to_thread(
                    judge_answer,
                    judge,
                    question=task,
                    reference_answer=reference,
                    candidate_answer=prediction,
                )

            role_usage = {
                "router": router_usage.as_dict(),
                "compiler": compiler.usage(),
                "executor": executor.usage(),
                "judge": judge.usage(),
            }
            accuracy = float(bool(judge_result["correct"]))
            answer_f1 = float(judge_result["answer_f1"])
            reward, reward_components = compute_trajectory_reward(
                correct=bool(accuracy),
                answer_f1=answer_f1,
                trajectory_valid=trajectory_valid,
                mode=reward_mode,
                evidence_sufficient=bool(
                    judge_result.get("evidence_sufficient", False)
                ),
            )
            reward_info = {
                "accuracy": accuracy,
                "training_reward": reward,
                "light_shaped_reward": float(reward_mode == "light_shaped"),
                "evidence_aware_reward": float(reward_mode == "evidence_aware"),
                "exact_match": float(bool(judge_result["exact_match"])),
                "answer_f1": answer_f1,
                "evidence_sufficient": float(
                    bool(judge_result.get("evidence_sufficient", False))
                ),
                "trajectory_valid": float(trajectory_valid),
                **reward_components,
                "rollout_exception": 0.0,
                "normal_accept": float(normal_accept),
                "budget_termination": float(budget_termination),
                "router_rounds": float(router_usage.calls),
                "primitive_successes": float(primitive_successes),
                "call_primitive_actions": float(
                    action_counts[framework.parent.base.ACTION_CALL_PRIMITIVE]
                ),
                "synthesize_actions": float(
                    action_counts[framework.parent.base.ACTION_SYNTHESIZE]
                ),
                "synthesize_compose_actions": float(
                    synthesis_level_counts["compose"]
                ),
                "synthesize_code_actions": float(
                    synthesis_level_counts["code"]
                ),
                "accept_actions": float(
                    action_counts[framework.parent.base.ACTION_ACCEPT]
                ),
                "router_repairs": float(router_repairs),
                "router_validation_failures": float(
                    router_validation_failures
                ),
                **usage_metrics(role_usage),
            }
            trajectory_record = {
                "uid": str(example["uid"]),
                "framework": FRAMEWORK_NAME,
                "prediction": prediction,
                "reference_answer": reference,
                "judge": judge_result,
                "reward": reward,
                "reward_mode": reward_mode,
                "error": error,
                "compact_trace": framework.compact_trace(router.trace),
                "router_repairs": router_repairs,
                "router_validation_failures": router_validation_failures,
                "usage": role_usage,
                "elapsed_seconds": round(time.monotonic() - started, 3),
            }
        except Exception as exc:
            trajectory_valid = False
            error = f"{type(exc).__name__}: {exc}"
            # Do not silently turn provider/framework exceptions into ordinary
            # policy failures. The numeric flag lets the trainer reject a
            # broadly corrupted rollout batch before computing an update, while
            # this concise message preserves the actual cause in the run log.
            print(f"[trajectory-rollout-exception] {error}", flush=True)
            prompt_ids = await self.apply_chat_template(
                list(kwargs.get("raw_prompt", []))
            )
            response_ids = [self.tokenizer.eos_token_id]
            response_mask = [1]
            response_logprobs = []
            reward = 0.0
            reward_info = {
                "accuracy": 0.0,
                "training_reward": 0.0,
                "light_shaped_reward": float(reward_mode == "light_shaped"),
                "evidence_aware_reward": float(reward_mode == "evidence_aware"),
                "exact_match": 0.0,
                "answer_f1": 0.0,
                "evidence_sufficient": 0.0,
                "trajectory_valid": 0.0,
                "reward_accuracy_component": 0.0,
                "reward_evidence_component": 0.0,
                "reward_f1_component": 0.0,
                "reward_validity_component": 0.0,
                "rollout_exception": 1.0,
                "normal_accept": 0.0,
                "budget_termination": 0.0,
                "router_rounds": float(router_usage.calls),
                "primitive_successes": 0.0,
                "call_primitive_actions": 0.0,
                "synthesize_actions": 0.0,
                "synthesize_compose_actions": 0.0,
                "synthesize_code_actions": 0.0,
                "accept_actions": 0.0,
                "router_repairs": float(router_repairs),
                "router_validation_failures": float(
                    router_validation_failures
                ),
                **usage_metrics({"router": router_usage.as_dict()}),
            }
            trajectory_record = {
                "uid": "",
                "framework": FRAMEWORK_NAME,
                "prediction": "",
                "reward": 0.0,
                "reward_mode": reward_mode,
                "error": error,
                "usage": {"router": router_usage.as_dict()},
                "elapsed_seconds": round(time.monotonic() - started, 3),
            }

        return AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=response_ids[: self.response_length],
            response_mask=response_mask[: self.response_length],
            response_logprobs=(
                response_logprobs[: self.response_length]
                if response_logprobs
                else None
            ),
            reward_score=reward,
            num_turns=max(2, int(router_usage.calls) * 2),
            metrics=metrics,
            extra_fields={
                "reward_extra_info": reward_info,
                "trajectory_record": trajectory_record,
                "turn_scores": [reward] * int(router_usage.calls),
                "tool_rewards": [],
            },
        )


@register("multibench_trajectory")
class MemRouterAgentLoop(TrajectoryAgentLoop):
    """Compatibility registration used by released GRPO Parquet files."""
