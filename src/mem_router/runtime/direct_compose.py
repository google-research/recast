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

"""Adaptive router variant that owns primitive composition.

This module is intentionally additive.  The original
``mem_router.runtime.synthesis_v2`` remains unchanged.

The responsibility boundary in this variant is:

* ``CALL_PRIMITIVE``: the router emits one complete primitive call;
* ``SYNTHESIZE/compose``: the router emits the complete primitive program;
* ``SYNTHESIZE/code``: the router specifies the evidence computation and the
  frozen compiler translates that specification into Python;
* ``ACCEPT_CONTEXT``: the router accepts the retained evidence.

Consequently, compose never calls the compiler LLM.  Its program is validated
and executed by the same deterministic runtime used by the original framework.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import time
from collections.abc import Mapping
from typing import Any

import mem_router.runtime.synthesis_v2 as previous


# Preserve the ancestry expected by the shared trajectory loop.
parent = previous.parent


ROUTER_PROMPT = f"""
You are a low-cost adaptive evidence router. Prepare compact, source-grounded
context for a separate large executor. Do not answer the task.

Choose exactly one action per round and return JSON only.

Call one primitive:
{{
  "action": "CALL_PRIMITIVE",
  "evidence_goal": "evidence or computed result this call must produce",
  "primitive": "relational|lexical|semantic",
  "arguments": {{}},
  "reason": "brief reason"
}}

Compose two or more primitive calls yourself:
{{
  "action": "SYNTHESIZE",
  "level": "compose",
  "evidence_goal": "evidence or computed result this program must produce",
  "program": {{
    "name": "short_program_name",
    "description": "evidence produced",
    "steps": [
      {{
        "id": "step_name",
        "primitive": "relational|lexical|semantic",
        "input": "source",
        "arguments": {{}}
      }}
    ],
    "emit": ["final_step_name"]
  }},
  "reason": "why connected primitive calls are needed"
}}

Request Python generation for an operation outside primitive composition:
{{
  "action": "SYNTHESIZE",
  "level": "code",
  "evidence_goal": "the exact deterministic evidence operation",
  "required_output": "computed or selected evidence with source IDs",
  "reason": "why primitives cannot express the operation"
}}

Accept context:
{{
  "action": "ACCEPT_CONTEXT",
  "reason": "why the retained evidence already satisfies the task"
}}

{parent.base.PRIMITIVE_DESCRIPTIONS}

Only call primitives listed in metadata_profile.available_primitives.

Use relational directly when one SQL query can perform exact filtering,
arithmetic, grouping, aggregation, sorting, comparison, or joins over the
normalized source. It queries only metadata_profile.sql.table and its listed
columns. Use code to query or join data stored inside attached files.

Use compose only when at least two primitive calls are needed. You—not a
compiler—must provide the complete executable program. Every step must call an
available primitive. There is no transform or generated-code step in compose.

Program input references are exactly:
- "source": the complete normalized source;
- "evidence": evidence retained by earlier router rounds;
- an earlier step ID.

Use singular "input" for one reference. A relational step may use plural
"inputs" only when joining two or more earlier step outputs; each reference is
then a SQL table named exactly after that step ID. Do not refer to a step before
defining it. Emit only the step outputs needed by the executor.

Use code only when the requested evidence operation needs parsing or an
algorithm that cannot be naturally expressed by primitive composition, such as
schema normalization, a sliding window, graph traversal, regex validation, or
processing an irregular raw file.

If the task asks for an exact computed result, retrieved operands alone are not
sufficient. Request or program the calculation before accepting. Do not use
synthesis merely to summarize prose or predict a label. For demonstration or
personalization tasks, retrieve representative or contrastive examples and let
the executor perform the final judgment.

The code compiler receives the complete source and accumulated evidence, but
sees only your code-synthesis specification rather than the original task.
Therefore make code evidence_goal and required_output complete and unambiguous.
Repeat every constraint needed for exact implementation, including units,
grouping keys, ordering, comparison direction, and boundary inclusivity.
Inspect execution feedback and retry only with a materially different program
or implementation level.
""".strip()


def _nonempty(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string.")
    return value.strip()


def _public_compose_program(program: Mapping[str, Any]) -> dict[str, Any]:
    """Convert the runtime's canonical inputs to the router-facing schema."""
    steps = []
    for canonical in program["steps"]:
        step = {
            "id": canonical["id"],
            "primitive": canonical["primitive"],
            "arguments": dict(canonical["arguments"]),
        }
        inputs = list(canonical["inputs"])
        if len(inputs) == 1:
            step["input"] = inputs[0]
        else:
            step["inputs"] = inputs
        steps.append(step)
    return {
        "name": program["name"],
        "description": program["description"],
        "steps": steps,
        "emit": list(program["emit"]),
    }


class AdaptiveContextRouter(previous.AdaptiveContextRouter):
    """Trainable policy that directly generates primitive compositions."""

    # Prompt variants can subclass this router without mutating the original
    # module-level prompt used by existing experiments.
    router_prompt = ROUTER_PROMPT

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.router_validation_events: list[dict[str, Any]] = []
        self._last_router_validation_event: dict[str, Any] = {}

    def reset_task_state(self) -> None:
        super().reset_task_state()
        self.router_validation_events = []
        self._last_router_validation_event = {}

    @staticmethod
    def _forced_first_action_mode() -> str:
        mode = os.getenv("TRAJECTORY_FORCE_FIRST_ACTION_MODE", "").strip().lower()
        aliases = {
            "": "",
            "none": "",
            "neutral": "",
            "primitive": "primitive",
            "call_primitive": "primitive",
            "compose": "compose",
            "code": "code",
        }
        if mode not in aliases:
            raise ValueError(
                "TRAJECTORY_FORCE_FIRST_ACTION_MODE must be neutral, "
                "primitive, compose, or code."
            )
        return aliases[mode]

    def _router_input(self, task: str, round_index: int) -> str:
        raw = super()._router_input(task, round_index)
        mode = self._forced_first_action_mode()
        if round_index != 0 or not mode:
            return raw
        value = json.loads(raw)
        value["controlled_action_intervention"] = {
            "scope": "first evidence-producing action only",
            "required_mode": mode,
            "instruction": (
                "For this controlled diagnostic trajectory, the first action "
                "must use the required mode. After that action, choose later "
                "actions normally from execution feedback."
            ),
        }
        return json.dumps(value, ensure_ascii=False, indent=2)

    def _call_json(
        self,
        model: Any,
        *,
        system_prompt: str,
        user_prompt: str,
        validator: Any,
        max_tokens: int,
    ) -> tuple[dict[str, Any], str]:
        """Validate, optionally repair, and retain an audit trail."""
        parser = previous.parent.base.previous._json_object
        candidate = model.complete(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.0,
            max_tokens=max_tokens,
        )
        raw_attempts: list[str] = []
        validation_errors: list[str] = []
        for attempt in range(self.max_repairs + 1):
            raw_attempts.append(candidate)
            try:
                action = validator(parser(candidate))
            except Exception as exc:
                validation_errors.append(str(exc))
                if attempt == self.max_repairs:
                    event = {
                        "success": False,
                        "repair_count": attempt,
                        "validation_errors": validation_errors,
                        "raw_attempts": raw_attempts,
                    }
                    self._last_router_validation_event = event
                    self.router_validation_events.append(event)
                    raise RuntimeError(
                        f"Could not obtain valid JSON: {exc}"
                    ) from exc
                candidate = model.complete(
                    system_prompt=system_prompt,
                    user_prompt=json.dumps(
                        {
                            "repair_instruction": (
                                "Correct the previous output while preserving "
                                "the original request. Return JSON only."
                            ),
                            "validation_error": str(exc),
                            "previous_output": candidate[:8000],
                            "original_request": user_prompt,
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    temperature=0.0,
                    max_tokens=max_tokens,
                )
                continue
            event = {
                "success": True,
                "repair_count": attempt,
                "validation_errors": validation_errors,
                "raw_attempts": raw_attempts,
            }
            self._last_router_validation_event = event
            self.router_validation_events.append(event)
            return action, candidate
        raise AssertionError("unreachable router validation state")

    def _enforce_first_action_mode(
        self, action: dict[str, Any]
    ) -> dict[str, Any]:
        mode = self._forced_first_action_mode()
        if not mode or self.trace:
            return action
        name = str(action.get("action", ""))
        level = str(action.get("level", ""))
        valid = (
            (mode == "primitive" and name == parent.base.ACTION_CALL_PRIMITIVE)
            or (
                mode in {"compose", "code"}
                and name == parent.base.ACTION_SYNTHESIZE
                and level == mode
            )
        )
        if not valid:
            expected = (
                "CALL_PRIMITIVE"
                if mode == "primitive"
                else f"SYNTHESIZE/{mode}"
            )
            raise ValueError(
                f"Controlled first-action mode requires {expected}."
            )
        return action

    def _validate_compose_for_source(self, value: Any) -> dict[str, Any]:
        # The shared validator normalizes every step to plural ``inputs``.
        # Convert a previously normalized one-input step back to the public
        # schema before revalidation at the execution boundary.
        candidate = value
        if isinstance(value, Mapping) and isinstance(value.get("steps"), list):
            candidate = dict(value)
            candidate["steps"] = []
            for raw_step in value["steps"]:
                step = (
                    dict(raw_step)
                    if isinstance(raw_step, Mapping)
                    else raw_step
                )
                if isinstance(step, dict):
                    inputs = step.get("inputs")
                    primitive = str(step.get("primitive", "")).strip().lower()
                    if (
                        "input" not in step
                        and isinstance(inputs, list)
                        and len(inputs) == 1
                        and primitive != parent.base.PRIMITIVE_RELATIONAL
                    ):
                        step["input"] = inputs[0]
                        step.pop("inputs", None)
                candidate["steps"].append(step)
        return super()._validate_compose_for_source(candidate)

    def _validate_router_action(self, value: Any) -> dict[str, Any]:
        if not isinstance(value, Mapping):
            raise ValueError("Router action must be an object.")
        action_name = str(value.get("action", "")).strip().upper()
        level = str(value.get("level", "")).strip().lower()
        if not (
            action_name == parent.base.ACTION_SYNTHESIZE
            and level == parent.SYNTHESIS_COMPOSE
        ):
            return self._enforce_first_action_mode(
                super()._validate_router_action(value)
            )

        evidence_goal = _nonempty(
            value.get("evidence_goal"), "evidence_goal"
        )
        reason = _nonempty(value.get("reason"), "reason")
        validated_program = self._validate_compose_for_source(
            value.get("program")
        )
        return self._enforce_first_action_mode({
            "action": parent.base.ACTION_SYNTHESIZE,
            "level": parent.SYNTHESIS_COMPOSE,
            "evidence_goal": evidence_goal,
            "program": _public_compose_program(validated_program),
            "reason": reason,
        })

    @staticmethod
    def _normalize_singular_relational_aliases(
        program: Mapping[str, Any],
    ) -> tuple[dict[str, Any], list[dict[str, str]]]:
        """Map intuitive singular-input table aliases to scoped records."""
        normalized = {
            **program,
            "steps": [dict(step) for step in program["steps"]],
        }
        changes: list[dict[str, str]] = []
        for step in normalized["steps"]:
            step["arguments"] = dict(step["arguments"])
            if (
                step["primitive"] != parent.base.PRIMITIVE_RELATIONAL
                or len(step["inputs"]) != 1
            ):
                continue
            input_name = step["inputs"][0]
            if input_name == "records":
                continue
            query = str(step["arguments"]["query"])
            pattern = re.compile(
                rf"\b(FROM|JOIN)(\s+)(?:[\"`\[])?"
                rf"{re.escape(input_name)}(?:[\"`\]])?\b",
                flags=re.IGNORECASE,
            )
            rewritten, count = pattern.subn(r"\1\2records", query)
            if count:
                step["arguments"]["query"] = rewritten
                changes.append({
                    "step_id": str(step["id"]),
                    "input_alias": input_name,
                    "canonical_table": "records",
                })
        return normalized, changes

    def _synthesize_compose(
        self,
        action: Mapping[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Validate/execute the router program without a compiler call."""
        self.synthesizer_requests += 1
        started = time.monotonic()
        program = dict(action["program"])
        try:
            # Validate again at the execution boundary so direct calls cannot
            # bypass the same contract enforced on model output.
            program = self._validate_compose_for_source(program)
            program, normalizations = (
                self._normalize_singular_relational_aliases(program)
            )
            emitted, intermediate = self._execute_synthesized_program(program)
            status = "SUCCESS" if emitted else "EMPTY"
            feedback = {
                "status": status,
                "tool": "router_composed_program",
                "tool_name": program["name"],
                "synthesis_level": parent.SYNTHESIS_COMPOSE,
                "content": emitted,
                "results": emitted,
                "record_count": len(emitted),
                "returned_count": len(emitted),
                "total_matches": len(emitted),
                "truncated": False,
                "source_record_ids": parent.base._source_ids(emitted),
                "fields_returned": sorted({
                    str(key)
                    for item in emitted
                    if isinstance(item, Mapping)
                    for key in item
                }),
                "diagnostics": {
                    "description": program["description"],
                    "program_author": "router",
                    "compiler_model_called": False,
                    "intermediate_steps": intermediate,
                    "program_normalizations": normalizations,
                },
                "error_msg": (
                    None if status == "SUCCESS"
                    else "Router composition emitted no evidence."
                ),
            }
        except BaseException as exc:
            feedback = {
                "status": "FAILURE",
                "tool": "router_composed_program",
                "tool_name": str(program.get("name", "composition_failed")),
                "synthesis_level": parent.SYNTHESIS_COMPOSE,
                "content": [],
                "results": [],
                "record_count": 0,
                "returned_count": 0,
                "total_matches": 0,
                "truncated": False,
                "source_record_ids": [],
                "fields_returned": [],
                "error_type": type(exc).__name__,
                "error_msg": str(exc)[:4000],
                "diagnostics": {
                    "stage": "router_program_execution",
                    "program_author": "router",
                    "compiler_model_called": False,
                },
            }
        feedback["elapsed_ms"] = round(
            (time.monotonic() - started) * 1000,
            3,
        )
        return program, feedback

    def _synthesize(
        self,
        task: str,
        action: Mapping[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        level = str(action["level"])
        self.synthesis_level_counts[level] += 1
        if level == parent.SYNTHESIS_COMPOSE:
            return self._synthesize_compose(action)
        # Code retains the original frozen raw-compiler implementation.
        return self._synthesize_code(task, action)

    def run(self, task: str) -> previous.parent.AgentOutput:
        """Run the original loop with this variant's router prompt/schema."""
        self.reset_task_state()

        for round_index in range(self.max_router_rounds):
            router_input = self._router_input(task, round_index)
            action, raw_action = self._call_json(
                self.router_llm,
                system_prompt=self.router_prompt,
                user_prompt=router_input,
                validator=self._validate_router_action,
                max_tokens=int(
                    os.getenv("TRAJECTORY_ROUTER_MAX_TOKENS", "1600")
                ),
            )
            trace_item: dict[str, Any] = {
                "round": round_index,
                "router_input": json.loads(router_input),
                "router_output": raw_action,
                "action": action,
                "program": {
                    "operations": [{
                        "op": action["action"].lower(),
                        **{
                            key: value
                            for key, value in action.items()
                            if key != "action"
                        },
                    }]
                },
                "results": [],
                "router_validation": dict(
                    self._last_router_validation_event
                ),
            }
            forced_mode = self._forced_first_action_mode()
            if round_index == 0 and forced_mode:
                trace_item["action_intervention"] = {
                    "forced_first_mode": forced_mode,
                }

            if action["action"] == parent.base.ACTION_ACCEPT:
                trace_item["accepted_evidence_count"] = len(self.evidence)
                self.trace.append(trace_item)
                return previous.parent.AgentOutput(
                    answer=self._answer(task),
                    working_memory=self._working_memory("router_accept"),
                    trace=self.trace,
                )

            synthesized_program = None
            if action["action"] == parent.base.ACTION_CALL_PRIMITIVE:
                feedback = self.tools.execute(
                    action["primitive"],
                    action["arguments"],
                )
                result_kind = "primitive"
                origin = action["primitive"]
            else:
                synthesized_program, feedback = self._synthesize(task, action)
                trace_item["synthesized_program"] = synthesized_program
                result_kind = "synthesize"
                origin = str(
                    (synthesized_program or {}).get(
                        "name", "synthesized_program"
                    )
                )

            added = 0
            if feedback["status"] == "SUCCESS":
                added = self._retain(
                    feedback.get("content", []),
                    origin=origin,
                )
            feedback["new_evidence_count"] = added
            temporary = parent.base.previous.fixed.base.TemporaryResult(
                id=parent.base.previous.fixed.base.new_id("result"),
                kind=result_kind,
                content=feedback,
            )
            trace_item["results"].append(dataclasses.asdict(temporary))
            self.feedback_history.append({
                "round": round_index,
                "action": action,
                "result": self._feedback_summary(feedback),
            })
            self.trace.append(trace_item)

        self.trace.append({
            "round": self.max_router_rounds,
            "action": {
                "action": parent.base.ACTION_ACCEPT,
                "reason": "router round budget exhausted",
            },
            "program": {
                "operations": [{
                    "op": parent.base.ACTION_ACCEPT.lower(),
                    "reason": "router round budget exhausted",
                }]
            },
            "results": [],
            "accepted_evidence_count": len(self.evidence),
            "automatic_budget_termination": True,
        })
        return previous.parent.AgentOutput(
            answer=self._answer(task),
            working_memory=self._working_memory("max_router_rounds"),
            trace=self.trace,
        )


compact_trace = previous.compact_trace
AgentOutput = previous.AgentOutput
ContextRecord = previous.ContextRecord
Retriever = previous.Retriever
OpenAICompatibleChatModel = previous.OpenAICompatibleChatModel
OpenAICompatibleEmbeddingModel = previous.OpenAICompatibleEmbeddingModel
