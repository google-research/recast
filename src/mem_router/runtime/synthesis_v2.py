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

"""One-shot synthesis with a stricter router/compiler responsibility boundary.

This ablation preserves ``mem_router.runtime.synthesis`` unchanged.
The router sees the task and decides the evidence operation. The compiler sees
only that router-produced specification and translates it once:

* compose emits a declarative program containing primitive calls only;
* code emits unrestricted Python when a genuinely new operation is required.

The compiler never performs an inspection round and never sees the original
user task.
"""

from __future__ import annotations

import dataclasses
import json
import os
import time
from collections.abc import Mapping
from typing import Any

import mem_router.runtime.synthesis as parent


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

Request one-shot compilation:
{{
  "action": "SYNTHESIZE",
  "level": "compose|code",
  "evidence_goal": "the exact deterministic evidence operation",
  "required_output": "computed or selected evidence with source IDs",
  "reason": "why a single primitive is insufficient"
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
columns; it does not open or query a database, spreadsheet, or other raw file
merely because that file is represented by a source record. Use code to query
or join data stored inside attached files.

Use compose only when two or more primitive calls must be connected. Compose
contains primitive calls only; it does not write code or infer a missing
operation. State the full operation in evidence_goal.

Use code when the requested operation requires parsing or an algorithm that
cannot be naturally expressed by one relational query or primitive
composition, such as schema normalization, a sliding window, graph traversal,
regex validation, or processing an irregular raw file.

If the task asks for an exact computed result, retrieved operands alone are
not sufficient. Request the calculation before accepting. Conversely, do not
request synthesis merely to summarize retrieved prose or predict a label. For
demonstration or personalization tasks, retrieve representative or
contrastive examples and let the executor perform the final judgment.

The compiler receives the complete source and accumulated evidence, but sees
only your synthesis specification rather than the original task. Therefore
make evidence_goal and required_output complete and unambiguous. Repeat every
constraint needed for exact implementation, including units, grouping keys,
ordering, comparison direction, and boundary inclusivity or exclusivity.
Inspect execution feedback and retry only with a materially different
operation or implementation level.
""".strip()


COMPOSE_COMPILER_PROMPT = f"""
Mechanically translate the supplied router specification into a short
declarative program. Do not answer a task, infer a missing operation, or write
Python.

Return JSON only:
{{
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
}}

{parent.base.PRIMITIVE_DESCRIPTIONS}

Every step must use one of the available primitives. There is no transform or
generated-code step in compose.

Input references are exactly:
- "source": the complete normalized source;
- "evidence": evidence retained by earlier router rounds;
- an earlier step ID.

Use the singular "input" for one reference. A relational step may use plural
"inputs" only when joining two or more earlier step outputs; each reference
then becomes a SQL table named exactly after that step ID. Never use names such
as "accumulated_evidence" or refer to a step before defining it.

For a relational step over source, evidence, or one earlier step, query the
normalized ``records`` table using only SQL columns in metadata_profile.sql.
The selected input restricts which source record IDs are visible. SQL may
perform arithmetic, aggregation, grouping, comparison, and self-joins, so do
not add a transform for those operations.

Use the shortest program that faithfully implements the router specification
and emit only evidence needed by the executor.
""".strip()


CODE_COMPILER_PROMPT = f"""
Mechanically implement the supplied router specification as one temporary
Python evidence program. You do not receive the original user task. Do not add
new reasoning goals or produce a natural-language answer.

Return JSON only:
{{
  "name": "short_program_name",
  "description": "evidence produced",
  "code": "complete Python statements that assign the final value to result"
}}

The code is unrestricted:
- Any valid Python statements and installed packages are allowed.
- You may define functions, parsers, algorithms, or data structures.
- You may call any available primitive through tools.
- Raw record contents can be opened through metadata.runtime_path.

Runtime variables:
- task: a JSON serialization of the router's synthesis specification, not the
  original user task.
- source_records: every source record. Each has top-level record_id, text, and
  metadata. For file-backed records, text is empty at execution time; open
  metadata.runtime_path for complete contents. For inline records, when text
  is a JSON object, its parsed fields are nested under content.
- accumulated_evidence: retained evidence wrappers. Each wrapper has origin,
  content, and source_record_ids. The retrieved source row is nested under the
  wrapper's content key.
- profile: the deterministic metadata profile.
- tools.call(name, **arguments), tools.relational(...), tools.lexical(...),
  and tools.semantic(...).

The installed-library description is in metadata_profile.code_runtime.
Imports are not restricted, but a package must actually be installed in that
runtime. Prefer its listed libraries or the Python standard library.

Use exact paths shown in metadata_profile and bounded_source_samples. Never
move a nested field to the top level by assumption: for example, a profile
field named content.label is read from row["content"]["label"], while the same
retrieved row is read from evidence_item["content"]["content"]["label"].
Raw CSV, TSV, and text records remain plain strings: do not call json.loads on
them. Open metadata.runtime_path with csv, pandas, or an appropriate parser
based on metadata.suffix. Only use json.loads when the content is valid JSON.
metadata.absolute_path identifies the host source but is not readable inside
the isolated container. To locate a named file, match metadata.relative_path,
then open that same record's metadata.runtime_path. Never attempt to open
metadata.absolute_path.
Implement every stated constraint literally, including units, grouping keys,
sort direction, and strict versus inclusive comparisons. Do not silently
weaken or reinterpret the router specification.

Bounded evidence and samples can be truncated. Process complete source_records
or runtime_path files whenever completeness matters.

The request can include previous_code_attempts selected by the router after a
failed execution. Each contains the exact earlier program and its runtime
feedback. Repair the smallest relevant defect while preserving any correct
parsing, computation, and full-source scope. In particular, a provenance-only
failure should be repaired by copying source_records[i]["record_id"] into the
result, not by replacing complete-source processing with a bounded evidence
preview.

Assign compact evidence to result. If required_output specifies field names,
labels, ordering, or an artifact schema, preserve them literally in the
evidence. Every output must include non-empty source_record_ids copied from the
records actually used; a separate variable named source_record_ids is not
enough. Do not hard-code an expected answer or invent provenance.

{parent.base.PRIMITIVE_DESCRIPTIONS}
""".strip()


def validate_compose_program(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        raw_steps = value.get("steps")
        if isinstance(raw_steps, list):
            non_primitive = [
                str(step.get("id", "unknown"))
                for step in raw_steps
                if (
                    isinstance(step, Mapping)
                    and str(step.get("primitive", "")).strip().lower()
                    not in parent.base.PRIMITIVES
                )
            ]
            if non_primitive:
                raise ValueError(
                    "Compose supports primitive calls only; use code "
                    "synthesis for new transformations. Invalid steps: "
                    f"{non_primitive}"
                )
    program = parent.base.validate_synthesized_program(value)
    return program


class AdaptiveContextRouter(parent.AdaptiveContextRouter):
    """Router-trained policy plus a strictly one-shot mechanical compiler."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        available = {
            parent.base.PRIMITIVE_RELATIONAL,
            parent.base.PRIMITIVE_LEXICAL,
        }
        if self.retriever.embedding_model is not None:
            available.add(parent.base.PRIMITIVE_SEMANTIC)
        self.available_primitives = available
        self.profile["available_primitives"] = sorted(available)
        self.profile["code_runtime"] = os.environ.get(
            "SYNTHESIS_RUNTIME_DESCRIPTION",
            "Python 3.11 standard library only",
        )
        self.tools.profile = dict(self.profile)

    def _recent_synthesis_attempts(
        self,
        *,
        level: str,
        limit: int = 2,
    ) -> list[dict[str, Any]]:
        attempts = []
        for item in reversed(self.trace):
            action = item.get("action")
            if not (
                isinstance(action, Mapping)
                and action.get("action") == parent.base.ACTION_SYNTHESIZE
                and action.get("level") == level
            ):
                continue
            results = item.get("results", [])
            feedback = (
                results[0].get("content", {})
                if results and isinstance(results[0], Mapping)
                else {}
            )
            attempts.append({
                "router_specification": action,
                "program": item.get("synthesized_program"),
                "status": (
                    feedback.get("status")
                    if isinstance(feedback, Mapping)
                    else None
                ),
                "error_msg": (
                    feedback.get("error_msg")
                    if isinstance(feedback, Mapping)
                    else None
                ),
            })
            if len(attempts) >= limit:
                break
        return list(reversed(attempts))

    def _validate_router_action(self, value: Any) -> dict[str, Any]:
        candidate = value
        if (
            isinstance(value, Mapping)
            and str(value.get("action", "")).strip().upper()
            == parent.base.ACTION_SYNTHESIZE
            and not str(value.get("input_scope", "")).strip()
        ):
            # Scope is not a learned decision in this variant: both complete
            # source records and retained evidence are always available to the
            # one-shot compiler. Normalize the legacy field instead of asking
            # a small router to repeat redundant boilerplate.
            candidate = dict(value)
            candidate["input_scope"] = (
                "complete source records and accumulated evidence as needed"
            )
        action = parent.validate_router_action(candidate)
        if (
            action["action"] == parent.base.ACTION_CALL_PRIMITIVE
            and action["primitive"] not in self.available_primitives
        ):
            raise ValueError(
                f"Primitive {action['primitive']} is unavailable. Available "
                f"primitives: {sorted(self.available_primitives)}"
            )
        return action

    def _validate_compose_for_source(self, value: Any) -> dict[str, Any]:
        program = validate_compose_program(value)
        unavailable = sorted({
            step["primitive"]
            for step in program["steps"]
            if step["primitive"] not in self.available_primitives
        })
        if unavailable:
            raise ValueError(
                f"Compose used unavailable primitives: {unavailable}"
            )
        return program

    def _synthesize_compose(
        self,
        action: Mapping[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        self.synthesizer_requests += 1
        calls_before = getattr(self.synthesizer_llm, "calls", None)
        started = time.monotonic()
        try:
            program, raw = self._call_json(
                self.synthesizer_llm,
                system_prompt=COMPOSE_COMPILER_PROMPT,
                user_prompt=json.dumps(
                    {
                        "router_specification": action,
                        "metadata_profile": self.profile,
                        "bounded_source_samples": self._synthesis_samples(),
                        "accumulated_evidence": self._bounded_evidence(),
                        "recent_execution_feedback": self.feedback_history[-2:],
                        "previous_compose_attempts": (
                            self._recent_synthesis_attempts(
                                level=parent.SYNTHESIS_COMPOSE,
                            )
                        ),
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                validator=self._validate_compose_for_source,
                max_tokens=2200,
            )
            emitted, intermediate = self._execute_synthesized_program(program)
            status = "SUCCESS" if emitted else "EMPTY"
            feedback = {
                "status": status,
                "tool": "synthesized_program",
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
                    "intermediate_steps": intermediate,
                },
                "error_msg": (
                    None
                    if status == "SUCCESS"
                    else "Composition emitted no evidence."
                ),
                "raw_synthesizer_output": raw,
            }
        except BaseException as exc:
            program = {
                "name": "composition_failed",
                "description": str(action.get("required_output", "")),
                "steps": [],
                "emit": [],
            }
            feedback = {
                "status": "FAILURE",
                "tool": "synthesized_program",
                "tool_name": program["name"],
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
                "diagnostics": {"stage": "generation_or_execution"},
            }
        calls_after = getattr(self.synthesizer_llm, "calls", None)
        if isinstance(calls_before, int) and isinstance(calls_after, int):
            self.synthesizer_model_calls += calls_after - calls_before
        else:
            self.synthesizer_model_calls += 1
        feedback["elapsed_ms"] = round(
            (time.monotonic() - started) * 1000,
            3,
        )
        return program, feedback

    def _synthesize_code(
        self,
        task: str,
        action: Mapping[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        del task
        self.synthesizer_requests += 1
        calls_before = getattr(self.synthesizer_llm, "calls", None)
        started = time.monotonic()
        try:
            program, raw = self._call_json(
                self.synthesizer_llm,
                system_prompt=CODE_COMPILER_PROMPT,
                user_prompt=json.dumps(
                    {
                        "router_specification": action,
                        "metadata_profile": self.profile,
                        "bounded_source_samples": (
                            self._code_synthesis_samples()
                        ),
                        "accumulated_evidence": self._bounded_evidence(),
                        "recent_execution_feedback": self.feedback_history[-2:],
                        "previous_code_attempts": (
                            self._recent_synthesis_attempts(
                                level=parent.SYNTHESIS_CODE,
                            )
                        ),
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                validator=parent.validate_code_program,
                max_tokens=int(
                    os.getenv("TRAJECTORY_COMPILER_MAX_TOKENS", "5000")
                ),
            )
            emitted = parent.execute_unrestricted_program(
                code=program["code"],
                task=json.dumps(action, ensure_ascii=False),
                source_records=self.tools.rows,
                accumulated_evidence=self._bounded_evidence(),
                profile=self.profile,
                tools=parent.PrimitiveToolbox(self.tools),
            )
            source_ids = parent.base._source_ids(emitted)
            known_ids = {
                str(row.get("record_id"))
                for row in self.tools.rows
            }
            unknown_ids = sorted(set(source_ids) - known_ids)
            substantive = parent._has_substantive_evidence(emitted)
            if not substantive:
                status = "EMPTY"
                error_msg = "Generated code emitted no substantive evidence."
            elif not source_ids:
                status = "FAILURE"
                error_msg = (
                    "Generated code emitted evidence without source_record_ids."
                )
            elif unknown_ids:
                status = "FAILURE"
                error_msg = (
                    "Generated code cited unknown source IDs: "
                    f"{unknown_ids}"
                )
            else:
                status = "SUCCESS"
                error_msg = None
            feedback = {
                "status": status,
                "tool": "synthesized_code",
                "tool_name": program["name"],
                "synthesis_level": parent.SYNTHESIS_CODE,
                "content": emitted if status == "SUCCESS" else [],
                "results": emitted if status == "SUCCESS" else [],
                "record_count": len(emitted) if status == "SUCCESS" else 0,
                "returned_count": len(emitted) if status == "SUCCESS" else 0,
                "total_matches": len(emitted) if status == "SUCCESS" else 0,
                "truncated": False,
                "source_record_ids": source_ids,
                "fields_returned": sorted({
                    str(key)
                    for item in emitted
                    for key in item
                }),
                "diagnostics": {"description": program["description"]},
                "error_msg": error_msg,
                "raw_synthesizer_output": raw,
            }
        except BaseException as exc:
            program = {
                "name": "code_synthesis_failed",
                "description": str(action.get("required_output", "")),
                "code": "",
            }
            feedback = {
                "status": "FAILURE",
                "tool": "synthesized_code",
                "tool_name": program["name"],
                "synthesis_level": parent.SYNTHESIS_CODE,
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
                "diagnostics": {"stage": "generation_or_execution"},
            }
        calls_after = getattr(self.synthesizer_llm, "calls", None)
        if isinstance(calls_before, int) and isinstance(calls_after, int):
            self.synthesizer_model_calls += calls_after - calls_before
        else:
            self.synthesizer_model_calls += 1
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
        return self._synthesize_code(task, action)

    def run(self, task: str) -> parent.AgentOutput:
        self.reset_task_state()

        for round_index in range(self.max_router_rounds):
            router_input = self._router_input(task, round_index)
            action, raw_action = self._call_json(
                self.router_llm,
                system_prompt=ROUTER_PROMPT,
                user_prompt=router_input,
                validator=self._validate_router_action,
                max_tokens=int(
                    os.getenv("TRAJECTORY_ROUTER_MAX_TOKENS", "1400")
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
            }

            if action["action"] == parent.base.ACTION_ACCEPT:
                trace_item["accepted_evidence_count"] = len(self.evidence)
                self.trace.append(trace_item)
                return parent.AgentOutput(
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
        return parent.AgentOutput(
            answer=self._answer(task),
            working_memory=self._working_memory("max_router_rounds"),
            trace=self.trace,
        )


compact_trace = parent.compact_trace
AgentOutput = parent.AgentOutput
ContextRecord = parent.ContextRecord
Retriever = parent.Retriever
OpenAICompatibleChatModel = parent.OpenAICompatibleChatModel
OpenAICompatibleEmbeddingModel = parent.OpenAICompatibleEmbeddingModel
