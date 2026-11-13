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

"""Minimal evidence-specification router with retrieval-function synthesis.

The learned router writes a small evidence specification and chooses one
action.  Synthesis delegates program generation to a separate compiler LLM.
Programs are validated and executed by a deterministic, read-only runtime.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping, Sequence
from typing import Any, Optional

import mem_router.runtime.foundation as base


ROUTER_PROMPT = """
You prepare evidence for another model. Do not answer the task.

Return JSON with:
{
  "evidence_specification": {
    "needed_evidence": ["short natural-language requirement"],
    "operations": ["short natural-language processing step"],
    "completion_condition": "when the evidence is sufficient"
  },
  "action": {
    "mode": "inspect|access|synthesis|abstract|stop",
    "instruction": "short instruction",
    "top_k": 4
  }
}

Actions:
- inspect: sample an unfamiliar source.
- access: run one ordinary retrieval query. Its instruction is the literal
  search query: include only the sought content, without retrieval commands or
  rationale.
- synthesis: ask a compiler to create several coordinated retrieval steps.
- abstract: compress evidence that is already sufficient but too long.
- stop: finish when enough source evidence has been prepared for the execution
  model to perform the task.

Keep the specification concise. On later rounds, update it only when needed.
Compare accumulated evidence with every needed item before stopping.
Needed evidence must describe useful information from the source, not merely
repeat the task's requested answer. Synthesis coordinates multiple searches;
it does not analyze the task or produce the answer.
Evidence need not be exhaustive. Once a compact set supports the execution
model's inference, stop rather than continuing to solve the task yourself.
For access, choose a reasonable top_k so that enough useful information is
retrieved without including too much irrelevant information. Omit top_k for
other actions.
Do not repeat an unchanged access when the latest feedback says it added no
new evidence.
""".strip()


COMPILER_PROMPT = """
Compile an evidence specification into a read-only retrieval program.
The source contains independent text records and supports search.

Return JSON only:
{
  "steps": [
    {
      "id": "short_unique_id",
      "op": "search",
      "query": "focused retrieval query",
      "method": "exact|semantic|hybrid",
      "top_k": 4
    }
  ]
}

Use 1-4 focused searches. Choose a reasonable top_k for each search so that
enough useful information is retrieved without including too much irrelevant
information. Generate retrieval logic, not an answer.
""".strip()


ABSTRACT_PROMPT = """
Compress the supplied evidence for the stated evidence specification.
Preserve supported facts, uncertainty, and source record IDs.
Return JSON only:
{"summary":"concise evidence summary","source_record_ids":["..."]}
""".strip()


EXECUTION_PROMPT = """
Answer the task using only the supplied evidence. Return only the concise final
answer span, without explanation or related facts. If the evidence is
insufficient, return exactly: I don't know
""".strip()


REPAIR_PROMPT = """
Your JSON was invalid.
Error: {error}
Return corrected JSON only.
Previous output:
{output}
""".strip()


ALLOWED_ACTIONS = {"inspect", "access", "synthesis", "abstract", "stop"}
ALLOWED_SEARCH_METHODS = {"exact", "semantic", "hybrid"}


def _json_object(text: str) -> dict[str, Any]:
    value = base.extract_json(text)
    if not isinstance(value, Mapping):
        raise ValueError("Expected one JSON object.")
    return dict(value)


def validate_evidence_specification(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("evidence_specification must be an object.")
    needed = value.get("needed_evidence")
    operations = value.get("operations")
    completion = value.get("completion_condition")
    if not isinstance(needed, list) or not 1 <= len(needed) <= 6:
        raise ValueError("needed_evidence must contain 1-6 items.")
    if not all(isinstance(item, str) and item.strip() for item in needed):
        raise ValueError("needed_evidence items must be non-empty strings.")
    if not isinstance(operations, list) or len(operations) > 6:
        raise ValueError("operations must be a list of at most 6 items.")
    if not all(
        isinstance(item, str) and item.strip() for item in operations
    ):
        raise ValueError("operations items must be non-empty strings.")
    if not isinstance(completion, str) or not completion.strip():
        raise ValueError("completion_condition must be a non-empty string.")
    return {
        "needed_evidence": [item.strip() for item in needed],
        "operations": [item.strip() for item in operations],
        "completion_condition": completion.strip(),
    }


def validate_router_output(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("Router output must be an object.")
    specification = validate_evidence_specification(
        value.get("evidence_specification")
    )
    action = value.get("action")
    if not isinstance(action, Mapping):
        raise ValueError("action must be an object.")
    mode = str(action.get("mode", "")).strip().lower()
    instruction = str(action.get("instruction", "")).strip()
    if mode not in ALLOWED_ACTIONS:
        raise ValueError(
            "action.mode must be inspect, access, synthesis, abstract, or stop."
        )
    if not instruction:
        raise ValueError("action.instruction must be non-empty.")
    normalized_action: dict[str, Any] = {
        "mode": mode,
        "instruction": instruction,
    }
    if mode == "access":
        top_k = action.get("top_k")
        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k < 1
        ):
            raise ValueError("access top_k must be a positive integer.")
        normalized_action["top_k"] = top_k
    return {
        "evidence_specification": specification,
        "action": normalized_action,
    }


def validate_retrieval_program(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("Retrieval program must be an object.")
    steps = value.get("steps")
    if not isinstance(steps, list) or not 1 <= len(steps) <= 4:
        raise ValueError("Retrieval program must contain 1-4 steps.")
    normalized: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for raw_step in steps:
        if not isinstance(raw_step, Mapping):
            raise ValueError("Each retrieval step must be an object.")
        step_id = str(raw_step.get("id", "")).strip()
        operation = str(raw_step.get("op", "")).strip().lower()
        query = str(raw_step.get("query", "")).strip()
        method = str(raw_step.get("method", "")).strip().lower()
        top_k = raw_step.get("top_k")
        if not step_id or step_id in seen_ids:
            raise ValueError("Retrieval step IDs must be unique and non-empty.")
        if operation != "search":
            raise ValueError("This source supports only read-only search.")
        if not query:
            raise ValueError("Each search step requires a query.")
        if method not in ALLOWED_SEARCH_METHODS:
            raise ValueError("Search method must be exact, semantic, or hybrid.")
        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k < 1
        ):
            raise ValueError("Search top_k must be a positive integer.")
        seen_ids.add(step_id)
        normalized.append({
            "id": step_id,
            "op": "search",
            "query": query,
            "method": method,
            "top_k": top_k,
        })
    return {"steps": normalized}


class Retriever(base.Retriever):
    """The first backend: independent text records with ordinary search."""

    def __init__(
        self,
        records: Sequence[base.ContextRecord],
        *,
        source_description: Optional[str] = None,
        embedding_model: Optional[base.EmbeddingModel] = None,
    ) -> None:
        super().__init__(records, embedding_model=embedding_model)
        self.source_description = source_description

    def search(
        self,
        *,
        query: str,
        mode: str,
        top_k: int = 5,
        required_cues: Optional[Sequence[str]] = None,
        keywords: Optional[Sequence[str]] = None,
    ) -> list[dict[str, Any]]:
        if self.embedding_model is None or mode == "exact":
            return super().search(
                query=query,
                mode=mode,
                top_k=top_k,
                required_cues=required_cues,
                keywords=keywords,
            )
        if mode not in {"semantic", "hybrid"}:
            raise ValueError(f"Unsupported access mode: {mode}")

        record_embeddings = self._ensure_record_embeddings()
        query_embedding = self.embedding_model.embed([query])[0]
        semantic_scores = [
            max(
                0.0,
                base.cosine_similarity(query_embedding, embedding),
            )
            for embedding in record_embeddings
        ]
        lexical_scores = [
            base.exact_score(query, record)
            for record in self.records
        ]
        cues = [
            str(cue).strip()
            for cue in (required_cues or [])
            if str(cue).strip()
        ]
        cue_scores = [
            base.content_cue_score(cues, record.text)
            for record in self.records
        ]
        max_semantic = max(semantic_scores, default=0.0)
        max_lexical = max(lexical_scores, default=0.0)

        scored: list[
            tuple[int, base.ContextRecord, float, float, float]
        ] = []
        for index, record in enumerate(self.records):
            semantic = semantic_scores[index]
            lexical = lexical_scores[index]
            cue_score = cue_scores[index]
            semantic_norm = (
                semantic / max_semantic if max_semantic > 0 else 0.0
            )
            lexical_norm = (
                lexical / max_lexical if max_lexical > 0 else 0.0
            )
            if mode == "semantic":
                score = 0.85 * semantic_norm + 0.15 * cue_score
            else:
                score = (
                    0.40 * lexical_norm
                    + 0.45 * semantic_norm
                    + 0.15 * cue_score
                )
            scored.append(
                (index, record, score, lexical, semantic)
            )

        scored.sort(key=lambda item: (-item[2], item[0]))
        return [
            {
                "record_id": record.id,
                "text": record.text,
                "score": round(float(score), 6),
                "exact_match_count": round(float(lexical), 6),
                "semantic_score": round(float(semantic), 6),
            }
            for _, record, score, lexical, semantic
            in scored[:top_k]
        ]


class AdaptiveContextRouter:
    def __init__(
        self,
        *,
        router_llm: base.ChatModel,
        abstraction_llm: base.ChatModel,
        execution_llm: base.ChatModel,
        retriever: Retriever,
        operator_llm: Optional[base.ChatModel] = None,
        max_router_rounds: int = 6,
        max_repairs: int = 1,
    ) -> None:
        self.router_llm = router_llm
        self.compiler_llm = operator_llm or abstraction_llm
        self.abstraction_llm = abstraction_llm
        self.execution_llm = execution_llm
        self.retriever = retriever
        self.max_router_rounds = max_router_rounds
        self.max_repairs = max_repairs
        self.trace: list[dict[str, Any]] = []
        self.evidence_specification: Optional[dict[str, Any]] = None
        self.evidence: list[dict[str, Any]] = []
        self._evidence_ids: set[str] = set()
        self.latest_feedback: dict[str, Any] = {}
        self.synthesis_calls = 0

    def reset_task_state(self) -> None:
        self.trace = []
        self.evidence_specification = None
        self.evidence = []
        self._evidence_ids = set()
        self.latest_feedback = {}
        self.synthesis_calls = 0

    def _source_description(self) -> dict[str, Any]:
        metadata_keys = sorted({
            str(key)
            for record in self.retriever.records[:100]
            for key in record.metadata
        })
        return {
            "representation": "independent text records",
            "description": self.retriever.source_description,
            "record_count": len(self.retriever.records),
            "metadata_keys": metadata_keys,
            "capabilities": ["search"],
        }

    def _router_input(self, task: str, round_index: int) -> str:
        payload = {
            "task": task,
            "round": round_index,
            "source": self._source_description(),
            "current_evidence_specification": self.evidence_specification,
            "accumulated_evidence": self.evidence,
            "latest_feedback": self.latest_feedback,
        }
        return json.dumps(payload, ensure_ascii=False, indent=2)

    def _call_json(
        self,
        model: base.ChatModel,
        *,
        system_prompt: str,
        user_prompt: str,
        validator: Any,
        max_tokens: int,
    ) -> tuple[dict[str, Any], str]:
        candidate = model.complete(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.0,
            max_tokens=max_tokens,
        )
        last_error: Optional[Exception] = None
        for attempt in range(self.max_repairs + 1):
            try:
                return validator(_json_object(candidate)), candidate
            except Exception as exc:
                last_error = exc
                if attempt == self.max_repairs:
                    break
                candidate = model.complete(
                    system_prompt=system_prompt,
                    user_prompt=REPAIR_PROMPT.format(
                        error=str(exc),
                        output=candidate[:5000],
                    ),
                    temperature=0.0,
                    max_tokens=max_tokens,
                )
        raise RuntimeError(f"Could not obtain valid JSON: {last_error}")

    def _add_evidence(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        origin: str,
    ) -> int:
        added = 0
        for row in rows:
            record_id = str(row.get("record_id", "")).strip()
            text = str(row.get("text", "")).strip()
            if not record_id or not text or record_id in self._evidence_ids:
                continue
            self._evidence_ids.add(record_id)
            self.evidence.append({
                "record_id": record_id,
                "text": text,
                "origin": origin,
            })
            added += 1
        return added

    def _run_inspect(self, instruction: str) -> base.TemporaryResult:
        samples = self.retriever.inspect(strategy="head_tail", k=3)
        return base.TemporaryResult(
            id=base.new_id("result"),
            kind="inspect",
            content={
                "purpose": instruction,
                "source": self._source_description(),
                "sampled_records": samples,
            },
        )

    def _run_access(
        self,
        instruction: str,
        top_k: int,
    ) -> base.TemporaryResult:
        rows = self.retriever.search(
            query=instruction,
            mode="hybrid",
            top_k=top_k,
        )
        added = self._add_evidence(rows, origin="access")
        return base.TemporaryResult(
            id=base.new_id("result"),
            kind="access",
            content={
                "mode": "hybrid",
                "query": instruction,
                "top_k": top_k,
                "results": rows,
                "new_evidence_count": added,
            },
        )

    def _compile_program(
        self,
        instruction: str,
    ) -> tuple[dict[str, Any], str]:
        compiler_input = {
            "evidence_specification": self.evidence_specification,
            "instruction": instruction,
            "source": self._source_description(),
        }
        return self._call_json(
            self.compiler_llm,
            system_prompt=COMPILER_PROMPT,
            user_prompt=json.dumps(
                compiler_input,
                ensure_ascii=False,
                indent=2,
            ),
            validator=validate_retrieval_program,
            max_tokens=900,
        )

    def _run_synthesis(self, instruction: str) -> base.TemporaryResult:
        self.synthesis_calls += 1
        program, raw_program = self._compile_program(instruction)
        rows: list[dict[str, Any]] = []
        for step in program["steps"]:
            found = self.retriever.search(
                query=step["query"],
                mode=step["method"],
                top_k=step["top_k"],
            )
            for row in found:
                enriched = dict(row)
                enriched["program_step"] = step["id"]
                enriched["query"] = step["query"]
                rows.append(enriched)
        added = self._add_evidence(rows, origin="synthesis")
        return base.TemporaryResult(
            id=base.new_id("result"),
            kind="synthesize",
            content={
                "status": "ok" if rows else "no_results",
                "program": program,
                "raw_compiler_output": raw_program,
                "results": rows,
                "new_evidence_count": added,
            },
        )

    def _run_abstract(self, instruction: str) -> base.TemporaryResult:
        raw = self.abstraction_llm.complete(
            system_prompt=ABSTRACT_PROMPT,
            user_prompt=json.dumps(
                {
                    "evidence_specification": self.evidence_specification,
                    "instruction": instruction,
                    "evidence": self.evidence,
                },
                ensure_ascii=False,
                indent=2,
            ),
            temperature=0.0,
            max_tokens=900,
        )
        content = _json_object(raw)
        summary = str(content.get("summary", "")).strip()
        if not summary:
            raise ValueError("Abstract must return a non-empty summary.")
        abstract_id = base.new_id("abstract")
        self._add_evidence(
            [{"record_id": abstract_id, "text": summary}],
            origin="abstract",
        )
        return base.TemporaryResult(
            id=base.new_id("result"),
            kind="abstract",
            content={
                "summary": summary,
                "source_record_ids": content.get("source_record_ids", []),
            },
        )

    @staticmethod
    def _feedback(result: base.TemporaryResult) -> dict[str, Any]:
        content = result.content if isinstance(result.content, Mapping) else {}
        return {
            "action": result.kind,
            "status": content.get("status", "ok"),
            "new_evidence_count": content.get("new_evidence_count"),
            "query": content.get("query"),
            "top_k": content.get("top_k"),
            "program": content.get("program"),
            "sampled_records": content.get("sampled_records"),
        }

    def _answer(self, task: str) -> str:
        return self.execution_llm.complete(
            system_prompt=EXECUTION_PROMPT,
            user_prompt=json.dumps(
                {
                    "task": task,
                    "evidence_specification": self.evidence_specification,
                    "evidence": self.evidence,
                },
                ensure_ascii=False,
                indent=2,
            ),
            temperature=0.0,
            max_tokens=800,
        ).strip()

    def run(self, task: str) -> base.AgentOutput:
        self.reset_task_state()
        for round_index in range(self.max_router_rounds):
            router_input = self._router_input(task, round_index)
            router_output, raw_router_output = self._call_json(
                self.router_llm,
                system_prompt=ROUTER_PROMPT,
                user_prompt=router_input,
                validator=validate_router_output,
                max_tokens=1000,
            )
            self.evidence_specification = router_output[
                "evidence_specification"
            ]
            action = router_output["action"]
            mode = action["mode"]
            instruction = action["instruction"]
            top_k = action.get("top_k")
            round_trace: dict[str, Any] = {
                "round": round_index,
                "router_input": json.loads(router_input),
                "router_output": raw_router_output,
                "evidence_specification": self.evidence_specification,
                "program": {
                    "operations": [
                        {
                            "op": mode,
                            "instruction": instruction,
                            **(
                                {
                                    "mode": "hybrid",
                                    "top_k": top_k,
                                }
                                if mode == "access"
                                else {}
                            ),
                        }
                    ]
                },
                "results": [],
            }

            if mode == "stop":
                round_trace["stop_reason"] = instruction
                self.trace.append(round_trace)
                return base.AgentOutput(
                    answer=self._answer(task),
                    working_memory={
                        "evidence_specification": (
                            self.evidence_specification
                        )
                    },
                    trace=self.trace,
                )
            if mode == "inspect":
                result = self._run_inspect(instruction)
            elif mode == "access":
                result = self._run_access(instruction, top_k)
            elif mode == "synthesis":
                result = self._run_synthesis(instruction)
            elif mode == "abstract":
                result = self._run_abstract(instruction)
            else:  # validated above
                raise RuntimeError(f"Unsupported action: {mode}")

            round_trace["results"].append(dataclasses.asdict(result))
            self.latest_feedback = self._feedback(result)
            self.trace.append(round_trace)

        raise RuntimeError(
            f"Router did not stop within {self.max_router_rounds} rounds."
        )


AgentOutput = base.AgentOutput
ChatModel = base.ChatModel
ContextRecord = base.ContextRecord
OpenAICompatibleChatModel = base.OpenAICompatibleChatModel
OpenAICompatibleEmbeddingModel = base.OpenAICompatibleEmbeddingModel
TemporaryResult = base.TemporaryResult
