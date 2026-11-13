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

"""Adaptive routing over three primitive engines plus program synthesis.

The router chooses one action per round:

* CALL_PRIMITIVE: relational, lexical, or semantic evidence retrieval.
* SYNTHESIZE: generate a temporary context program that may call those same
  primitives and apply a restricted source-grounded transformation.
* ACCEPT_CONTEXT: pass the accumulated evidence to one execution-model call.

The normal path has no compiler. The synthesizer is available from the first
round when the router believes a primitive call cannot express the evidence
need. All generated programs are declarative and provenance checked.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import re
import sqlite3
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any, Optional

import mem_router.runtime.codegen as generated
import mem_router.runtime.tools as previous


PRIMITIVE_RELATIONAL = "relational"
PRIMITIVE_LEXICAL = "lexical"
PRIMITIVE_SEMANTIC = "semantic"
PRIMITIVES = {
    PRIMITIVE_RELATIONAL,
    PRIMITIVE_LEXICAL,
    PRIMITIVE_SEMANTIC,
}

ACTION_CALL_PRIMITIVE = "CALL_PRIMITIVE"
ACTION_SYNTHESIZE = "SYNTHESIZE"
ACTION_ACCEPT = "ACCEPT_CONTEXT"
ACTION_TYPES = {
    ACTION_CALL_PRIMITIVE,
    ACTION_SYNTHESIZE,
    ACTION_ACCEPT,
}


PRIMITIVE_DESCRIPTIONS = """
Primitive engines:
- relational: Run one read-only SQLite SELECT over normalized records. Use it
  for exact filtering, joins, grouping, aggregation, sorting, arithmetic, and
  comparison. Use only columns in the metadata profile. Return record_id or
  source_record_ids; aggregates can use
  GROUP_CONCAT(record_id) AS source_record_ids.
  Arguments: {"query": "SELECT ...", "scope_record_ids": [... optional ...]}.
- lexical: BM25 keyword retrieval over raw record text. Use it for exact names,
  identifiers, dates, error codes, quotations, and distinctive vocabulary.
  Arguments: {"query": "...", "top_k": N,
  "scope_record_ids": [... optional ...]}.
- semantic: Dense-vector retrieval over record text. Use it for paraphrases,
  concepts, abstract similarity, and high-level relevance. It requires an
  embedding model and reports a failure if none is configured.
  Arguments: {"query": "...", "top_k": N,
  "scope_record_ids": [... optional ...]}.

All engines return evidence with source IDs, counts, truncation information,
and diagnostics. A scope restricts an engine to records selected earlier.
""".strip()


ROUTER_PROMPT = f"""
You are a low-cost adaptive evidence-routing policy. Prepare compact,
source-grounded context for a separate large executor. Do not answer the task.

Choose exactly one action per round and return JSON only.

Call one primitive:
{{
  "action": "CALL_PRIMITIVE",
  "evidence_goal": "what evidence this call should retrieve or compute",
  "primitive": "relational|lexical|semantic",
  "arguments": {{}},
  "reason": "brief strategy reason"
}}

Request a temporary synthesized context program:
{{
  "action": "SYNTHESIZE",
  "evidence_goal": "what source-grounded evidence the program must produce",
  "input_scope": "which source records or accumulated evidence matter",
  "required_output": "precise evidence contents with source IDs",
  "reason": "why one ordinary primitive call is inadequate"
}}

Accept the prepared evidence:
{{
  "action": "ACCEPT_CONTEXT",
  "reason": "why the evidence is sufficient or the best available"
}}

{PRIMITIVE_DESCRIPTIONS}

The synthesizer is available immediately, including in round zero. It can
compose relational, lexical, and semantic calls and then apply a restricted
source-grounded transformation. Choose it at the beginning when the evidence
need clearly requires adaptive composition, contrastive selection, an unusual
extraction, or another operation that a single primitive cannot express. Do
not require primitive failure first.

Prefer a direct primitive for a single ordinary lookup or relational query.
Synthesis prepares evidence; it must not answer, classify, or reason directly
from the task text, and it must not encode an expected final answer.
For demonstration-based tasks, a valid synthesized result may contain
contrastive examples, label counts, or label-conditioned evidence, but not the
predicted label for the current task.

Treat the source description as the contract for what the records contribute.
When nonempty source records are supplied, make a reasonable evidence attempt
before accepting empty context. Choose result counts that avoid both
insufficient evidence and unnecessary context; no fixed top-k range is
prescribed.

Inspect accumulated evidence and feedback. A successful tool status does not
mean that the evidence is relevant or sufficient. Retry only with materially
different arguments or strategy. Accept when the evidence lets the executor
perform the final inference. The executor sees the task, the source contract,
and accepted evidence.
""".strip()


SYNTHESIZER_PROMPT = f"""
Build a temporary source-grounded context program implementing the requested
evidence operation. Do not answer the task.

The program may call the same three trusted primitives available to the router:

{PRIMITIVE_DESCRIPTIONS}

Return JSON only:
{{
  "name": "short_program_name",
  "description": "what evidence the program produces",
  "steps": [
    {{
      "id": "step_name",
      "primitive": "relational|lexical|semantic",
      "input": "source, evidence, or an earlier step id",
      "arguments": {{}}
    }},
    {{
      "id": "optional_transform",
      "primitive": "transform",
      "inputs": ["an earlier step id"],
      "code": "[{{\"evidence\": field(row, \"text\"), \"source_record_ids\": source_ids(row)}} for row in inputs[\"an earlier step id\"]]"
    }}
  ],
  "emit": ["final step id"]
}}

Primitive steps may consume the full source or the source IDs emitted by one
earlier step. The ``evidence`` root contains records already accumulated by the
router. A relational step may instead use
``"inputs": ["first_step", "second_step"]``; each input becomes a read-only SQL
table with that exact name, allowing joins and set operations. SQL column names
still come from the metadata profile.

A transform is optional. It is one restricted Python expression, must return a
list of evidence objects, and must derive useful values from its inputs. Every
emitted object must contain nonempty source_record_ids copied from records
actually used. Do not hard-code an answer or attach arbitrary provenance. For
demonstration tasks, produce examples, contrasts, or label statistics rather
than a predicted label. Use the shortest program that satisfies the evidence
request.
""".strip()


EXECUTOR_PROMPT = """
Answer the task using the accepted evidence and its source contract. The
evidence may contain facts, computed values, or demonstrations whose patterns
must be applied to the task. Perform the final reasoning yourself.

Return only the concise final answer without explanation. If the evidence is
genuinely insufficient or contradictory, return exactly: I don't know
""".strip()


def _positive_integer(value: Any, *, name: str) -> int:
    if isinstance(value, str) and value.strip().isdigit():
        value = int(value.strip())
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def _scope_ids(arguments: Mapping[str, Any]) -> Optional[list[str]]:
    raw = arguments.get("scope_record_ids")
    if raw is None:
        return None
    if not (
        isinstance(raw, list)
        and all(isinstance(item, str) and item for item in raw)
    ):
        raise ValueError("scope_record_ids must be a list of nonempty strings.")
    # Routers frequently serialize an omitted optional scope as ``[]``. An
    # empty scope is never useful for evidence retrieval; treating it as the
    # documented unscoped/default call avoids searching zero records.
    normalized = list(dict.fromkeys(raw))
    return normalized or None


def validate_primitive_arguments(
    primitive: str,
    arguments: Any,
) -> dict[str, Any]:
    if primitive not in PRIMITIVES:
        raise ValueError(f"Unsupported primitive: {primitive}")
    if not isinstance(arguments, Mapping):
        raise ValueError("Primitive arguments must be an object.")
    scope = _scope_ids(arguments)

    if primitive == PRIMITIVE_RELATIONAL:
        query = arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("relational requires a nonempty SQL query.")
        validated = previous.validate_router_action(
            {
                "action": previous.ACTION_CALL_FIXED,
                "evidence_goal": "validate relational query",
                "tool": "sql",
                "arguments": {"query": query},
                "reason": "validation",
            },
            available_tools={"sql"},
        )
        normalized = {"query": validated["arguments"]["query"]}
    else:
        query = arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"{primitive} requires a nonempty query.")
        normalized = {
            "query": query.strip(),
            "top_k": _positive_integer(
                arguments.get("top_k"),
                name=f"{primitive} top_k",
            ),
        }

    if scope is not None:
        normalized["scope_record_ids"] = scope
    return normalized


def validate_router_action(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("Router action must be an object.")
    action = str(value.get("action", "")).strip().upper()
    if action not in ACTION_TYPES:
        raise ValueError(f"Unsupported router action: {action}")
    reason = value.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("Router action requires a brief reason.")

    if action == ACTION_ACCEPT:
        return {"action": action, "reason": reason.strip()}

    evidence_goal = value.get("evidence_goal")
    if not isinstance(evidence_goal, str) or not evidence_goal.strip():
        raise ValueError(f"{action} requires evidence_goal.")

    if action == ACTION_SYNTHESIZE:
        input_scope = value.get("input_scope")
        required_output = value.get("required_output")
        if not isinstance(input_scope, str) or not input_scope.strip():
            raise ValueError("SYNTHESIZE requires input_scope.")
        if not isinstance(required_output, str) or not required_output.strip():
            raise ValueError("SYNTHESIZE requires required_output.")
        return {
            "action": action,
            "evidence_goal": evidence_goal.strip(),
            "input_scope": input_scope.strip(),
            "required_output": required_output.strip(),
            "reason": reason.strip(),
        }

    primitive = str(value.get("primitive", "")).strip().lower()
    return {
        "action": action,
        "evidence_goal": evidence_goal.strip(),
        "primitive": primitive,
        "arguments": validate_primitive_arguments(
            primitive,
            value.get("arguments"),
        ),
        "reason": reason.strip(),
    }


def _tokens(text: str) -> list[str]:
    return re.findall(r"[\w]+", str(text).casefold(), flags=re.UNICODE)


class OpenAICompatibleEmbeddingModel(
    previous.OpenAICompatibleEmbeddingModel
):
    """Embedding client accepting indexed and order-preserving responses."""

    @classmethod
    def from_env(cls) -> "OpenAICompatibleEmbeddingModel":
        model = os.getenv("EMBEDDING_MODEL")
        api_key = os.getenv("EMBEDDING_API_KEY") or os.getenv("LLM_API_KEY")
        base_url = (
            os.getenv("EMBEDDING_BASE_URL")
            or os.getenv("LLM_BASE_URL")
        )
        missing = [
            name
            for name, value in {
                "EMBEDDING_MODEL": model,
                "EMBEDDING_API_KEY or LLM_API_KEY": api_key,
                "EMBEDDING_BASE_URL or LLM_BASE_URL": base_url,
            }.items()
            if not value
        ]
        if missing:
            raise RuntimeError(
                "Missing embedding configuration: " + ", ".join(missing)
            )
        return cls(model=model, api_key=api_key, base_url=base_url)

    @staticmethod
    def _ordered_embeddings(
        data: Mapping[str, Any],
        *,
        expected_count: int,
    ) -> list[list[float]]:
        rows = data.get("data")
        if not isinstance(rows, list):
            raise RuntimeError("Embedding response has no data list.")
        if all(
            isinstance(row, Mapping) and isinstance(row.get("index"), int)
            for row in rows
        ):
            rows = sorted(rows, key=lambda row: row["index"])
        try:
            embeddings = [
                list(row["embedding"])
                for row in rows
                if isinstance(row, Mapping)
            ]
        except (KeyError, TypeError) as exc:
            raise RuntimeError(
                "Embedding response contains an invalid row."
            ) from exc
        if len(embeddings) != expected_count:
            raise RuntimeError(
                "Embedding response count does not match the request."
            )
        return embeddings

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        request = urllib.request.Request(
            f"{self.base_url}/embeddings",
            data=json.dumps({
                "model": self.model,
                "input": list(texts),
            }).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                request,
                timeout=self.timeout_seconds,
            ) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"Embedding HTTP error {exc.code}: {body[:2000]}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Embedding connection error: {exc}") from exc
        self.last_usage = previous.fixed.base.normalize_provider_usage(
            data.get("usage")
        )
        return self._ordered_embeddings(
            data,
            expected_count=len(texts),
        )


class PrimitiveEngineSuite:
    """Three orthogonal engines over one normalized record collection."""

    def __init__(
        self,
        retriever: previous.Retriever,
        profile: Mapping[str, Any],
        *,
        max_returned_records: int = 30,
        max_result_chars: int = 8_000,
    ) -> None:
        self.retriever = retriever
        self.profile = dict(profile)
        self.max_returned_records = max_returned_records
        self.max_result_chars = max_result_chars
        self.rows = previous.MetadataProfiler.source_rows(retriever.records)
        self.row_by_id = {
            str(row["record_id"]): row
            for row in self.rows
        }
        self._legacy = previous.FixedToolSuite(
            retriever,
            profile,
            max_returned_records=max_returned_records,
            max_result_chars=max_result_chars,
        )
        self.call_counts = Counter({
            PRIMITIVE_RELATIONAL: 0,
            PRIMITIVE_LEXICAL: 0,
            PRIMITIVE_SEMANTIC: 0,
        })

    def reset_counts(self) -> None:
        for primitive in PRIMITIVES:
            self.call_counts[primitive] = 0

    def _indices(
        self,
        scope_record_ids: Optional[Sequence[str]],
    ) -> list[int]:
        if scope_record_ids is None:
            return list(range(len(self.retriever.records)))
        allowed = set(scope_record_ids)
        return [
            index
            for index, record in enumerate(self.retriever.records)
            if record.id in allowed
        ]

    def _enriched_record(
        self,
        index: int,
        *,
        score: float,
    ) -> dict[str, Any]:
        record = self.retriever.records[index]
        row = dict(self.row_by_id[record.id])
        row["score"] = round(float(score), 6)
        return row

    def _result(
        self,
        *,
        primitive: str,
        content: list[dict[str, Any]],
        total_matches: int,
        diagnostics: Mapping[str, Any],
    ) -> dict[str, Any]:
        result = self._legacy._result(
            tool=primitive,
            content=content,
            total_matches=total_matches,
            truncated=total_matches > len(content),
            diagnostics=diagnostics,
        )
        result["primitive"] = primitive
        result["tool"] = primitive
        return self._legacy._bound_result(result)

    def _lexical(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        query = str(arguments["query"])
        top_k = int(arguments["top_k"])
        indices = self._indices(arguments.get("scope_record_ids"))
        query_terms = _tokens(query)
        if not indices or not query_terms:
            return self._result(
                primitive=PRIMITIVE_LEXICAL,
                content=[],
                total_matches=0,
                diagnostics={"query": query, "scoped_record_count": len(indices)},
            )

        documents = {
            index: _tokens(self.retriever.records[index].text)
            for index in indices
        }
        document_frequency = Counter()
        for terms in documents.values():
            document_frequency.update(set(terms))
        average_length = (
            sum(len(terms) for terms in documents.values())
            / max(1, len(documents))
        )
        k1 = 1.5
        b = 0.75
        scored: list[tuple[float, int]] = []
        for index, terms in documents.items():
            counts = Counter(terms)
            length_norm = 1.0 - b + b * (
                len(terms) / max(1.0, average_length)
            )
            score = 0.0
            for term in query_terms:
                frequency = counts.get(term, 0)
                if not frequency:
                    continue
                frequency_docs = document_frequency.get(term, 0)
                inverse_document_frequency = math.log(
                    1.0
                    + (
                        len(documents) - frequency_docs + 0.5
                    ) / (frequency_docs + 0.5)
                )
                score += inverse_document_frequency * (
                    frequency * (k1 + 1.0)
                ) / (frequency + k1 * length_norm)
            if query.casefold() in self.retriever.records[index].text.casefold():
                score += 1.0
            if score > 0:
                scored.append((score, index))
        scored.sort(key=lambda item: (-item[0], item[1]))
        content = [
            self._enriched_record(index, score=score)
            for score, index in scored[:top_k]
        ]
        return self._result(
            primitive=PRIMITIVE_LEXICAL,
            content=content,
            total_matches=len(scored),
            diagnostics={
                "query": query,
                "requested_top_k": top_k,
                "scoped_record_count": len(indices),
                "ranking": "BM25",
            },
        )

    def _semantic(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        if self.retriever.embedding_model is None:
            raise RuntimeError(
                "semantic requires an embedding model; configure "
                "EMBEDDING_MODEL."
            )
        query = str(arguments["query"])
        top_k = int(arguments["top_k"])
        indices = self._indices(arguments.get("scope_record_ids"))
        embeddings = self.retriever._ensure_record_embeddings()
        query_embedding = self.retriever.embedding_model.embed([query])[0]
        scored = [
            (
                max(
                    0.0,
                    previous.fixed.base.cosine_similarity(
                        query_embedding,
                        embeddings[index],
                    ),
                ),
                index,
            )
            for index in indices
        ]
        scored.sort(key=lambda item: (-item[0], item[1]))
        positive = [item for item in scored if item[0] > 0.0]
        content = [
            self._enriched_record(index, score=score)
            for score, index in positive[:top_k]
        ]
        return self._result(
            primitive=PRIMITIVE_SEMANTIC,
            content=content,
            total_matches=len(positive),
            diagnostics={
                "query": query,
                "requested_top_k": top_k,
                "scoped_record_count": len(indices),
                "ranking": "dense_cosine",
            },
        )

    def _relational(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        scope = arguments.get("scope_record_ids")
        suite = self._legacy
        if scope is not None:
            allowed = set(scope)
            suite = previous.FixedToolSuite(
                self.retriever,
                self.profile,
                max_returned_records=self.max_returned_records,
                max_result_chars=self.max_result_chars,
            )
            suite.rows = [
                row
                for row in suite.rows
                if str(row.get("record_id")) in allowed
            ]
            suite.source_by_id = {
                record_id: row
                for record_id, row in suite.source_by_id.items()
                if record_id in allowed
            }
        result = suite.execute(
            "sql",
            {"query": arguments["query"]},
        )
        result["primitive"] = PRIMITIVE_RELATIONAL
        result["tool"] = PRIMITIVE_RELATIONAL
        result.setdefault("diagnostics", {})[
            "scoped_record_count"
        ] = len(suite.rows)
        return result

    def _create_relational_table(
        self,
        connection: sqlite3.Connection,
        *,
        table_name: str,
        source_ids: Sequence[str],
    ) -> None:
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,39}", table_name):
            raise ValueError("Invalid relational view name.")
        field_to_column = self.profile["sql"]["field_to_column"]
        column_definitions = [
            "record_id TEXT NOT NULL",
            "text TEXT NOT NULL",
            *[
                f'"{column}"'
                for column in field_to_column.values()
            ],
        ]
        connection.execute(
            f'CREATE TABLE "{table_name}" ('
            + ", ".join(column_definitions)
            + ")"
        )
        paths = list(field_to_column)
        insert_columns = [
            "record_id",
            "text",
            *[field_to_column[path] for path in paths],
        ]
        placeholders = ", ".join("?" for _ in insert_columns)
        quoted_columns = ", ".join(
            f'"{column}"'
            for column in insert_columns
        )
        values = []
        for source_id in dict.fromkeys(source_ids):
            row = self.row_by_id.get(source_id)
            if row is None:
                continue
            cells: list[Any] = [row["record_id"], row["text"]]
            for path in paths:
                item = previous.fixed._field_value(row, path)
                if isinstance(item, (Mapping, list)):
                    item = json.dumps(item, ensure_ascii=False)
                cells.append(item)
            values.append(cells)
        if values:
            connection.executemany(
                f'INSERT INTO "{table_name}" ({quoted_columns}) '
                f"VALUES ({placeholders})",
                values,
            )

    def execute_relational_views(
        self,
        *,
        query: str,
        views: Mapping[str, Sequence[Mapping[str, Any]]],
    ) -> dict[str, Any]:
        """Run one relational call over named prior-result views."""
        started = time.monotonic()
        self.call_counts[PRIMITIVE_RELATIONAL] += 1
        try:
            normalized_query = previous.validate_read_only_sql(query)
            connection = sqlite3.connect(":memory:")
            for name, values in views.items():
                self._create_relational_table(
                    connection,
                    table_name=name,
                    source_ids=_source_ids(values),
                )
            connection.execute("PRAGMA query_only = ON")
            deadline = time.monotonic() + 2.0
            connection.set_progress_handler(
                lambda: int(time.monotonic() > deadline),
                2_000,
            )
            try:
                cursor = connection.execute(normalized_query)
                names = [
                    str(description[0])
                    for description in (cursor.description or [])
                ]
                fetched = cursor.fetchmany(self.max_returned_records + 1)
            finally:
                connection.close()

            truncated = len(fetched) > self.max_returned_records
            fetched = fetched[: self.max_returned_records]
            known_ids = set(self.row_by_id)
            content = []
            for raw_row in fetched:
                row = {
                    name: value
                    for name, value in zip(names, raw_row)
                }
                source_ids = []
                if row.get("record_id") is not None:
                    source_ids.append(str(row["record_id"]))
                raw_ids = row.get("source_record_ids")
                if isinstance(raw_ids, str):
                    source_ids.extend(
                        item.strip()
                        for item in raw_ids.split(",")
                        if item.strip()
                    )
                source_ids = list(dict.fromkeys(source_ids))
                if not source_ids:
                    raise ValueError(
                        "Every SQL result row must include record_id or "
                        "source_record_ids."
                    )
                unknown = sorted(set(source_ids) - known_ids)
                if unknown:
                    raise ValueError(
                        "SQL result cites unknown record IDs: "
                        f"{unknown}"
                    )
                row["source_record_ids"] = source_ids
                content.append(row)
            result = self._result(
                primitive=PRIMITIVE_RELATIONAL,
                content=content,
                total_matches=len(content),
                diagnostics={
                    "query": normalized_query,
                    "columns": names,
                    "input_views": {
                        name: len(_source_ids(values))
                        for name, values in views.items()
                    },
                },
            )
            result["truncated"] = truncated
            result["status"] = "SUCCESS"
        except Exception as exc:
            result = {
                "status": "FAILURE",
                "tool": PRIMITIVE_RELATIONAL,
                "primitive": PRIMITIVE_RELATIONAL,
                "content": [],
                "results": [],
                "record_count": 0,
                "returned_count": 0,
                "total_matches": 0,
                "truncated": False,
                "source_record_ids": [],
                "fields_returned": [],
                "error_type": type(exc).__name__,
                "error_msg": str(exc)[:2000],
                "diagnostics": {
                    "input_views": list(views),
                },
            }
        result["elapsed_ms"] = round(
            (time.monotonic() - started) * 1000,
            3,
        )
        return result

    def execute(
        self,
        primitive: str,
        arguments: Mapping[str, Any],
    ) -> dict[str, Any]:
        started = time.monotonic()
        self.call_counts[primitive] += 1
        try:
            normalized = validate_primitive_arguments(
                primitive,
                arguments,
            )
            if primitive == PRIMITIVE_RELATIONAL:
                result = self._relational(normalized)
            elif primitive == PRIMITIVE_LEXICAL:
                result = self._lexical(normalized)
            else:
                result = self._semantic(normalized)
            result["status"] = result.get("status", "SUCCESS")
        except Exception as exc:
            result = {
                "status": "FAILURE",
                "tool": primitive,
                "primitive": primitive,
                "content": [],
                "results": [],
                "record_count": 0,
                "returned_count": 0,
                "total_matches": 0,
                "truncated": False,
                "source_record_ids": [],
                "fields_returned": [],
                "error_type": type(exc).__name__,
                "error_msg": str(exc)[:2000],
                "diagnostics": {},
            }
        result["elapsed_ms"] = round(
            (time.monotonic() - started) * 1000,
            3,
        )
        return result


def validate_synthesized_program(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("Synthesized program must be an object.")
    name = value.get("name")
    description = value.get("description")
    steps = value.get("steps")
    emit = value.get("emit")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Synthesized program requires name.")
    if not isinstance(description, str) or not description.strip():
        raise ValueError("Synthesized program requires description.")
    if not isinstance(steps, list) or not steps or len(steps) > 6:
        raise ValueError("Synthesized program needs one to six steps.")

    available = {"source", "evidence"}
    normalized_steps = []
    for raw in steps:
        if not isinstance(raw, Mapping):
            raise ValueError("Every synthesized step must be an object.")
        step_id = raw.get("id")
        if not (
            isinstance(step_id, str)
            and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,39}", step_id)
            and step_id not in available
        ):
            raise ValueError("Synthesized step id is invalid or duplicated.")
        primitive = str(raw.get("primitive", "")).strip().lower()
        if primitive in PRIMITIVES:
            raw_inputs = raw.get("inputs")
            if primitive == PRIMITIVE_RELATIONAL and raw_inputs is not None:
                if not (
                    isinstance(raw_inputs, list)
                    and raw_inputs
                    and all(
                        isinstance(item, str) and item in available
                        for item in raw_inputs
                    )
                ):
                    raise ValueError(
                        f"Step {step_id} references unavailable inputs."
                    )
                input_names = list(dict.fromkeys(raw_inputs))
            else:
                input_name = raw.get("input", "source")
                if (
                    not isinstance(input_name, str)
                    or input_name not in available
                ):
                    raise ValueError(
                        f"Step {step_id} references unavailable input."
                    )
                input_names = [input_name]
            step = {
                "id": step_id,
                "primitive": primitive,
                "inputs": input_names,
                "arguments": validate_primitive_arguments(
                    primitive,
                    raw.get("arguments"),
                ),
            }
        elif primitive == "transform":
            inputs = raw.get("inputs")
            code = raw.get("code")
            if not (
                isinstance(inputs, list)
                and inputs
                and all(
                    isinstance(item, str) and item in available
                    for item in inputs
                )
            ):
                raise ValueError(
                    f"Transform {step_id} needs available inputs."
                )
            validated_tool = previous.validate_synthesized_tool({
                "name": step_id,
                "code": code,
                "output_description": description,
            })
            step = {
                "id": step_id,
                "primitive": "transform",
                "inputs": list(dict.fromkeys(inputs)),
                "code": validated_tool["code"],
            }
        else:
            raise ValueError(
                f"Step {step_id} uses unsupported primitive {primitive!r}."
            )
        normalized_steps.append(step)
        available.add(step_id)

    if not (
        isinstance(emit, list)
        and emit
        and all(
            isinstance(item, str)
            and item in available - {"source", "evidence"}
            for item in emit
        )
    ):
        raise ValueError("emit must name one or more completed steps.")
    return {
        "name": name.strip(),
        "description": description.strip(),
        "steps": normalized_steps,
        "emit": list(dict.fromkeys(emit)),
    }


def _source_ids(value: Any) -> list[str]:
    return previous.fixed._source_record_ids(value)


class AdaptiveContextRouter(previous.AdaptiveContextRouter):
    """Three-engine router with primitive-composing fallback synthesis."""

    def __init__(
        self,
        *,
        router_llm: previous.fixed.base.ChatModel,
        abstraction_llm: previous.fixed.base.ChatModel,
        execution_llm: previous.fixed.base.ChatModel,
        retriever: previous.Retriever,
        operator_llm: Optional[previous.fixed.base.ChatModel] = None,
        max_router_rounds: int = 8,
        max_repairs: int = 1,
        max_evidence_chars: int = 14_000,
        synthesis_sample_records: int = 5,
    ) -> None:
        super().__init__(
            router_llm=router_llm,
            abstraction_llm=abstraction_llm,
            execution_llm=execution_llm,
            retriever=retriever,
            operator_llm=operator_llm,
            max_router_rounds=max_router_rounds,
            max_repairs=max_repairs,
            max_evidence_chars=max_evidence_chars,
            synthesis_sample_records=synthesis_sample_records,
        )
        self.profile.pop("available_tools", None)
        self.profile["available_primitives"] = sorted(PRIMITIVES)
        self.tools = PrimitiveEngineSuite(retriever, self.profile)
        self.synthesizer_requests = 0
        self.synthesizer_model_calls = 0

    def reset_task_state(self) -> None:
        super().reset_task_state()
        self.synthesizer_requests = 0
        self.synthesizer_model_calls = 0
        if hasattr(self, "tools"):
            self.tools.reset_counts()

    def _execute_synthesized_program(
        self,
        program: Mapping[str, Any],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        state: dict[str, list[dict[str, Any]]] = {
            "source": list(self.tools.rows),
            "evidence": [
                item.get("content")
                for item in self._bounded_evidence()
                if isinstance(item, Mapping)
                and isinstance(item.get("content"), Mapping)
            ],
        }
        intermediate = []
        for step in program["steps"]:
            step_id = step["id"]
            primitive = step["primitive"]
            if primitive in PRIMITIVES:
                arguments = dict(step["arguments"])
                input_names = step["inputs"]
                if (
                    primitive == PRIMITIVE_RELATIONAL
                    and len(input_names) > 1
                ):
                    result = self.tools.execute_relational_views(
                        query=arguments["query"],
                        views={
                            name: state[name]
                            for name in input_names
                        },
                    )
                else:
                    input_name = input_names[0]
                    if input_name != "source":
                        arguments["scope_record_ids"] = _source_ids(
                            state[input_name]
                        )
                    result = self.tools.execute(primitive, arguments)
                intermediate.append({
                    "step_id": step_id,
                    "primitive": primitive,
                    "status": result["status"],
                    "returned_count": result["returned_count"],
                    "total_matches": result["total_matches"],
                    "source_record_ids": result["source_record_ids"],
                    "error_msg": result.get("error_msg"),
                })
                if result["status"] != "SUCCESS":
                    raise RuntimeError(
                        f"Synthesized step {step_id} failed: "
                        f"{result.get('error_msg')}"
                    )
                state[step_id] = list(result.get("content", []))
            else:
                inputs = {
                    name: state[name]
                    for name in step["inputs"]
                }
                result = generated.execute_generated_expression(
                    code=step["code"],
                    inputs=inputs,
                )
                state[step_id] = result
                intermediate.append({
                    "step_id": step_id,
                    "primitive": "transform",
                    "status": "SUCCESS",
                    "returned_count": len(result),
                    "total_matches": len(result),
                    "source_record_ids": _source_ids(result),
                    "error_msg": None,
                })

        emitted = []
        fingerprints = set()
        for step_id in program["emit"]:
            for item in state[step_id]:
                fingerprint = json.dumps(
                    item,
                    ensure_ascii=False,
                    sort_keys=True,
                    default=str,
                )
                if fingerprint not in fingerprints:
                    fingerprints.add(fingerprint)
                    emitted.append(item)
        return emitted, intermediate

    def _synthesize(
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
                system_prompt=SYNTHESIZER_PROMPT,
                user_prompt=json.dumps(
                    {
                        "tool_specification": action,
                        "metadata_profile": self.profile,
                        "bounded_source_samples": self._synthesis_samples(),
                        "accumulated_evidence": self._bounded_evidence(),
                        "recent_execution_feedback": (
                            self.feedback_history[-2:]
                        ),
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                validator=validate_synthesized_program,
                max_tokens=2600,
            )
            emitted, intermediate = self._execute_synthesized_program(program)
            feedback = {
                "status": "SUCCESS",
                "tool": "synthesized_program",
                "tool_name": program["name"],
                "content": emitted,
                "results": emitted,
                "record_count": len(emitted),
                "returned_count": len(emitted),
                "total_matches": len(emitted),
                "truncated": False,
                "source_record_ids": _source_ids(emitted),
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
                "error_msg": None,
                "raw_synthesizer_output": raw,
            }
        except Exception as exc:
            program = {
                "name": "synthesis_failed",
                "description": action.get("required_output", ""),
                "steps": [],
                "emit": [],
            }
            feedback = {
                "status": "FAILURE",
                "tool": "synthesized_program",
                "tool_name": program["name"],
                "content": [],
                "results": [],
                "record_count": 0,
                "returned_count": 0,
                "total_matches": 0,
                "truncated": False,
                "source_record_ids": [],
                "fields_returned": [],
                "error_type": type(exc).__name__,
                "error_msg": str(exc),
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

    def _answer(self, task: str) -> str:
        source_contract = {
            "description": self.profile.get("description"),
            "representation": self.profile.get("representation"),
            "fields": self.profile.get("fields"),
        }
        return self.execution_llm.complete(
            system_prompt=EXECUTOR_PROMPT,
            user_prompt=json.dumps(
                {
                    "task": task,
                    "source_contract": source_contract,
                    "accepted_evidence": self._bounded_evidence(),
                },
                ensure_ascii=False,
                indent=2,
            ),
            temperature=0.0,
            max_tokens=int(
                os.getenv("TRAJECTORY_EXECUTOR_MAX_TOKENS", "800")
            ),
        ).strip()

    def _working_memory(self, termination: str) -> dict[str, Any]:
        return {
            "metadata_profile": self.profile,
            "accepted_evidence_count": len(self.evidence),
            "termination": termination,
            "primitive_calls": {
                name: int(self.tools.call_counts[name])
                for name in sorted(PRIMITIVES)
            },
            "synthesizer_requests": self.synthesizer_requests,
            "synthesizer_model_calls": self.synthesizer_model_calls,
        }

    def run(self, task: str) -> previous.fixed.base.AgentOutput:
        self.reset_task_state()

        for round_index in range(self.max_router_rounds):
            router_input = self._router_input(task, round_index)
            action, raw_action = self._call_json(
                self.router_llm,
                system_prompt=ROUTER_PROMPT,
                user_prompt=router_input,
                validator=validate_router_action,
                max_tokens=1200,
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

            if action["action"] == ACTION_ACCEPT:
                trace_item["accepted_evidence_count"] = len(self.evidence)
                self.trace.append(trace_item)
                return previous.fixed.base.AgentOutput(
                    answer=self._answer(task),
                    working_memory=self._working_memory("router_accept"),
                    trace=self.trace,
                )

            synthesized_program = None
            if action["action"] == ACTION_CALL_PRIMITIVE:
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
                        "name",
                        "synthesized_program",
                    )
                )

            added = 0
            if feedback["status"] == "SUCCESS":
                added = self._retain(
                    feedback.get("content", []),
                    origin=origin,
                )
            feedback["new_evidence_count"] = added
            temporary = previous.fixed.base.TemporaryResult(
                id=previous.fixed.base.new_id("result"),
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
                "action": ACTION_ACCEPT,
                "reason": "router round budget exhausted",
            },
            "program": {
                "operations": [{
                    "op": ACTION_ACCEPT.lower(),
                    "reason": "router round budget exhausted",
                }]
            },
            "results": [],
            "accepted_evidence_count": len(self.evidence),
            "automatic_budget_termination": True,
        })
        return previous.fixed.base.AgentOutput(
            answer=self._answer(task),
            working_memory=self._working_memory("max_router_rounds"),
            trace=self.trace,
        )


def compact_trace(
    trace: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    summary = []
    for item in trace:
        action = item.get("action", {})
        if not isinstance(action, Mapping):
            action = {}
        results = item.get("results", [])
        feedback = (
            results[0].get("content", {})
            if results and isinstance(results[0], Mapping)
            else {}
        )
        if not isinstance(feedback, Mapping):
            feedback = {}
        summary.append({
            "round": item.get("round"),
            "action": action.get("action"),
            "primitive": action.get("primitive"),
            "status": feedback.get("status"),
            "returned_count": feedback.get("returned_count"),
            "total_matches": feedback.get("total_matches"),
            "new_evidence_count": feedback.get("new_evidence_count"),
            "error_msg": feedback.get("error_msg"),
            "accepted_evidence_count": item.get(
                "accepted_evidence_count"
            ),
        })
    return summary


AgentOutput = previous.AgentOutput
ContextRecord = previous.ContextRecord
Retriever = previous.Retriever
OpenAICompatibleChatModel = previous.OpenAICompatibleChatModel
