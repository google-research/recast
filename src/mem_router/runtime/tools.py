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

"""Adaptive fixed-tool routing with fallback tool synthesis.

The small router chooses one action per round:

* CALL_FIXED: execute a deterministic retrieval/query tool.
* SYNTHESIZE: ask a separate raw code model for a temporary extractor.
* ACCEPT_CONTEXT: pass the bounded accumulated evidence to the executor.

The router owns tool choice and arguments. There is no compiler in the normal
fixed-tool path. Synthesized code is a rare fallback and executes as a
restricted expression in the sandbox implemented by
``mem_router.runtime.codegen``.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import math
import re
import sqlite3
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any, Optional

import mem_router.runtime.programs as fixed
import mem_router.runtime.codegen as generated


FIXED_TOOL_DESCRIPTIONS = """
Fixed tools:
- search: Rank independent text records by exact, semantic, or hybrid
  relevance. Use it for fact lookup, examples, and ordinary unstructured text.
  Arguments: {"query": "...", "method": "exact|semantic|hybrid", "top_k": N}.
- sql: Execute one read-only SQLite SELECT over the normalized records table.
  Use it for exact structured filtering, joins, grouping, aggregation,
  arithmetic, sorting, and comparisons. Use only columns listed in the metadata
  profile. Every result must contain record_id or source_record_ids; aggregate
  queries can use GROUP_CONCAT(record_id) AS source_record_ids.
  Arguments: {"query": "SELECT ..."}.
- hierarchical_search: First rank document/section groups and then rank records
  inside selected groups. Use only when the metadata profile says it is
  available. Arguments: {"query": "...", "method":
  "exact|semantic|hybrid", "top_k_groups": N, "top_k_records": N}.
""".strip()


ROUTER_PROMPT = f"""
You are a low-cost adaptive retrieval policy. Prepare a small, useful evidence
context for a separate large executor model. Do not answer the task.

Choose exactly one action per round and return JSON only.

Call a fixed tool:
{{
  "action": "CALL_FIXED",
  "evidence_goal": "what this call should retrieve or compute",
  "tool": "search|sql|hierarchical_search",
  "arguments": {{}},
  "reason": "brief strategy reason"
}}

Request fallback synthesis:
{{
  "action": "SYNTHESIZE",
  "evidence_goal": "what source-grounded evidence the tool must produce",
  "input_scope": "source records or accumulated evidence to transform",
  "required_output": "evidence contents derived from source data, with source IDs",
  "reason": "why available fixed tools are inadequate"
}}

Accept the prepared context:
{{
  "action": "ACCEPT_CONTEXT",
  "reason": "why the evidence is sufficient or the best available"
}}

{FIXED_TOOL_DESCRIPTIONS}

The metadata profile states which fixed tools are available and describes their
columns or hierarchy. Generate the fixed tool's arguments yourself; no compiler
will reinterpret them.
Choose result counts that are reasonable for the evidence goal: avoid both too
little evidence to establish the answer and unnecessary context that obscures
the useful records.

Treat the source description as the contract for what the records contribute
to the task. When nonempty source records are supplied, do not accept an empty
evidence set before making a reasonable retrieval attempt. If the description
says the source supplies instance-specific context, retrieve evidence that lets
the executor apply that context rather than deciding that the task is
self-contained. Empty evidence is appropriate only after access attempts fail
to find relevant material.

Prefer a fixed tool when it naturally expresses the retrieval or computation.
Use synthesis only when fixed tools are structurally incompatible, cannot
express the needed operation, or repeated feedback shows that they cannot
produce adequate evidence. Synthesis creates a source-processing tool; it must
not answer, classify, or reason directly from the task text, and it must not
encode an expected final answer as a literal. A successful status does not
guarantee useful evidence: inspect bounded content and diagnostics for empty,
excessive, irrelevant, incomplete, or contradictory results.

Exact deterministic derived values are valid evidence, not final-answer
generation. When the task requires structured filtering, arithmetic, grouping,
aggregation, sorting, or comparison and SQL can express it safely, prefer a SQL
result containing the derived value plus its operand provenance over accepting
several ambiguous raw records and asking the executor to recompute it.

Use execution feedback to retry with materially different arguments, switch
tools, synthesize, or accept. Do not repeat an equivalent zero-yield call.
Accept once the accumulated evidence is compact and sufficient for the executor
to answer. The executor will see only the task and accepted evidence.
""".strip()


SYNTHESIZER_PROMPT = """
Implement the router's custom extraction specification faithfully. Do not
answer the task or choose a different retrieval strategy.

Return JSON only:
{
  "name": "descriptive_tool_name",
  "code": "[{\"value\": ..., \"source_record_ids\": source_ids(...)}]",
  "output_description": "what the returned evidence contains"
}

Code must be one restricted Python expression operating on ``inputs["source"]``
and returning a list of JSON evidence objects. Every object must contain a
non-empty source_record_ids list copied from records actually used.
At least one returned evidence value must be extracted or computed from source
content. Do not hard-code a task answer or attach an arbitrary source ID to a
constant.

Source records contain record_id, text, metadata, and—when text is a JSON
object—content. Available helpers:
field(value, path), number(value), source_ids(value), parse_json(text),
lower(text), strip(text), split(text, separator), replace(text, old, new),
contains(text, fragment), regex_findall(pattern, text), len, min, max, sum,
sorted, round, abs, enumerate, zip, range, str, int, float.

Imports, assignments, attribute access, filesystem access, network access, and
arbitrary function calls are forbidden. Use the bounded samples only to
understand representation; the expression runs over the complete normalized
source.
""".strip()


EXECUTOR_PROMPT = """
Answer the task using the accepted evidence as the only external context.
Return only the concise final answer without explanation. If the evidence is
insufficient, return exactly: I don't know
""".strip()


ACTION_CALL_FIXED = "CALL_FIXED"
ACTION_SYNTHESIZE = "SYNTHESIZE"
ACTION_ACCEPT = "ACCEPT_CONTEXT"
ACTION_TYPES = {
    ACTION_CALL_FIXED,
    ACTION_SYNTHESIZE,
    ACTION_ACCEPT,
}
SEARCH_METHODS = {"exact", "semantic", "hybrid"}
SQL_FORBIDDEN_PATTERN = re.compile(
    r"\b("
    r"attach|detach|pragma|insert|update|delete|create|alter|drop|"
    r"vacuum|reindex|analyze|begin|commit|rollback|savepoint|release"
    r")\b|\breplace\s+(?:or\s+\w+\s+)?into\b",
    flags=re.IGNORECASE,
)


def _json_object(text: str) -> dict[str, Any]:
    value = fixed.base.extract_json(text)
    if not isinstance(value, Mapping):
        raise ValueError("Expected one JSON object.")
    return dict(value)


def validate_router_action(
    value: Any,
    *,
    available_tools: Optional[set[str]] = None,
) -> dict[str, Any]:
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

    tool = str(value.get("tool", "")).strip().lower()
    arguments = value.get("arguments")
    if available_tools is not None and tool not in available_tools:
        raise ValueError(
            f"Tool {tool!r} is unavailable. Available tools: "
            f"{sorted(available_tools)}"
        )
    if not isinstance(arguments, Mapping):
        raise ValueError("CALL_FIXED arguments must be an object.")

    normalized_arguments: dict[str, Any]
    if tool == "search":
        query = arguments.get("query")
        method = str(arguments.get("method", "")).strip().lower()
        top_k = arguments.get("top_k")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("search requires a non-empty query.")
        if method not in SEARCH_METHODS:
            raise ValueError("search method must be exact, semantic, or hybrid.")
        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k < 1
        ):
            raise ValueError("search top_k must be a positive integer.")
        normalized_arguments = {
            "query": query.strip(),
            "method": method,
            "top_k": top_k,
        }
    elif tool == "sql":
        query = arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("sql requires a non-empty query.")
        normalized_arguments = {"query": validate_read_only_sql(query)}
    elif tool == "hierarchical_search":
        query = arguments.get("query")
        method = str(arguments.get("method", "")).strip().lower()
        top_groups = arguments.get("top_k_groups")
        top_records = arguments.get("top_k_records")
        if not isinstance(query, str) or not query.strip():
            raise ValueError(
                "hierarchical_search requires a non-empty query."
            )
        if method not in SEARCH_METHODS:
            raise ValueError(
                "hierarchical_search method must be exact, semantic, or hybrid."
            )
        for name, number in (
            ("top_k_groups", top_groups),
            ("top_k_records", top_records),
        ):
            if (
                isinstance(number, bool)
                or not isinstance(number, int)
                or number < 1
            ):
                raise ValueError(f"{name} must be a positive integer.")
        normalized_arguments = {
            "query": query.strip(),
            "method": method,
            "top_k_groups": top_groups,
            "top_k_records": top_records,
        }
    else:
        raise ValueError(f"Unsupported fixed tool: {tool}")

    return {
        "action": action,
        "evidence_goal": evidence_goal.strip(),
        "tool": tool,
        "arguments": normalized_arguments,
        "reason": reason.strip(),
    }


def validate_read_only_sql(query: str) -> str:
    normalized = query.strip()
    if normalized.endswith(";"):
        normalized = normalized[:-1].strip()
    executable = re.sub(r"'(?:''|[^'])*'", "''", normalized)
    executable = re.sub(r'"(?:""|[^"])*"', '""', executable)
    executable = re.sub(
        r"--[^\n]*|/\*.*?\*/", " ", executable, flags=re.DOTALL
    )
    if ";" in executable:
        raise ValueError("SQL tool accepts exactly one statement.")
    if not re.match(r"^(select|with)\b", normalized, flags=re.IGNORECASE):
        raise ValueError("SQL tool accepts only SELECT or WITH queries.")
    if SQL_FORBIDDEN_PATTERN.search(executable):
        raise ValueError("SQL query contains a forbidden statement.")
    return normalized


def _value_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, Mapping):
        return "object"
    return type(value).__name__


def _flatten(
    value: Any,
    *,
    prefix: str,
    output: dict[str, Any],
    depth: int = 0,
    max_depth: int = 3,
) -> None:
    if isinstance(value, Mapping) and depth < max_depth:
        for key, nested in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            _flatten(
                nested,
                prefix=path,
                output=output,
                depth=depth + 1,
                max_depth=max_depth,
            )
    else:
        output[prefix] = value


def _safe_sql_column(path: str, used: set[str]) -> str:
    candidate = re.sub(r"[^a-zA-Z0-9_]", "_", path.replace(".", "__"))
    candidate = re.sub(r"_+", "_", candidate).strip("_").lower()
    if not candidate or candidate[0].isdigit():
        candidate = "field_" + candidate
    base = candidate
    suffix = 2
    while candidate in used:
        candidate = f"{base}_{suffix}"
        suffix += 1
    used.add(candidate)
    return candidate


class Retriever(fixed.Retriever):
    """Searchable normalized records with optional source hints."""


class MetadataProfiler:
    """Deterministic, bounded structural profiling over normalized records."""

    HIERARCHY_TERMS = (
        "document",
        "doc",
        "page",
        "section",
        "chapter",
        "title",
    )

    def __init__(
        self,
        retriever: Retriever,
        *,
        max_profile_records: int = 500,
        max_fields: int = 60,
        max_sample_values: int = 4,
    ) -> None:
        self.retriever = retriever
        self.max_profile_records = max_profile_records
        self.max_fields = max_fields
        self.max_sample_values = max_sample_values

    @staticmethod
    def source_rows(records: Sequence[fixed.ContextRecord]) -> list[dict[str, Any]]:
        rows = []
        for record in records:
            row: dict[str, Any] = {
                "record_id": record.id,
                "text": record.text,
                "metadata": dict(record.metadata),
            }
            try:
                content = json.loads(record.text)
            except (json.JSONDecodeError, TypeError):
                content = None
            if isinstance(content, Mapping):
                row["content"] = dict(content)
            rows.append(row)
        return rows

    def build(self) -> dict[str, Any]:
        rows = self.source_rows(self.retriever.records)
        sampled = rows[: self.max_profile_records]
        types: dict[str, set[str]] = defaultdict(set)
        values: dict[str, list[Any]] = defaultdict(list)
        json_object_records = 0
        plain_text_records = 0

        for row in sampled:
            flattened: dict[str, Any] = {}
            _flatten(row.get("metadata", {}), prefix="metadata", output=flattened)
            if isinstance(row.get("content"), Mapping):
                json_object_records += 1
                _flatten(row["content"], prefix="content", output=flattened)
            else:
                plain_text_records += 1
            for path, item in flattened.items():
                types[path].add(_value_type(item))
                if (
                    isinstance(item, (str, int, float, bool))
                    and len(values[path]) < self.max_sample_values
                    and item not in values[path]
                    and len(str(item)) <= 80
                ):
                    values[path].append(item)

        ordered_fields = sorted(types)[: self.max_fields]
        used_columns = {"record_id", "text"}
        sql_columns = {
            path: _safe_sql_column(path, used_columns)
            for path in ordered_fields
        }

        hierarchy_candidates = []
        for path in ordered_fields:
            leaf = path.rsplit(".", 1)[-1].casefold()
            if not any(term in leaf for term in self.HIERARCHY_TERMS):
                continue
            observed = {
                json.dumps(
                    self._path_value(row, path),
                    ensure_ascii=False,
                    sort_keys=True,
                    default=str,
                )
                for row in sampled
                if self._path_value(row, path) not in (None, "")
            }
            if 1 < len(observed) < max(2, len(sampled)):
                hierarchy_candidates.append({
                    "field": path,
                    "unique_values_in_sample": len(observed),
                })

        hierarchy_field = (
            hierarchy_candidates[0]["field"]
            if hierarchy_candidates
            else None
        )
        available_tools = ["search", "sql"]
        if hierarchy_field:
            available_tools.append("hierarchical_search")

        supplied = dict(getattr(self.retriever, "source_schema", {}) or {})
        description = (
            supplied.get("description")
            or getattr(self.retriever, "source_description", None)
        )
        return {
            "representation": supplied.get(
                "representation", "normalized independent records"
            ),
            "description": description,
            "record_count": len(rows),
            "profiled_record_count": len(sampled),
            "record_formats": {
                "json_object_text": json_object_records,
                "plain_or_other_text": plain_text_records,
            },
            "fields": {
                path: {
                    "types": sorted(types[path]),
                    "examples": values.get(path, []),
                    "sql_column": sql_columns[path],
                }
                for path in ordered_fields
            },
            "sql": {
                "table": "records",
                "base_columns": ["record_id", "text"],
                "field_to_column": sql_columns,
                "provenance_requirement": (
                    "Every row must return record_id or source_record_ids. "
                    "Aggregates can use GROUP_CONCAT(record_id) AS "
                    "source_record_ids."
                ),
            },
            "hierarchy": {
                "available": bool(hierarchy_field),
                "group_field": hierarchy_field,
                "candidates": hierarchy_candidates[:5],
            },
            "available_tools": available_tools,
            "warnings": (
                []
                if description
                else [
                    "No semantic source description was supplied; the profile "
                    "contains structural observations only."
                ]
            ),
        }

    @staticmethod
    def _path_value(row: Mapping[str, Any], path: str) -> Any:
        return fixed._field_value(row, path)


class FixedToolSuite:
    def __init__(
        self,
        retriever: Retriever,
        profile: Mapping[str, Any],
        *,
        max_returned_records: int = 30,
        max_result_chars: int = 8_000,
        sql_timeout_seconds: float = 2.0,
    ) -> None:
        self.retriever = retriever
        self.profile = dict(profile)
        self.max_returned_records = max_returned_records
        self.max_result_chars = max_result_chars
        self.sql_timeout_seconds = sql_timeout_seconds
        self.rows = MetadataProfiler.source_rows(retriever.records)
        self.source_by_id = {
            str(row["record_id"]): row for row in self.rows
        }

    def execute(
        self, tool: str, arguments: Mapping[str, Any]
    ) -> dict[str, Any]:
        started = time.monotonic()
        try:
            if tool == "search":
                result = self._search(arguments)
            elif tool == "sql":
                result = self._sql(arguments)
            elif tool == "hierarchical_search":
                result = self._hierarchical_search(arguments)
            else:
                raise ValueError(f"Unknown fixed tool: {tool}")
            result["status"] = "SUCCESS"
        except Exception as exc:
            result = {
                "status": "FAILURE",
                "tool": tool,
                "content": [],
                "record_count": 0,
                "returned_count": 0,
                "total_matches": 0,
                "truncated": False,
                "source_record_ids": [],
                "fields_returned": [],
                "error_type": type(exc).__name__,
                "error_msg": str(exc),
            }
        result["elapsed_ms"] = round(
            (time.monotonic() - started) * 1000, 3
        )
        return self._bound_result(result)

    def _enrich(self, row: Mapping[str, Any]) -> dict[str, Any]:
        record_id = str(row.get("record_id", ""))
        source = self.source_by_id.get(record_id, {})
        return {
            **dict(row),
            **{
                key: value
                for key, value in source.items()
                if key not in {"record_id", "text"}
            },
        }

    def _search(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        requested_k = int(arguments["top_k"])
        diagnostic_k = min(
            max(requested_k, self.max_returned_records),
            max(1, len(self.retriever.records)),
        )
        raw = self.retriever.search(
            query=str(arguments["query"]),
            mode=str(arguments["method"]),
            top_k=diagnostic_k,
        )
        matches = [
            self._enrich(row)
            for row in raw
            if float(row.get("score", 0.0)) > 0.0
        ]
        selected = matches[:requested_k]
        return self._result(
            tool="search",
            content=selected,
            total_matches=len(matches),
            truncated=len(matches) > len(selected),
            diagnostics={
                "query": arguments["query"],
                "method": arguments["method"],
                "requested_top_k": requested_k,
            },
        )

    def _build_sqlite(self) -> sqlite3.Connection:
        connection = sqlite3.connect(":memory:")
        field_to_column = self.profile["sql"]["field_to_column"]
        columns = ["record_id TEXT NOT NULL", "text TEXT NOT NULL"]
        columns.extend(
            f'"{column}"'
            for column in field_to_column.values()
        )
        connection.execute(
            "CREATE TABLE records (" + ", ".join(columns) + ")"
        )
        paths = list(field_to_column)
        insert_columns = ["record_id", "text"] + [
            field_to_column[path] for path in paths
        ]
        placeholders = ", ".join("?" for _ in insert_columns)
        quoted = ", ".join(f'"{column}"' for column in insert_columns)
        insert_sql = (
            f"INSERT INTO records ({quoted}) VALUES ({placeholders})"
        )
        values = []
        for row in self.rows:
            cells: list[Any] = [row["record_id"], row["text"]]
            for path in paths:
                item = fixed._field_value(row, path)
                if isinstance(item, (Mapping, list)):
                    item = json.dumps(item, ensure_ascii=False)
                cells.append(item)
            values.append(cells)
        connection.executemany(insert_sql, values)
        connection.execute("PRAGMA query_only = ON")
        return connection

    def _sql(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        query = validate_read_only_sql(str(arguments["query"]))
        connection = self._build_sqlite()
        deadline = time.monotonic() + self.sql_timeout_seconds

        def progress() -> int:
            return int(time.monotonic() > deadline)

        connection.set_progress_handler(progress, 2_000)
        try:
            cursor = connection.execute(query)
            names = [
                str(description[0])
                for description in (cursor.description or [])
            ]
            fetched = cursor.fetchmany(self.max_returned_records + 1)
        finally:
            connection.close()

        truncated = len(fetched) > self.max_returned_records
        fetched = fetched[: self.max_returned_records]
        content = []
        known_ids = set(self.source_by_id)
        for raw_row in fetched:
            row = {
                name: value for name, value in zip(names, raw_row)
            }
            source_ids: list[str] = []
            if row.get("record_id") is not None:
                source_ids.append(str(row["record_id"]))
            raw_ids = row.get("source_record_ids")
            if isinstance(raw_ids, str):
                source_ids.extend(
                    item.strip()
                    for item in raw_ids.split(",")
                    if item.strip()
                )
            elif isinstance(raw_ids, list):
                source_ids.extend(str(item) for item in raw_ids)
            source_ids = list(dict.fromkeys(source_ids))
            if not source_ids:
                raise ValueError(
                    "Every SQL result row must include record_id or "
                    "source_record_ids."
                )
            unknown = sorted(set(source_ids) - known_ids)
            if unknown:
                raise ValueError(
                    f"SQL result cites unknown record IDs: {unknown}"
                )
            row["source_record_ids"] = source_ids
            content.append(row)

        return self._result(
            tool="sql",
            content=content,
            total_matches=len(content),
            truncated=truncated,
            diagnostics={
                "query": query,
                "columns": names,
            },
        )

    def _hierarchical_search(
        self, arguments: Mapping[str, Any]
    ) -> dict[str, Any]:
        hierarchy = self.profile.get("hierarchy", {})
        group_field = (
            hierarchy.get("group_field")
            if isinstance(hierarchy, Mapping)
            else None
        )
        if not isinstance(group_field, str) or not group_field:
            raise ValueError("No usable hierarchy was detected.")

        groups: dict[str, list[fixed.ContextRecord]] = defaultdict(list)
        for row, record in zip(self.rows, self.retriever.records):
            value = fixed._field_value(row, group_field)
            if value not in (None, ""):
                groups[str(value)].append(record)
        if not groups:
            raise ValueError("The hierarchy field contains no groups.")

        group_records = []
        for index, (name, records) in enumerate(groups.items()):
            preview = "\n".join(record.text[:1200] for record in records[:5])
            group_records.append(
                fixed.ContextRecord(
                    id=f"group_{index}",
                    text=f"{name}\n{preview}",
                    metadata={"group_name": name},
                )
            )
        group_retriever = Retriever(
            group_records,
            source_description="Automatically detected record groups.",
            embedding_model=self.retriever.embedding_model,
        )
        ranked_groups = group_retriever.search(
            query=str(arguments["query"]),
            mode=str(arguments["method"]),
            top_k=int(arguments["top_k_groups"]),
        )
        selected_names = [
            str(group_records[int(row["record_id"].split("_")[-1])].metadata[
                "group_name"
            ])
            for row in ranked_groups
            if float(row.get("score", 0.0)) > 0.0
        ]
        candidate_records = [
            record
            for name in selected_names
            for record in groups[name]
        ]
        nested = Retriever(
            candidate_records,
            source_description="Records inside selected groups.",
            embedding_model=self.retriever.embedding_model,
        )
        rows = nested.search(
            query=str(arguments["query"]),
            mode=str(arguments["method"]),
            top_k=int(arguments["top_k_records"]),
        )
        content = [
            self._enrich(row)
            for row in rows
            if float(row.get("score", 0.0)) > 0.0
        ]
        return self._result(
            tool="hierarchical_search",
            content=content,
            total_matches=len(content),
            truncated=False,
            diagnostics={
                "query": arguments["query"],
                "method": arguments["method"],
                "group_field": group_field,
                "selected_groups": selected_names,
                "candidate_record_count": len(candidate_records),
            },
        )

    def _result(
        self,
        *,
        tool: str,
        content: list[dict[str, Any]],
        total_matches: int,
        truncated: bool,
        diagnostics: Mapping[str, Any],
    ) -> dict[str, Any]:
        return {
            "tool": tool,
            "content": content,
            "results": content,
            "record_count": len(content),
            "returned_count": len(content),
            "total_matches": total_matches,
            "truncated": truncated,
            "source_record_ids": fixed._source_record_ids(content),
            "fields_returned": sorted({
                str(key)
                for row in content
                if isinstance(row, Mapping)
                for key in row
            }),
            "diagnostics": dict(diagnostics),
            "error_msg": None,
        }

    def _bound_result(self, result: dict[str, Any]) -> dict[str, Any]:
        content = result.get("content")
        if not isinstance(content, list):
            return result
        bounded = []
        consumed = 0
        for item in content[: self.max_returned_records]:
            encoded = json.dumps(
                item, ensure_ascii=False, default=str
            )
            if bounded and consumed + len(encoded) > self.max_result_chars:
                result["truncated"] = True
                break
            if len(encoded) > self.max_result_chars:
                encoded = encoded[: self.max_result_chars]
                item = {
                    "text": encoded,
                    "source_record_ids": fixed._source_record_ids(item),
                    "content_truncated": True,
                }
                result["truncated"] = True
            bounded.append(item)
            consumed += len(encoded)
        result["content"] = bounded
        result["results"] = bounded
        result["returned_count"] = len(bounded)
        result["record_count"] = len(bounded)
        result["source_record_ids"] = fixed._source_record_ids(bounded)
        return result


def validate_synthesized_tool(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("Synthesized tool must be an object.")
    name = value.get("name")
    code = value.get("code")
    description = value.get("output_description")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Synthesized tool requires name.")
    if not isinstance(description, str) or not description.strip():
        raise ValueError("Synthesized tool requires output_description.")
    if not isinstance(code, str):
        raise ValueError("Synthesized tool requires code.")
    normalized_code = generated._validate_generated_expression(code)
    tree = ast.parse(normalized_code, mode="eval")
    reads_source_content = any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"field", "parse_json"}
        for node in ast.walk(tree)
    )
    if not reads_source_content:
        raise ValueError(
            "Synthesized evidence must read source content with field() "
            "or parse_json(); provenance-only source access is insufficient."
        )

    derived_evidence_value = False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        for key_node, value_node in zip(node.keys, node.values):
            if not (
                isinstance(key_node, ast.Constant)
                and isinstance(key_node.value, str)
            ):
                continue
            if key_node.value in {"source_record_ids", "record_id"}:
                continue
            if not isinstance(value_node, ast.Constant):
                derived_evidence_value = True
    if not derived_evidence_value:
        raise ValueError(
            "Synthesized evidence cannot consist only of literal values; "
            "return a value extracted or computed from source content."
        )

    return {
        "name": name.strip(),
        "code": normalized_code,
        "output_description": description.strip(),
    }


class AdaptiveContextRouter:
    def __init__(
        self,
        *,
        router_llm: fixed.base.ChatModel,
        abstraction_llm: fixed.base.ChatModel,
        execution_llm: fixed.base.ChatModel,
        retriever: Retriever,
        operator_llm: Optional[fixed.base.ChatModel] = None,
        max_router_rounds: int = 8,
        max_repairs: int = 1,
        max_evidence_chars: int = 14_000,
        synthesis_sample_records: int = 5,
    ) -> None:
        self.router_llm = router_llm
        self.synthesizer_llm = operator_llm or abstraction_llm
        self.execution_llm = execution_llm
        self.retriever = retriever
        self.max_router_rounds = max_router_rounds
        self.max_repairs = max_repairs
        self.max_evidence_chars = max_evidence_chars
        self.synthesis_sample_records = synthesis_sample_records
        self.trace: list[dict[str, Any]] = []
        self.evidence: list[dict[str, Any]] = []
        self.feedback_history: list[dict[str, Any]] = []
        self._evidence_fingerprints: set[str] = set()
        self.profile = MetadataProfiler(retriever).build()
        self.tools = FixedToolSuite(retriever, self.profile)

    def reset_task_state(self) -> None:
        self.trace = []
        self.evidence = []
        self.feedback_history = []
        self._evidence_fingerprints = set()

    def _call_json(
        self,
        model: fixed.base.ChatModel,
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
                    user_prompt=json.dumps(
                        {
                            "instruction": (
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
        raise RuntimeError(f"Could not obtain valid JSON: {last_error}")

    def _router_input(self, task: str, round_index: int) -> str:
        return json.dumps(
            {
                "task": task,
                "round": round_index,
                "metadata_profile": self.profile,
                "accumulated_evidence": self._bounded_evidence(),
                "execution_feedback_history": self.feedback_history[-4:],
            },
            ensure_ascii=False,
            indent=2,
        )

    def _bounded_evidence(self) -> list[dict[str, Any]]:
        bounded = []
        used = 0
        for item in self.evidence:
            encoded = json.dumps(item, ensure_ascii=False, default=str)
            if bounded and used + len(encoded) > self.max_evidence_chars:
                break
            bounded.append(item)
            used += len(encoded)
        return bounded

    @staticmethod
    def _compact_evidence_item(item: Any) -> Any:
        """Remove deterministic duplicate representations before retention."""
        if not isinstance(item, Mapping):
            return item
        compact = dict(item)
        content = compact.get("content")
        text = compact.get("text")
        if isinstance(content, (Mapping, list)) and isinstance(text, str):
            try:
                if json.loads(text) == content:
                    compact.pop("text", None)
            except (json.JSONDecodeError, TypeError):
                pass
        for key in ("score", "semantic_score", "exact_match_count"):
            compact.pop(key, None)
        return compact

    def _retain(self, content: Any, *, origin: str) -> int:
        items = content if isinstance(content, list) else [content]
        added = 0
        for item in items:
            item = self._compact_evidence_item(item)
            fingerprint = json.dumps(
                item,
                ensure_ascii=False,
                sort_keys=True,
                default=str,
            )
            if fingerprint in self._evidence_fingerprints:
                continue
            candidate = {
                "origin": origin,
                "content": item,
                "source_record_ids": fixed._source_record_ids(item),
            }
            encoded = json.dumps(
                candidate, ensure_ascii=False, default=str
            )
            current_size = sum(
                len(json.dumps(value, ensure_ascii=False, default=str))
                for value in self.evidence
            )
            if self.evidence and current_size + len(encoded) > (
                self.max_evidence_chars
            ):
                break
            self._evidence_fingerprints.add(fingerprint)
            self.evidence.append(candidate)
            added += 1
        return added

    @staticmethod
    def _feedback_summary(
        feedback: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Keep diagnostics for routing; evidence already holds tool content."""
        keys = (
            "status",
            "tool",
            "tool_name",
            "record_count",
            "returned_count",
            "total_matches",
            "truncated",
            "source_record_ids",
            "fields_returned",
            "diagnostics",
            "error_type",
            "error_msg",
            "elapsed_ms",
            "new_evidence_count",
        )
        return {
            key: feedback[key]
            for key in keys
            if key in feedback
        }

    def _synthesis_samples(self) -> list[dict[str, Any]]:
        rows = self.tools.rows
        if not rows:
            return []
        if len(rows) <= self.synthesis_sample_records:
            indices = list(range(len(rows)))
        elif self.synthesis_sample_records == 1:
            indices = [len(rows) // 2]
        else:
            indices = [
                round(
                    index
                    * (len(rows) - 1)
                    / (self.synthesis_sample_records - 1)
                )
                for index in range(self.synthesis_sample_records)
            ]
        samples = []
        for index in indices:
            row = dict(rows[index])
            if len(str(row.get("text", ""))) > 1200:
                row["text"] = str(row["text"])[:1200]
                row["sample_truncated"] = True
            samples.append(row)
        return samples

    def _synthesize(
        self,
        task: str,
        action: Mapping[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        del task
        try:
            tool, raw = self._call_json(
                self.synthesizer_llm,
                system_prompt=SYNTHESIZER_PROMPT,
                user_prompt=json.dumps(
                    {
                        "tool_specification": action,
                        "metadata_profile": self.profile,
                        "bounded_source_samples": self._synthesis_samples(),
                        "recent_execution_feedback": (
                            self.feedback_history[-2:]
                        ),
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                validator=validate_synthesized_tool,
                max_tokens=2200,
            )
        except Exception as exc:
            tool = {
                "name": "synthesis_generation_failed",
                "code": None,
                "output_description": action.get("required_output", ""),
            }
            return tool, {
                "status": "FAILURE",
                "tool": "synthesized",
                "tool_name": tool["name"],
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
                "diagnostics": {
                    "output_description": tool["output_description"],
                    "stage": "generation_validation",
                },
            }
        started = time.monotonic()
        try:
            result = generated.execute_generated_expression(
                code=tool["code"],
                inputs={"source": self.tools.rows},
            )
            feedback = {
                "status": "SUCCESS",
                "tool": "synthesized",
                "tool_name": tool["name"],
                "content": result,
                "results": result,
                "record_count": len(result),
                "returned_count": len(result),
                "total_matches": len(result),
                "truncated": False,
                "source_record_ids": fixed._source_record_ids(result),
                "fields_returned": sorted({
                    str(key)
                    for item in result
                    if isinstance(item, Mapping)
                    for key in item
                }),
                "diagnostics": {
                    "output_description": tool["output_description"],
                },
                "error_msg": None,
            }
        except Exception as exc:
            feedback = {
                "status": "FAILURE",
                "tool": "synthesized",
                "tool_name": tool["name"],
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
                "diagnostics": {
                    "output_description": tool["output_description"],
                },
            }
        feedback["elapsed_ms"] = round(
            (time.monotonic() - started) * 1000, 3
        )
        return tool, {"raw_synthesizer_output": raw, **feedback}

    def _answer(self, task: str) -> str:
        return self.execution_llm.complete(
            system_prompt=EXECUTOR_PROMPT,
            user_prompt=json.dumps(
                {
                    "task": task,
                    "accepted_evidence": self._bounded_evidence(),
                },
                ensure_ascii=False,
                indent=2,
            ),
            temperature=0.0,
            max_tokens=800,
        ).strip()

    def run(self, task: str) -> fixed.base.AgentOutput:
        self.reset_task_state()
        available_tools = set(self.profile["available_tools"])

        for round_index in range(self.max_router_rounds):
            router_input = self._router_input(task, round_index)
            action, raw_action = self._call_json(
                self.router_llm,
                system_prompt=ROUTER_PROMPT,
                user_prompt=router_input,
                validator=lambda value: validate_router_action(
                    value, available_tools=available_tools
                ),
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
                return fixed.base.AgentOutput(
                    answer=self._answer(task),
                    working_memory={
                        "metadata_profile": self.profile,
                        "accepted_evidence_count": len(self.evidence),
                        "termination": "router_accept",
                    },
                    trace=self.trace,
                )

            synthesized_tool = None
            if action["action"] == ACTION_CALL_FIXED:
                feedback = self.tools.execute(
                    str(action["tool"]), action["arguments"]
                )
                result_kind = "access"
            else:
                synthesized_tool, feedback = self._synthesize(task, action)
                trace_item["synthesized_tool"] = synthesized_tool
                result_kind = "synthesize"

            added = 0
            if feedback["status"] == "SUCCESS":
                added = self._retain(
                    feedback.get("content", []),
                    origin=(
                        str(action.get("tool"))
                        if action["action"] == ACTION_CALL_FIXED
                        else str(
                            (synthesized_tool or {}).get(
                                "name", "synthesized"
                            )
                        )
                    ),
                )
            feedback["new_evidence_count"] = added
            temporary = fixed.base.TemporaryResult(
                id=fixed.base.new_id("result"),
                kind=result_kind,
                content=feedback,
            )
            trace_item["results"].append(
                dataclasses.asdict(temporary)
            )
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
        return fixed.base.AgentOutput(
            answer=self._answer(task),
            working_memory={
                "metadata_profile": self.profile,
                "accepted_evidence_count": len(self.evidence),
                "termination": "max_router_rounds",
            },
            trace=self.trace,
        )


def compact_trace(trace: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Human-readable action/result summary shared by benchmark adapters."""
    summary = []
    for item in trace:
        action = item.get("action", {})
        if not isinstance(action, Mapping):
            action = {}
        results = item.get("results", [])
        content = (
            results[0].get("content", {})
            if (
                isinstance(results, list)
                and results
                and isinstance(results[0], Mapping)
            )
            else {}
        )
        if not isinstance(content, Mapping):
            content = {}
        summary.append({
            "round": item.get("round"),
            "action": action.get("action"),
            "tool": action.get("tool"),
            "evidence_goal": action.get("evidence_goal"),
            "status": content.get("status"),
            "returned_count": content.get("returned_count"),
            "total_matches": content.get("total_matches"),
            "truncated": content.get("truncated"),
            "new_evidence_count": content.get("new_evidence_count"),
            "error_msg": content.get("error_msg"),
            "accepted_evidence_count": item.get(
                "accepted_evidence_count"
            ),
        })
    return summary


AgentOutput = fixed.AgentOutput
ChatModel = fixed.ChatModel
ContextRecord = fixed.ContextRecord
OpenAICompatibleChatModel = fixed.OpenAICompatibleChatModel
OpenAICompatibleEmbeddingModel = fixed.OpenAICompatibleEmbeddingModel
TemporaryResult = fixed.TemporaryResult
