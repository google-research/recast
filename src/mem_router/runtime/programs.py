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

"""Mode-free evidence planning with a safe, executable context program.

The router states what evidence is needed and describes the operations to
prepare it.  A separate compiler LLM translates those short natural-language
operations into a validated, read-only program.  Python implements the fixed
operator semantics; the compiler never generates or executes Python code.
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any, Optional

import mem_router.runtime.foundation as base
from mem_router.runtime.search import Retriever as SearchRetriever


ROUTER_PROMPT = """
You prepare evidence for another model. Do not answer the task.
Your operations may only retrieve or transform information from the supplied
source. Do not ask the context program to classify the task input, infer the
final answer, or perform work that belongs to the execution model.
Deterministic source transformations such as filtering, linking, grouping,
aggregation, and comparison are allowed when they prepare required evidence.

Return JSON only:
{
  "evidence_specification": {
    "needed_evidence": ["short natural-language requirement"],
    "operations": ["operation to execute in this round"],
    "completion_condition": "when the evidence is sufficient"
  },
  "complete": false
}

Describe the shortest useful sequence of operations supported by the source
schema. Operations may retrieve, filter, link, group, aggregate, compare,
select, or compress information. Do not choose a named routing mode.
Each operation must state its evidence target and relevant criteria. For
example, write "retrieve profile records similar to the current review", not
merely "search" or "select".
Needed evidence must describe useful source information, not restate the
answer requested by the task. The execution model—not you or the compiler—will
apply the prepared evidence to the task input.
When an available deterministic transformation would materially reduce the
evidence needed downstream, include it in the operations instead of emitting
many raw records. The program may produce computed evidence, but not a
natural-language final answer.

Set complete to true only when the accumulated evidence already satisfies the
completion condition. When complete is true, operations must be empty because
the execution model will be called. When complete is false, provide at least
one operation. On later rounds, request only work that remains necessary.
The source may not contain an exact match for every need. If a targeted
operation adds no evidence, do not repeat equivalent searches indefinitely;
either request genuinely different evidence or complete with the best
available evidence so the execution model can make the final inference.
Do not seek exhaustive or perfect support. Complete once a compact evidence
set gives the execution model useful source-grounded information; you do not
need to determine the final answer yourself.
""".strip()


COMPILER_PROMPT = """
Translate the requested evidence operations into a safe read-only program.
Do not answer the task and do not generate Python.

Return JSON only:
{
  "steps": [
    {"id":"s1","op":"search","query":"...","method":"exact|semantic|hybrid","top_k":4}
  ],
  "emit": ["s1"]
}

Available operations:
- search: query, method, top_k
- filter: input, conditions [{field, operator, value}]
- link: left, right, left_field, right_field, how ("inner" or "left")
- group: input, by (a field path or list of field paths)
- aggregate: input, function ("count|sum|min|max|avg"), optional field
- compare: input and method ("argmax|argmin"), optional field; or left,
  right, and method ("eq|ne|gt|gte|lt|lte")
- select: input, optional fields, order_by, descending, and limit
- compress: input and a short instruction

Inputs reference "source", "evidence", or an earlier step id. Field paths use
dot notation, such as metadata.status or left.metadata.quantity. "source" is
the complete read-only record collection. "evidence" is evidence retained from
earlier rounds. Emit only the final results that should be retained for the
execution model. A compress result replaces earlier accumulated evidence.
Use only operations and fields supported by the supplied source schema.
Compile the requested operations faithfully. Do not add task solving,
classification, or inference. Compression may shorten supported evidence but
must not create a label, answer, or new conclusion.
""".strip()


COMPRESS_PROMPT = """
Compress the supplied material for the stated evidence need. Preserve facts,
uncertainty, values needed for later computation, and source record IDs.
Return JSON only:
{"summary":"concise evidence summary","source_record_ids":["..."]}
""".strip()


EXECUTION_PROMPT = """
Answer the task using the prepared evidence as the only external context.
Return only the concise final answer, without explanation. If the prepared
evidence is insufficient, return exactly: I don't know
""".strip()


REPAIR_PROMPT = """
Your JSON was invalid.
Error: {error}
Return corrected JSON only.
Previous output:
{output}
""".strip()


ALLOWED_OPERATIONS = {
    "search",
    "filter",
    "link",
    "group",
    "aggregate",
    "compare",
    "select",
    "compress",
}
SEARCH_METHODS = {"exact", "semantic", "hybrid"}
FILTER_OPERATORS = {
    "eq",
    "ne",
    "contains",
    "in",
    "gt",
    "gte",
    "lt",
    "lte",
    "exists",
}
AGGREGATIONS = {"count", "sum", "min", "max", "avg"}
COMPARISONS = {"argmax", "argmin", "eq", "ne", "gt", "gte", "lt", "lte"}
ROOT_INPUTS = {"source", "evidence"}


def _json_object(text: str) -> dict[str, Any]:
    value = base.extract_json(text)
    if not isinstance(value, Mapping):
        raise ValueError("Expected one JSON object.")
    return dict(value)


def validate_evidence_plan(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("Router output must be an object.")
    specification = value.get("evidence_specification")
    if not isinstance(specification, Mapping):
        raise ValueError("evidence_specification must be an object.")

    needed = specification.get("needed_evidence")
    operations = specification.get("operations")
    completion = specification.get("completion_condition")
    complete = value.get("complete")

    if not isinstance(needed, list) or not needed:
        raise ValueError("needed_evidence must be a non-empty list.")
    if not all(isinstance(item, str) and item.strip() for item in needed):
        raise ValueError("needed_evidence items must be non-empty strings.")
    if not isinstance(operations, list):
        raise ValueError("operations must be a list.")
    if not all(
        isinstance(item, str) and item.strip() for item in operations
    ):
        raise ValueError("operations items must be non-empty strings.")
    bare_operations = [
        item
        for item in operations
        if item.strip().casefold() in ALLOWED_OPERATIONS
    ]
    if bare_operations:
        raise ValueError(
            "Each operation must state its target and criteria; bare "
            f"operator names are insufficient: {bare_operations}"
        )
    if not isinstance(completion, str) or not completion.strip():
        raise ValueError("completion_condition must be a non-empty string.")
    if not isinstance(complete, bool):
        raise ValueError("complete must be a boolean.")
    if complete and operations:
        raise ValueError("operations must be empty when complete is true.")
    if not complete and not operations:
        raise ValueError("operations cannot be empty when complete is false.")

    return {
        "evidence_specification": {
            "needed_evidence": [item.strip() for item in needed],
            "operations": [item.strip() for item in operations],
            "completion_condition": completion.strip(),
        },
        "complete": complete,
    }


def _require_text(step: Mapping[str, Any], name: str) -> str:
    value = step.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    return value.strip()


def _require_reference(
    step: Mapping[str, Any],
    name: str,
    available: set[str],
) -> str:
    reference = _require_text(step, name)
    if reference not in available:
        raise ValueError(f"{name} references unavailable input: {reference}")
    return reference


def validate_context_program(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("Context program must be an object.")
    steps = value.get("steps")
    emit = value.get("emit")
    if not isinstance(steps, list) or not steps:
        raise ValueError("steps must be a non-empty list.")
    if not isinstance(emit, list) or not emit:
        raise ValueError("emit must be a non-empty list of step IDs.")

    available = set(ROOT_INPUTS)
    normalized_steps: list[dict[str, Any]] = []
    for raw in steps:
        if not isinstance(raw, Mapping):
            raise ValueError("Each program step must be an object.")
        step_id = _require_text(raw, "id")
        operation = _require_text(raw, "op").lower()
        if step_id in available:
            raise ValueError(f"Duplicate or reserved step id: {step_id}")
        if operation not in ALLOWED_OPERATIONS:
            raise ValueError(f"Unsupported operation: {operation}")

        step: dict[str, Any] = {"id": step_id, "op": operation}
        if operation == "search":
            step["query"] = _require_text(raw, "query")
            method = _require_text(raw, "method").lower()
            top_k = raw.get("top_k")
            if method not in SEARCH_METHODS:
                raise ValueError(f"Unsupported search method: {method}")
            if (
                isinstance(top_k, bool)
                or not isinstance(top_k, int)
                or top_k < 1
            ):
                raise ValueError("search top_k must be a positive integer.")
            step.update({"method": method, "top_k": top_k})

        elif operation == "filter":
            step["input"] = _require_reference(raw, "input", available)
            conditions = raw.get("conditions")
            if not isinstance(conditions, list) or not conditions:
                raise ValueError("filter conditions must be a non-empty list.")
            normalized_conditions = []
            for condition in conditions:
                if not isinstance(condition, Mapping):
                    raise ValueError("Each filter condition must be an object.")
                field = _require_text(condition, "field")
                operator = _require_text(condition, "operator").lower()
                if operator not in FILTER_OPERATORS:
                    raise ValueError(
                        f"Unsupported filter operator: {operator}"
                    )
                if operator != "exists" and "value" not in condition:
                    raise ValueError(
                        f"Filter operator {operator} requires value."
                    )
                normalized_conditions.append({
                    "field": field,
                    "operator": operator,
                    **(
                        {"value": condition.get("value")}
                        if operator != "exists"
                        else {}
                    ),
                })
            step["conditions"] = normalized_conditions

        elif operation == "link":
            step["left"] = _require_reference(raw, "left", available)
            step["right"] = _require_reference(raw, "right", available)
            step["left_field"] = _require_text(raw, "left_field")
            step["right_field"] = _require_text(raw, "right_field")
            how = str(raw.get("how", "inner")).strip().lower()
            if how not in {"inner", "left"}:
                raise ValueError("link how must be inner or left.")
            step["how"] = how

        elif operation == "group":
            step["input"] = _require_reference(raw, "input", available)
            by = raw.get("by")
            if isinstance(by, str) and by.strip():
                step["by"] = by.strip()
            elif (
                isinstance(by, list)
                and by
                and all(isinstance(item, str) and item.strip() for item in by)
            ):
                step["by"] = [item.strip() for item in by]
            else:
                raise ValueError("group by must be a field or field list.")

        elif operation == "aggregate":
            step["input"] = _require_reference(raw, "input", available)
            function = _require_text(raw, "function").lower()
            if function not in AGGREGATIONS:
                raise ValueError(f"Unsupported aggregation: {function}")
            field = raw.get("field")
            if function != "count":
                if not isinstance(field, str) or not field.strip():
                    raise ValueError(
                        f"{function} aggregation requires a field."
                    )
                step["field"] = field.strip()
            elif isinstance(field, str) and field.strip():
                step["field"] = field.strip()
            step["function"] = function

        elif operation == "compare":
            method = _require_text(raw, "method").lower()
            if method not in COMPARISONS:
                raise ValueError(f"Unsupported comparison: {method}")
            step["method"] = method
            field = raw.get("field")
            if isinstance(field, str) and field.strip():
                step["field"] = field.strip()
            if method in {"argmax", "argmin"}:
                step["input"] = _require_reference(
                    raw, "input", available
                )
            else:
                step["left"] = _require_reference(raw, "left", available)
                step["right"] = _require_reference(
                    raw, "right", available
                )

        elif operation == "select":
            step["input"] = _require_reference(raw, "input", available)
            fields = raw.get("fields")
            if fields is not None:
                if not (
                    isinstance(fields, list)
                    and fields
                    and all(
                        isinstance(item, str) and item.strip()
                        for item in fields
                    )
                ):
                    raise ValueError(
                        "select fields must be a non-empty string list."
                    )
                step["fields"] = [item.strip() for item in fields]
            order_by = raw.get("order_by")
            if isinstance(order_by, str) and order_by.strip():
                step["order_by"] = order_by.strip()
            descending = raw.get("descending")
            if descending is not None:
                if not isinstance(descending, bool):
                    raise ValueError("select descending must be boolean.")
                step["descending"] = descending
            limit = raw.get("limit")
            if limit is not None:
                if (
                    isinstance(limit, bool)
                    or not isinstance(limit, int)
                    or limit < 1
                ):
                    raise ValueError("select limit must be positive.")
                step["limit"] = limit

        elif operation == "compress":
            step["input"] = _require_reference(raw, "input", available)
            step["instruction"] = _require_text(raw, "instruction")

        normalized_steps.append(step)
        available.add(step_id)

    normalized_emit = []
    for item in emit:
        if not isinstance(item, str) or item not in available - ROOT_INPUTS:
            raise ValueError(f"emit references unavailable step: {item}")
        if item not in normalized_emit:
            normalized_emit.append(item)
    return {"steps": normalized_steps, "emit": normalized_emit}


class Retriever(SearchRetriever):
    """Searchable records plus an optional deterministic structural schema."""

    def __init__(
        self,
        records: Sequence[base.ContextRecord],
        *,
        source_description: Optional[str] = None,
        source_schema: Optional[Mapping[str, Any]] = None,
        embedding_model: Optional[base.EmbeddingModel] = None,
    ) -> None:
        super().__init__(
            records,
            source_description=source_description,
            embedding_model=embedding_model,
        )
        self.source_schema = dict(source_schema or {})

    def search(self, **kwargs: Any) -> list[dict[str, Any]]:
        """Do not present zero-relevance rows as retrieved evidence."""
        return [
            row
            for row in super().search(**kwargs)
            if float(row.get("score", 0.0)) > 0.0
        ]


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


def _field_value(value: Any, path: str) -> Any:
    current = value
    for part in path.split("."):
        if isinstance(current, Mapping) and part in current:
            current = current[part]
        elif isinstance(current, Sequence) and not isinstance(
            current, (str, bytes)
        ):
            try:
                current = current[int(part)]
            except (ValueError, IndexError):
                return None
        else:
            return None
    return current


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, str):
        cleaned = value.strip().replace(",", "").replace("%", "")
        try:
            number = float(cleaned)
            return number if math.isfinite(number) else None
        except ValueError:
            return None
    return None


def _ordered_pair(left: Any, right: Any) -> tuple[Any, Any]:
    left_number = _number(left)
    right_number = _number(right)
    if left_number is not None and right_number is not None:
        return left_number, right_number
    return str(left).casefold(), str(right).casefold()


def _relation(left: Any, operator: str, right: Any) -> bool:
    if operator == "exists":
        return left is not None
    if operator == "contains":
        if isinstance(left, str):
            return str(right).casefold() in left.casefold()
        if isinstance(left, Sequence):
            return right in left
        return False
    if operator == "in":
        return isinstance(right, Sequence) and not isinstance(
            right, (str, bytes)
        ) and left in right
    if operator == "eq":
        return _ordered_pair(left, right)[0] == _ordered_pair(left, right)[1]
    if operator == "ne":
        return _ordered_pair(left, right)[0] != _ordered_pair(left, right)[1]
    comparable_left, comparable_right = _ordered_pair(left, right)
    if operator == "gt":
        return comparable_left > comparable_right
    if operator == "gte":
        return comparable_left >= comparable_right
    if operator == "lt":
        return comparable_left < comparable_right
    if operator == "lte":
        return comparable_left <= comparable_right
    raise ValueError(f"Unsupported relation: {operator}")


def _as_rows(value: Any, operation: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{operation} requires a list input.")
    return value


def _source_record_ids(value: Any) -> list[str]:
    found: list[str] = []

    def visit(item: Any) -> None:
        if isinstance(item, Mapping):
            record_id = item.get("record_id")
            if isinstance(record_id, str) and record_id and record_id not in found:
                found.append(record_id)
            source_ids = item.get("source_record_ids")
            if isinstance(source_ids, list):
                for source_id in source_ids:
                    text = str(source_id)
                    if text and text not in found:
                        found.append(text)
            for nested in item.values():
                visit(nested)
        elif isinstance(item, list):
            for nested in item:
                visit(nested)

    visit(value)
    return found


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
        self._evidence_fingerprints: set[str] = set()
        self.latest_feedback: dict[str, Any] = {}

    def reset_task_state(self) -> None:
        self.trace = []
        self.evidence_specification = None
        self.evidence = []
        self._evidence_ids = set()
        self._evidence_fingerprints = set()
        self.latest_feedback = {}

    def _source_schema(self) -> dict[str, Any]:
        observed_types: dict[str, set[str]] = {
            "record_id": {"string"},
            "text": {"string"},
        }
        for record in self.retriever.records[:100]:
            for key, value in record.metadata.items():
                observed_types.setdefault(
                    f"metadata.{key}", set()
                ).add(_value_type(value))
            try:
                content = json.loads(record.text)
            except (json.JSONDecodeError, TypeError):
                content = None
            if isinstance(content, Mapping):
                for key, value in content.items():
                    observed_types.setdefault(
                        f"content.{key}", set()
                    ).add(_value_type(value))

        supplied = dict(self.retriever.source_schema)
        supplied_fields = supplied.get("fields")
        fields = {
            key: sorted(values)
            for key, values in observed_types.items()
        }
        if isinstance(supplied_fields, Mapping):
            fields.update({
                str(key): value for key, value in supplied_fields.items()
            })

        description = supplied.get(
            "description", self.retriever.source_description
        )
        warnings = list(supplied.get("warnings", []))
        if not description:
            warnings.append(
                "No semantic source description was provided; only record "
                "structure and field names are known."
            )

        schema = {
            "representation": supplied.get("representation", "records"),
            "description": description,
            "record_count": len(self.retriever.records),
            "fields": fields,
            "relationships": supplied.get("relationships", []),
            "capabilities": supplied.get(
                "capabilities", sorted(ALLOWED_OPERATIONS)
            ),
            "warnings": warnings,
        }
        return schema

    def _router_input(self, task: str, round_index: int) -> str:
        return json.dumps(
            {
                "task": task,
                "round": round_index,
                "source_schema": self._source_schema(),
                "current_evidence_specification": (
                    self.evidence_specification
                ),
                "accumulated_evidence": self.evidence,
                "latest_feedback": self.latest_feedback,
            },
            ensure_ascii=False,
            indent=2,
        )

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

    def _compile_program(
        self,
        operations: Sequence[str],
    ) -> tuple[dict[str, Any], str]:
        source_schema = self._source_schema()
        capabilities = {
            str(item)
            for item in source_schema.get("capabilities", [])
        }

        def validate_for_source(value: Any) -> dict[str, Any]:
            program = validate_context_program(value)
            unsupported = sorted({
                step["op"]
                for step in program["steps"]
                if step["op"] not in capabilities
            })
            if unsupported:
                raise ValueError(
                    "Program uses operations absent from the source "
                    f"capabilities: {unsupported}"
                )
            return program

        return self._call_json(
            self.compiler_llm,
            system_prompt=COMPILER_PROMPT,
            user_prompt=json.dumps(
                {
                    "evidence_specification": self.evidence_specification,
                    "requested_operations": list(operations),
                    "source_schema": source_schema,
                },
                ensure_ascii=False,
                indent=2,
            ),
            validator=validate_for_source,
            max_tokens=1800,
        )

    def _source_rows(self) -> list[dict[str, Any]]:
        rows = []
        for record in self.retriever.records:
            row = {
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

    def _search(self, step: Mapping[str, Any]) -> list[dict[str, Any]]:
        rows = self.retriever.search(
            query=step["query"],
            mode=step["method"],
            top_k=step["top_k"],
        )
        source_by_id = {
            row["record_id"]: row for row in self._source_rows()
        }
        return [
            {
                **row,
                **{
                    key: value
                    for key, value in source_by_id.get(
                        str(row["record_id"]), {}
                    ).items()
                    if key not in {"record_id", "text"}
                },
            }
            for row in rows
        ]

    @staticmethod
    def _filter(
        value: Any,
        conditions: Sequence[Mapping[str, Any]],
    ) -> list[Any]:
        rows = _as_rows(value, "filter")
        return [
            row
            for row in rows
            if all(
                _relation(
                    _field_value(row, condition["field"]),
                    condition["operator"],
                    condition.get("value"),
                )
                for condition in conditions
            )
        ]

    @staticmethod
    def _link(
        left: Any,
        right: Any,
        *,
        left_field: str,
        right_field: str,
        how: str,
    ) -> list[dict[str, Any]]:
        left_rows = _as_rows(left, "link")
        right_rows = _as_rows(right, "link")
        index: dict[Any, list[Any]] = {}
        for row in right_rows:
            key = _field_value(row, right_field)
            normalized = (
                key.casefold() if isinstance(key, str) else key
            )
            index.setdefault(normalized, []).append(row)

        output = []
        for row in left_rows:
            key = _field_value(row, left_field)
            normalized = (
                key.casefold() if isinstance(key, str) else key
            )
            matches = index.get(normalized, [])
            if matches:
                output.extend(
                    {"left": row, "right": match}
                    for match in matches
                )
            elif how == "left":
                output.append({"left": row, "right": None})
        return output

    @staticmethod
    def _group(value: Any, by: Any) -> list[dict[str, Any]]:
        rows = _as_rows(value, "group")
        fields = [by] if isinstance(by, str) else list(by)
        grouped: dict[str, dict[str, Any]] = {}
        for row in rows:
            values = [_field_value(row, field) for field in fields]
            key: Any = values[0] if len(values) == 1 else values
            encoded = json.dumps(key, ensure_ascii=False, sort_keys=True)
            grouped.setdefault(encoded, {"key": key, "items": []})[
                "items"
            ].append(row)
        return list(grouped.values())

    @staticmethod
    def _aggregate(
        value: Any,
        function: str,
        field: Optional[str],
    ) -> list[dict[str, Any]]:
        rows = _as_rows(value, "aggregate")
        groups = (
            rows
            if all(
                isinstance(row, Mapping)
                and isinstance(row.get("items"), list)
                and "key" in row
                for row in rows
            )
            else [{"key": None, "items": rows}]
        )
        output = []
        for group in groups:
            items = group["items"]
            if function == "count":
                if field:
                    aggregate_value: Any = sum(
                        _field_value(item, field) is not None
                        for item in items
                    )
                else:
                    aggregate_value = len(items)
            else:
                numbers = [
                    number
                    for item in items
                    if (number := _number(_field_value(item, field or "")))
                    is not None
                ]
                if not numbers:
                    aggregate_value = None
                elif function == "sum":
                    aggregate_value = sum(numbers)
                elif function == "min":
                    aggregate_value = min(numbers)
                elif function == "max":
                    aggregate_value = max(numbers)
                else:
                    aggregate_value = sum(numbers) / len(numbers)
            output.append({
                "key": group["key"],
                "value": aggregate_value,
                "source_record_ids": _source_record_ids(items),
            })
        return output

    @staticmethod
    def _compare(
        *,
        method: str,
        field: Optional[str],
        input_value: Any = None,
        left: Any = None,
        right: Any = None,
    ) -> Any:
        if method in {"argmax", "argmin"}:
            rows = _as_rows(input_value, "compare")
            if not rows:
                return []
            value_field = field or "value"
            valid = [
                row
                for row in rows
                if _field_value(row, value_field) is not None
            ]
            if not valid:
                return []
            values = [
                _ordered_pair(_field_value(row, value_field), 0)[0]
                for row in valid
            ]
            target = max(values) if method == "argmax" else min(values)
            return [
                row
                for row, comparable in zip(valid, values)
                if comparable == target
            ]

        def scalar(value: Any) -> Any:
            if (
                isinstance(value, list)
                and len(value) == 1
            ):
                value = value[0]
            return _field_value(value, field) if field else value

        left_value = scalar(left)
        right_value = scalar(right)
        return {
            "left": left_value,
            "right": right_value,
            "relation": method,
            "result": _relation(left_value, method, right_value),
            "source_record_ids": _source_record_ids([left, right]),
        }

    @staticmethod
    def _select(value: Any, step: Mapping[str, Any]) -> list[Any]:
        rows = list(_as_rows(value, "select"))
        order_by = step.get("order_by")
        if order_by:
            rows.sort(
                key=lambda row: (
                    _field_value(row, order_by) is None,
                    _ordered_pair(_field_value(row, order_by), 0)[0],
                ),
                reverse=bool(step.get("descending", False)),
            )
        if "limit" in step:
            rows = rows[: step["limit"]]
        fields = step.get("fields")
        if not fields:
            return rows
        return [
            {
                **{
                    field: _field_value(row, field)
                    for field in fields
                },
                "source_record_ids": _source_record_ids(row),
            }
            for row in rows
        ]

    def _compress(self, value: Any, instruction: str) -> dict[str, Any]:
        def validator(candidate: Any) -> dict[str, Any]:
            if not isinstance(candidate, Mapping):
                raise ValueError("Compression output must be an object.")
            summary = candidate.get("summary")
            if not isinstance(summary, str) or not summary.strip():
                raise ValueError("Compression summary must be non-empty.")
            source_ids = candidate.get("source_record_ids", [])
            if not isinstance(source_ids, list):
                raise ValueError("source_record_ids must be a list.")
            normalized_ids = [
                str(item) for item in source_ids if str(item).strip()
            ]
            return {
                "summary": summary.strip(),
                "source_record_ids": (
                    normalized_ids or _source_record_ids(value)
                ),
            }

        compressed, _ = self._call_json(
            self.abstraction_llm,
            system_prompt=COMPRESS_PROMPT,
            user_prompt=json.dumps(
                {
                    "evidence_specification": (
                        self.evidence_specification
                    ),
                    "instruction": instruction,
                    "material": value,
                },
                ensure_ascii=False,
                indent=2,
            ),
            validator=validator,
            max_tokens=1000,
        )
        return compressed

    def _execute_program(
        self,
        program: Mapping[str, Any],
    ) -> tuple[dict[str, Any], bool]:
        values: dict[str, Any] = {
            "source": self._source_rows(),
            "evidence": list(self.evidence),
        }
        replace_evidence = False
        summaries = []

        for step in program["steps"]:
            operation = step["op"]
            if operation == "search":
                result = self._search(step)
            elif operation == "filter":
                result = self._filter(
                    values[step["input"]], step["conditions"]
                )
            elif operation == "link":
                result = self._link(
                    values[step["left"]],
                    values[step["right"]],
                    left_field=step["left_field"],
                    right_field=step["right_field"],
                    how=step["how"],
                )
            elif operation == "group":
                result = self._group(
                    values[step["input"]], step["by"]
                )
            elif operation == "aggregate":
                result = self._aggregate(
                    values[step["input"]],
                    step["function"],
                    step.get("field"),
                )
            elif operation == "compare":
                result = self._compare(
                    method=step["method"],
                    field=step.get("field"),
                    input_value=values.get(step.get("input", "")),
                    left=values.get(step.get("left", "")),
                    right=values.get(step.get("right", "")),
                )
            elif operation == "select":
                result = self._select(values[step["input"]], step)
            elif operation == "compress":
                result = self._compress(
                    values[step["input"]], step["instruction"]
                )
                if step["id"] in program["emit"]:
                    replace_evidence = True
            else:  # validated above
                raise RuntimeError(f"Unsupported operation: {operation}")

            values[step["id"]] = result
            size = len(result) if isinstance(result, list) else 1
            summaries.append({
                "id": step["id"],
                "op": operation,
                "output_size": size,
                "preview": result[:2] if isinstance(result, list) else result,
            })

        emitted = {
            step_id: values[step_id] for step_id in program["emit"]
        }
        return {
            "step_summaries": summaries,
            "emitted": emitted,
        }, replace_evidence

    def _retain_emitted(
        self,
        emitted: Mapping[str, Any],
        *,
        replace: bool,
    ) -> int:
        if replace:
            self.evidence = []
            self._evidence_ids = set()
            self._evidence_fingerprints = set()

        added = 0
        for step_id, value in emitted.items():
            items = value if isinstance(value, list) else [value]
            for index, item in enumerate(items):
                source_ids = _source_record_ids(item)
                if isinstance(item, Mapping) and isinstance(
                    item.get("summary"), str
                ):
                    text = item["summary"]
                    evidence_id = base.new_id("compressed")
                elif isinstance(item, Mapping) and isinstance(
                    item.get("text"), str
                ):
                    text = item["text"]
                    evidence_id = str(
                        item.get("record_id")
                        or base.new_id("evidence")
                    )
                else:
                    text = json.dumps(
                        item, ensure_ascii=False, sort_keys=True
                    )
                    evidence_id = base.new_id("evidence")
                fingerprint = (
                    f"record:{evidence_id}"
                    if isinstance(item, Mapping)
                    and isinstance(item.get("text"), str)
                    and item.get("record_id")
                    else "value:"
                    + json.dumps(
                        item,
                        ensure_ascii=False,
                        sort_keys=True,
                        default=str,
                    )
                )
                if (
                    evidence_id in self._evidence_ids
                    or fingerprint in self._evidence_fingerprints
                ):
                    continue
                self._evidence_ids.add(evidence_id)
                self._evidence_fingerprints.add(fingerprint)
                self.evidence.append({
                    "record_id": evidence_id,
                    "text": text,
                    "origin": step_id,
                    "source_record_ids": source_ids,
                    "emitted_index": index,
                })
                added += 1
        return added

    def _answer(self, task: str) -> str:
        return self.execution_llm.complete(
            system_prompt=EXECUTION_PROMPT,
            user_prompt=json.dumps(
                {
                    "task": task,
                    "evidence_specification": (
                        self.evidence_specification
                    ),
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
                validator=validate_evidence_plan,
                max_tokens=1200,
            )
            self.evidence_specification = router_output[
                "evidence_specification"
            ]
            operations = self.evidence_specification["operations"]
            round_trace: dict[str, Any] = {
                "round": round_index,
                "router_input": json.loads(router_input),
                "router_output": raw_router_output,
                "evidence_specification": self.evidence_specification,
                "complete": router_output["complete"],
                "requested_operations": operations,
                "program": {"operations": []},
                "results": [],
            }

            if router_output["complete"]:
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

            try:
                program, raw_program = self._compile_program(operations)
                round_trace["program"] = {
                    "operations": program["steps"],
                    "emit": program["emit"],
                    "raw_compiler_output": raw_program,
                }
                execution, replace = self._execute_program(program)
                added = self._retain_emitted(
                    execution["emitted"], replace=replace
                )
                content = {
                    "status": "ok",
                    "step_summaries": execution["step_summaries"],
                    "emitted_step_ids": program["emit"],
                    "new_evidence_count": added,
                    "replaced_evidence": replace,
                    "source_record_ids": _source_record_ids(
                        execution["emitted"]
                    ),
                }
            except Exception as exc:
                content = {
                    "status": "execution_error",
                    "error": str(exc),
                    "new_evidence_count": 0,
                }

            result = base.TemporaryResult(
                id=base.new_id("result"),
                kind="program",
                content=content,
            )
            round_trace["results"].append(dataclasses.asdict(result))
            self.latest_feedback = content
            self.trace.append(round_trace)

        raise RuntimeError(
            f"Router did not complete within {self.max_router_rounds} rounds."
        )


AgentOutput = base.AgentOutput
ChatModel = base.ChatModel
ContextRecord = base.ContextRecord
OpenAICompatibleChatModel = base.OpenAICompatibleChatModel
OpenAICompatibleEmbeddingModel = base.OpenAICompatibleEmbeddingModel
TemporaryResult = base.TemporaryResult
