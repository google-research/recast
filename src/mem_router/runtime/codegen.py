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

"""Evidence planning with fixed operators and a generated-code escape hatch.

This experimental router keeps the RL-facing plan short and natural-language.
The compiler must implement that plan faithfully with either the existing safe
operators or a restricted Python expression when no fixed operator is enough.
Generated expressions run in an isolated subprocess and must return
source-grounded evidence.

The earlier ``mem_router.runtime.programs.py`` remains unchanged.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import textwrap
from collections.abc import Mapping, Sequence
from typing import Any, Optional

import mem_router.runtime.programs as fixed


OPERATOR_DESCRIPTIONS = """
Built-in operations:
- search: Rank source records by relevance to a query. It accepts any record
  with text and returns matching records; it does not filter by structured
  conditions or compute an answer.
- filter: Keep rows satisfying all explicit field conditions (logical AND).
  It can use text,
  metadata.*, content.*, or fields produced by earlier steps; it does not infer
  fields that are absent. Alternative conditions require separate filter steps
  or a generated predicate.
- link: Equijoin two row collections using an explicit field from each side.
  It returns rows shaped as {"left": ..., "right": ...}.
- group: Partition rows by one or more explicit field values. It returns
  [{"key": ..., "items": [...]}].
- aggregate: Compute count, sum, minimum, maximum, or average over rows or
  groups. It returns [{"key": ..., "value": ...}].
- compare: Compare two values, or retain the rows with the minimum/maximum
  value. It does not retrieve new evidence.
- select: Project fields, sort rows, and/or limit an existing collection. It
  does not search the source.
- compress: Use an LLM to shorten existing evidence while preserving source
  IDs. It must not introduce unsupported facts or answer the task.

You may request a different operation when these are insufficient. State
exactly what it should compute from which input and what evidence it should
produce. The compiler may implement that operation as restricted generated
code.
""".strip()


ROUTER_PROMPT = f"""
You are the evidence-program planner for another model. You own the substantive
decisions: what evidence is needed, which operations should run, their order,
their inputs and criteria, and the expected output of each operation. Do not
answer the task.

Return JSON only:
{{
  "evidence_specification": {{
    "needed_evidence": ["short natural-language requirement"],
    "operations": ["operation to execute in this round"],
    "completion_condition": "when the evidence is sufficient"
  }},
  "complete": false
}}

Write the shortest useful operation sequence. Each operation must say:
(1) which source, accumulated evidence, or earlier result it consumes,
(2) the exact retrieval or transformation to perform, and
(3) what result it should produce for the next operation or executor.
Keep retrieval and transformation as separate list items so each item denotes
one atomic operation. Do not combine "retrieve values and calculate a ratio"
into one item.
You may give results short labels, for example:
"From source, retrieve the Canada and total production values as production."
"From production, calculate Canada / total * 100 as percentage_evidence,
preserving the two source IDs."

{OPERATOR_DESCRIPTIONS}

The compiler only translates your requested operations; do not expect it to
invent missing reasoning steps. Operations may prepare computed evidence, but
must not produce the natural-language final answer or task label.
When the answer depends on an exact deterministic transformation—such as
arithmetic, sorting, grouping, joining, counting, comparison, or set
operations—request that transformation and retain its result instead of
leaving the executor to recompute it from several raw records. This is
especially important when no built-in operation expresses the transformation,
because the compiler can then generate a restricted implementation of the
operation you specified.

Set complete to true only when accumulated evidence satisfies the completion
condition. Raw operands do not satisfy a completion condition that requires a
deterministic computed result: that result itself must be present in accumulated
evidence. Do not weaken or silently drop an unresolved evidence requirement or
completion condition from an earlier round. When complete is true, operations
must be empty. Otherwise provide at least one operation. On later rounds request
only missing work. If an operation returned no useful evidence, either change
it materially or complete with the best available evidence; do not repeat
equivalent requests indefinitely.
""".strip()


COMPILER_PROMPT = f"""
You are a mechanical evidence-program compiler. Translate every requested
operation faithfully and in order. Do not decide what evidence is needed, add
new reasoning steps, answer the task, or change the requested computation.

Return JSON only:
{{
  "steps": [
    {{
      "id": "s1",
      "op": "search",
      "query": "...",
      "method": "exact|semantic|hybrid",
      "top_k": 4,
      "implements": [0]
    }}
  ],
  "emit": ["s1"]
}}

``implements`` contains the zero-based requested-operation indices implemented
by that step. Every requested operation must be implemented by at least one
step. Multiple implementation steps may share an index.

{OPERATOR_DESCRIPTIONS}

Exact built-in contracts:
- search: query, method, top_k
- filter: input, conditions [{{field, operator, value}}], where operator is
  eq|ne|contains|in|gt|gte|lt|lte|exists
- link: left, right, left_field, right_field, how (inner|left)
- group: input, by (field path or list of field paths)
- aggregate: input, function (count|sum|min|max|avg), optional field
- compare: input and method (argmax|argmin), optional field; or left, right,
  method (eq|ne|gt|gte|lt|lte), optional field
- select: input, optional fields, order_by, descending, limit
- compress: input, instruction

Inputs reference "source", "evidence", or an earlier step ID. Field paths use
dot notation. Source records always have record_id, text, and metadata.
Parseable JSON-object text is additionally available under content.
Accumulated evidence records have record_id, text, origin, and
source_record_ids. When their text contains serialized JSON, generated code can
recover it with parse_json(field(row, "text")).

If and only if the requested transformation cannot be expressed by the
built-ins, generate:
{{
  "id": "s2",
  "op": "generated",
  "name": "descriptive_operation_name",
  "inputs": ["s1"],
  "code": "[{{\\"value\\": ..., \\"source_record_ids\\": source_ids(inputs[\\"s1\\"])}}]",
  "output_description": "what grounded evidence the expression returns",
  "implements": [1]
}}

Generated code is one restricted Python expression, not statements or a
function. It receives ``inputs``, a dictionary keyed by the declared input
references. It must return a list of JSON objects. Every returned object must
contain a non-empty source_record_ids list drawn only from its inputs.
Available helpers are:
field(value, path), number(value), source_ids(value), parse_json(text),
lower(text), strip(text), split(text, separator), replace(text, old, new),
contains(text, fragment), regex_findall(pattern, text), len, min, max, sum,
sorted, round, abs, enumerate, zip, range, str, int, and float.
Imports, assignments, attribute access, files, network access, and arbitrary
function calls are forbidden. Emit only final evidence needed downstream.

Example: if search result ``s1`` contains separate "payments volume" and
"total transactions" rows and the requested operation says to divide them, a
search step alone cannot implement it. Use separate filters and a generated
step. Do not put the two alternative column names into one filter because filter
conditions are conjunctive:
{{
  "id": "payment",
  "op": "filter",
  "input": "s1",
  "conditions": [
    {{"field": "content.column", "operator": "contains", "value": "payments volume"}}
  ],
  "implements": [1]
}},
{{
  "id": "transactions",
  "op": "filter",
  "input": "s1",
  "conditions": [
    {{"field": "content.column", "operator": "contains", "value": "total transactions"}}
  ],
  "implements": [1]
}},
{{
  "id": "ratio",
  "op": "generated",
  "name": "calculate_ratio",
  "inputs": ["payment", "transactions"],
  "code": "[{{\\"value\\": number(field(inputs[\\"payment\\"][0], \\"content.value\\")) / number(field(inputs[\\"transactions\\"][0], \\"content.value\\")), \\"source_record_ids\\": source_ids([inputs[\\"payment\\"][0], inputs[\\"transactions\\"][0]])}}]",
  "output_description": "the requested ratio with operand provenance",
  "implements": [2]
}}
""".strip()


RUNTIME_REPAIR_PROMPT = """
The validated program failed during execution. Correct only its implementation
while preserving every requested operation and its meaning. Do not change the
evidence plan or add task-solving behavior. Return a complete corrected program
using the original JSON format.
""".strip()


GENERATED_OPERATION = "generated"
FRAMEWORK_OPERATIONS = fixed.ALLOWED_OPERATIONS | {GENERATED_OPERATION}
MAX_GENERATED_INPUT_BYTES = 1_000_000
MAX_GENERATED_OUTPUT_BYTES = 250_000
MAX_GENERATED_ITEMS = 200
GENERATED_TIMEOUT_SECONDS = 4


class ProgramExecutionError(RuntimeError):
    """Runtime failure plus bounded intermediate values for compiler repair."""

    def __init__(self, details: Mapping[str, Any]) -> None:
        self.details = dict(details)
        super().__init__(str(self.details.get("error", "Program failed.")))


_ALLOWED_CALLS = {
    "field",
    "number",
    "source_ids",
    "parse_json",
    "lower",
    "strip",
    "split",
    "replace",
    "contains",
    "regex_findall",
    "len",
    "min",
    "max",
    "sum",
    "sorted",
    "round",
    "abs",
    "enumerate",
    "zip",
    "range",
    "str",
    "int",
    "float",
}

_ALLOWED_AST_NODES = {
    ast.Expression,
    ast.Constant,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.List,
    ast.Tuple,
    ast.Dict,
    ast.Subscript,
    ast.Slice,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.IfExp,
    ast.ListComp,
    ast.DictComp,
    ast.GeneratorExp,
    ast.comprehension,
    ast.Call,
    ast.keyword,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.USub,
    ast.UAdd,
    ast.Not,
    ast.And,
    ast.Or,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
    ast.Is,
    ast.IsNot,
}


def _validate_generated_expression(code: str) -> str:
    if not isinstance(code, str) or not code.strip():
        raise ValueError("generated code must be a non-empty expression.")
    if len(code) > 12_000:
        raise ValueError("generated code exceeds 12,000 characters.")
    try:
        tree = ast.parse(code.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"generated code is not one expression: {exc}") from exc

    stored_names = {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    }
    allowed_names = {"inputs", *list(_ALLOWED_CALLS), *stored_names}
    for node in ast.walk(tree):
        if type(node) not in _ALLOWED_AST_NODES:
            raise ValueError(
                "generated code uses forbidden syntax: "
                f"{type(node).__name__}"
            )
        if isinstance(node, ast.Name) and node.id not in allowed_names:
            raise ValueError(
                f"generated code uses unavailable name: {node.id}"
            )
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ValueError(
                    "generated code may call only named safe helpers."
                )
            if node.func.id not in _ALLOWED_CALLS:
                raise ValueError(
                    f"generated code calls forbidden function: {node.func.id}"
                )
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if len(node.value) > 20_000:
                raise ValueError("generated code contains an oversized string.")
    return code.strip()


def _require_implements(
    raw: Mapping[str, Any],
    *,
    operation_count: int,
) -> list[int]:
    values = raw.get("implements")
    if not (
        isinstance(values, list)
        and values
        and all(
            isinstance(item, int)
            and not isinstance(item, bool)
            and 0 <= item < operation_count
            for item in values
        )
    ):
        raise ValueError(
            "Every step needs non-empty valid requested-operation indices "
            "in implements."
        )
    return list(dict.fromkeys(values))


def validate_context_program(
    value: Any,
    *,
    operation_count: Optional[int] = None,
) -> dict[str, Any]:
    """Validate built-ins plus generated expressions and plan coverage."""
    if not isinstance(value, Mapping):
        raise ValueError("Context program must be an object.")
    raw_steps = value.get("steps")
    emit = value.get("emit")
    if not isinstance(raw_steps, list) or not raw_steps:
        raise ValueError("steps must be a non-empty list.")
    if not isinstance(emit, list) or not emit:
        raise ValueError("emit must be a non-empty list of step IDs.")

    count = operation_count if operation_count is not None else 1
    if count < 1:
        raise ValueError("operation_count must be positive.")

    available = set(fixed.ROOT_INPUTS)
    normalized_steps: list[dict[str, Any]] = []
    requested_coverage: set[int] = set()
    transformed_steps: list[dict[str, Any]] = []

    for raw in raw_steps:
        if not isinstance(raw, Mapping):
            raise ValueError("Each program step must be an object.")
        step_id = fixed._require_text(raw, "id")
        operation = fixed._require_text(raw, "op").lower()
        if step_id in available:
            raise ValueError(f"Duplicate or reserved step id: {step_id}")
        implements = _require_implements(raw, operation_count=count)
        requested_coverage.update(implements)

        if operation == GENERATED_OPERATION:
            inputs = raw.get("inputs")
            if not (
                isinstance(inputs, list)
                and inputs
                and all(
                    isinstance(item, str)
                    and item in available
                    for item in inputs
                )
            ):
                raise ValueError(
                    "generated inputs must be non-empty available references."
                )
            step = {
                "id": step_id,
                "op": GENERATED_OPERATION,
                "name": fixed._require_text(raw, "name"),
                "inputs": list(dict.fromkeys(inputs)),
                "code": _validate_generated_expression(
                    fixed._require_text(raw, "code")
                ),
                "output_description": fixed._require_text(
                    raw, "output_description"
                ),
                "implements": implements,
            }
            # A valid placeholder lets the existing validator check later
            # references and emit IDs without teaching it about generated code.
            transformed_steps.append({
                "id": step_id,
                "op": "search",
                "query": "generated-step-placeholder",
                "method": "exact",
                "top_k": 1,
            })
        else:
            transformed = dict(raw)
            transformed.pop("implements", None)
            transformed_steps.append(transformed)
            step = dict(raw)
            step["op"] = operation
            step["implements"] = implements

        normalized_steps.append(step)
        available.add(step_id)

    transformed_program = fixed.validate_context_program({
        "steps": transformed_steps,
        "emit": emit,
    })
    normalized_by_id = {
        step["id"]: step for step in normalized_steps
    }
    validated_steps = []
    for built_in_step in transformed_program["steps"]:
        original = normalized_by_id[built_in_step["id"]]
        if original["op"] == GENERATED_OPERATION:
            validated_steps.append(original)
        else:
            built_in_step["implements"] = original["implements"]
            validated_steps.append(built_in_step)

    missing = sorted(set(range(count)) - requested_coverage)
    if missing:
        raise ValueError(
            "Compiler omitted requested-operation indices: "
            f"{missing}"
        )
    return {
        "steps": validated_steps,
        "emit": transformed_program["emit"],
    }


_GENERATED_WORKER = textwrap.dedent(
    r"""
    import json
    import math
    import re
    import resource
    import sys

    try:
        resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
        memory = 512 * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    except Exception:
        pass

    def field(value, path):
        current = value
        for part in str(path).split("."):
            if isinstance(current, dict) and part in current:
                current = current[part]
            elif isinstance(current, list):
                try:
                    current = current[int(part)]
                except (ValueError, IndexError):
                    return None
            else:
                return None
        return current

    def number(value):
        if value is None or isinstance(value, bool):
            return None
        if isinstance(value, (int, float)):
            result = float(value)
            return result if math.isfinite(result) else None
        cleaned = str(value).strip().replace(",", "").replace("%", "")
        cleaned = cleaned.replace("$", "")
        try:
            result = float(cleaned)
            return result if math.isfinite(result) else None
        except ValueError:
            return None

    def source_ids(value):
        found = []
        def visit(item):
            if isinstance(item, dict):
                record_id = item.get("record_id")
                if isinstance(record_id, str) and record_id not in found:
                    found.append(record_id)
                ids = item.get("source_record_ids")
                if isinstance(ids, list):
                    for source_id in ids:
                        source_id = str(source_id)
                        if source_id and source_id not in found:
                            found.append(source_id)
                for nested in item.values():
                    visit(nested)
            elif isinstance(item, list):
                for nested in item:
                    visit(nested)
        visit(value)
        return found

    def parse_json(text):
        try:
            return json.loads(str(text))
        except (TypeError, ValueError):
            return None

    def lower(text):
        return str(text).lower()
    def strip(text):
        return str(text).strip()
    def split(text, separator=None):
        return str(text).split(separator)
    def replace(text, old, new):
        return str(text).replace(str(old), str(new))
    def contains(text, fragment):
        return str(fragment).lower() in str(text).lower()
    def regex_findall(pattern, text):
        return re.findall(str(pattern), str(text))

    safe = {
        "field": field,
        "number": number,
        "source_ids": source_ids,
        "parse_json": parse_json,
        "lower": lower,
        "strip": strip,
        "split": split,
        "replace": replace,
        "contains": contains,
        "regex_findall": regex_findall,
        "len": len,
        "min": min,
        "max": max,
        "sum": sum,
        "sorted": sorted,
        "round": round,
        "abs": abs,
        "enumerate": enumerate,
        "zip": zip,
        "range": range,
        "str": str,
        "int": int,
        "float": float,
    }
    payload = json.load(sys.stdin)
    result = eval(
        compile(payload["code"], "<generated-operator>", "eval"),
        {"__builtins__": {}, **safe},
        {"inputs": payload["inputs"]},
    )
    json.dump({"result": result}, sys.stdout, ensure_ascii=False)
    """
).strip()


def _generated_input_source_ids(inputs: Mapping[str, Any]) -> set[str]:
    return set(fixed._source_record_ids(inputs))


def _validate_generated_result(
    result: Any,
    *,
    allowed_source_ids: set[str],
) -> list[dict[str, Any]]:
    if not isinstance(result, list):
        raise ValueError(
            "generated operator must return a list of evidence objects."
        )
    if len(result) > MAX_GENERATED_ITEMS:
        raise ValueError(
            f"generated operator returned more than {MAX_GENERATED_ITEMS} items."
        )
    normalized = []
    for index, item in enumerate(result):
        if not isinstance(item, Mapping):
            raise ValueError(
                f"generated item {index} must be an evidence object."
            )
        source_ids = item.get("source_record_ids")
        if not (
            isinstance(source_ids, list)
            and source_ids
            and all(isinstance(source_id, str) for source_id in source_ids)
        ):
            raise ValueError(
                f"generated item {index} needs non-empty source_record_ids."
            )
        unknown = sorted(set(source_ids) - allowed_source_ids)
        if unknown:
            raise ValueError(
                "generated operator emitted source IDs absent from its inputs: "
                f"{unknown}"
            )
        normalized.append(dict(item))

    encoded = json.dumps(
        normalized, ensure_ascii=False, allow_nan=False
    ).encode("utf-8")
    if len(encoded) > MAX_GENERATED_OUTPUT_BYTES:
        raise ValueError("generated operator output is too large.")
    return normalized


def execute_generated_expression(
    *,
    code: str,
    inputs: Mapping[str, Any],
    timeout_seconds: int = GENERATED_TIMEOUT_SECONDS,
) -> list[dict[str, Any]]:
    """Execute one validated expression in a resource-bounded subprocess."""
    normalized_code = _validate_generated_expression(code)
    payload = json.dumps(
        {"code": normalized_code, "inputs": inputs},
        ensure_ascii=False,
        allow_nan=False,
    )
    if len(payload.encode("utf-8")) > MAX_GENERATED_INPUT_BYTES:
        raise ValueError("generated operator input is too large.")

    with tempfile.TemporaryDirectory(prefix="evidence-op-") as workdir:
        try:
            completed = subprocess.run(
                [sys.executable, "-I", "-S", "-c", _GENERATED_WORKER],
                input=payload,
                text=True,
                capture_output=True,
                timeout=timeout_seconds,
                cwd=workdir,
                env={
                    "PATH": os.defpath,
                    "PYTHONIOENCODING": "utf-8",
                },
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                "generated operator exceeded its execution timeout."
            ) from exc

    if completed.returncode != 0:
        error = completed.stderr.strip()[-2000:]
        raise RuntimeError(
            "generated operator failed: "
            + (error or f"worker exit code {completed.returncode}")
        )
    if len(completed.stdout.encode("utf-8")) > MAX_GENERATED_OUTPUT_BYTES * 2:
        raise RuntimeError("generated operator worker output is too large.")
    try:
        envelope = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            "generated operator returned invalid JSON."
        ) from exc
    return _validate_generated_result(
        envelope.get("result"),
        allowed_source_ids=_generated_input_source_ids(inputs),
    )


class AdaptiveContextRouter(fixed.AdaptiveContextRouter):
    """Mode-free router with faithful compilation and generated operations."""

    def __init__(
        self,
        *,
        router_llm: fixed.base.ChatModel,
        abstraction_llm: fixed.base.ChatModel,
        execution_llm: fixed.base.ChatModel,
        retriever: fixed.Retriever,
        operator_llm: Optional[fixed.base.ChatModel] = None,
        max_router_rounds: int = 6,
        max_repairs: int = 1,
        max_runtime_repairs: int = 1,
    ) -> None:
        super().__init__(
            router_llm=router_llm,
            abstraction_llm=abstraction_llm,
            execution_llm=execution_llm,
            retriever=retriever,
            operator_llm=operator_llm,
            max_router_rounds=max_router_rounds,
            max_repairs=max_repairs,
        )
        self.max_runtime_repairs = max_runtime_repairs

    def _call_json(
        self,
        model: fixed.base.ChatModel,
        *,
        system_prompt: str,
        user_prompt: str,
        validator: Any,
        max_tokens: int,
    ) -> tuple[dict[str, Any], str]:
        """Repair invalid JSON without discarding the original request."""
        candidate = model.complete(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.0,
            max_tokens=max_tokens,
        )
        last_error: Optional[Exception] = None
        for attempt in range(self.max_repairs + 1):
            try:
                return validator(fixed._json_object(candidate)), candidate
            except Exception as exc:
                last_error = exc
                if attempt == self.max_repairs:
                    break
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
        raise RuntimeError(f"Could not obtain valid JSON: {last_error}")

    def _source_schema(self) -> dict[str, Any]:
        schema = super()._source_schema()
        schema["framework_capabilities"] = {
            "generated": (
                "Restricted, provenance-preserving code for a transformation "
                "requested explicitly by the router when built-ins are "
                "insufficient."
            )
        }
        return schema

    def _compile_program(
        self,
        operations: Sequence[str],
        *,
        runtime_repair: Optional[Mapping[str, Any]] = None,
    ) -> tuple[dict[str, Any], str]:
        source_schema = self._source_schema()
        capabilities = {
            str(item)
            for item in source_schema.get("capabilities", [])
        }

        def validate_for_source(value: Any) -> dict[str, Any]:
            program = validate_context_program(
                value, operation_count=len(operations)
            )
            unsupported = sorted({
                step["op"]
                for step in program["steps"]
                if (
                    step["op"] != GENERATED_OPERATION
                    and step["op"] not in capabilities
                )
            })
            if unsupported:
                raise ValueError(
                    "Program uses built-ins absent from source capabilities: "
                    f"{unsupported}. Use a supported operation or a generated "
                    "transformation faithful to the requested plan."
                )
            return program

        request: dict[str, Any] = {
            "evidence_specification": self.evidence_specification,
            "requested_operations": [
                {"index": index, "operation": operation}
                for index, operation in enumerate(operations)
            ],
            "source_schema": source_schema,
        }
        system_prompt = COMPILER_PROMPT
        if runtime_repair is not None:
            request["runtime_repair"] = dict(runtime_repair)
            system_prompt += "\n\n" + RUNTIME_REPAIR_PROMPT

        return self._call_json(
            self.compiler_llm,
            system_prompt=system_prompt,
            user_prompt=json.dumps(request, ensure_ascii=False, indent=2),
            validator=validate_for_source,
            max_tokens=2600,
        )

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
            try:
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
                    result = self._group(values[step["input"]], step["by"])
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
                elif operation == GENERATED_OPERATION:
                    generated_inputs = {
                        reference: values[reference]
                        for reference in step["inputs"]
                    }
                    result = execute_generated_expression(
                        code=step["code"],
                        inputs=generated_inputs,
                    )
                else:  # validated above
                    raise RuntimeError(
                        f"Unsupported operation: {operation}"
                    )
            except Exception as exc:
                referenced = (
                    step.get("inputs", [])
                    if operation == GENERATED_OPERATION
                    else [
                        step[name]
                        for name in ("input", "left", "right")
                        if name in step
                    ]
                )
                input_previews = {}
                for reference in referenced:
                    value = values.get(reference)
                    input_previews[str(reference)] = (
                        value[:4] if isinstance(value, list) else value
                    )
                raise ProgramExecutionError({
                    "error": str(exc),
                    "failing_step": step,
                    "input_previews": input_previews,
                    "completed_step_summaries": summaries,
                }) from exc

            values[step["id"]] = result
            size = len(result) if isinstance(result, list) else 1
            summary = {
                "id": step["id"],
                "op": operation,
                "implements": step["implements"],
                "output_size": size,
                "preview": result[:2] if isinstance(result, list) else result,
            }
            if operation == GENERATED_OPERATION:
                summary["generated_name"] = step["name"]
                summary["output_description"] = step[
                    "output_description"
                ]
            summaries.append(summary)

        emitted = {
            step_id: values[step_id] for step_id in program["emit"]
        }
        self._validate_emitted_evidence(emitted)
        return {
            "step_summaries": summaries,
            "emitted": emitted,
        }, replace_evidence

    def _validate_emitted_evidence(
        self, emitted: Mapping[str, Any]
    ) -> None:
        """Structural evidence validation, including source provenance."""
        try:
            encoded = json.dumps(
                emitted, ensure_ascii=False, allow_nan=False
            ).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Emitted evidence must be finite JSON data."
            ) from exc
        if len(encoded) > MAX_GENERATED_INPUT_BYTES:
            raise ValueError("Emitted evidence is too large.")

        known_ids = {record.id for record in self.retriever.records}
        unknown = sorted(set(fixed._source_record_ids(emitted)) - known_ids)
        if unknown:
            raise ValueError(
                "Emitted evidence cites unknown source record IDs: "
                f"{unknown}"
            )

    @staticmethod
    def _feedback_for_execution(
        *,
        execution: Mapping[str, Any],
        program: Mapping[str, Any],
        added: int,
        replace: bool,
    ) -> dict[str, Any]:
        summaries = execution["step_summaries"]
        empty_steps = [
            item["id"]
            for item in summaries
            if item.get("output_size") == 0
        ]
        null_steps = [
            item["id"]
            for item in summaries
            if any(
                isinstance(preview, Mapping)
                and preview.get("value", object()) is None
                for preview in (
                    item.get("preview", [])
                    if isinstance(item.get("preview"), list)
                    else [item.get("preview")]
                )
            )
        ]
        return {
            "status": "ok",
            "step_summaries": summaries,
            "emitted_step_ids": program["emit"],
            "new_evidence_count": added,
            "replaced_evidence": replace,
            "empty_step_ids": empty_steps,
            "null_value_step_ids": null_steps,
            "source_record_ids": fixed._source_record_ids(
                execution["emitted"]
            ),
        }

    def run(self, task: str) -> fixed.base.AgentOutput:
        self.reset_task_state()
        for round_index in range(self.max_router_rounds):
            router_input = self._router_input(task, round_index)
            router_output, raw_router_output = self._call_json(
                self.router_llm,
                system_prompt=ROUTER_PROMPT,
                user_prompt=router_input,
                validator=fixed.validate_evidence_plan,
                max_tokens=1400,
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
                "compiler_repairs": [],
                "results": [],
            }

            if router_output["complete"]:
                self.trace.append(round_trace)
                return fixed.base.AgentOutput(
                    answer=self._answer(task),
                    working_memory={
                        "evidence_specification": self.evidence_specification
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

                execution = None
                replace = False
                last_error: Optional[Exception] = None
                for repair_index in range(self.max_runtime_repairs + 1):
                    try:
                        execution, replace = self._execute_program(program)
                        break
                    except Exception as exc:
                        last_error = exc
                        if repair_index == self.max_runtime_repairs:
                            raise
                        error_details = (
                            exc.details
                            if isinstance(exc, ProgramExecutionError)
                            else {"error": str(exc)}
                        )
                        previous_program = program
                        program, raw_program = self._compile_program(
                            operations,
                            runtime_repair={
                                **error_details,
                                "previous_program": previous_program,
                            },
                        )
                        round_trace["compiler_repairs"].append({
                            "repair_index": repair_index,
                            "runtime_error": str(exc),
                            "previous_program": previous_program,
                            "corrected_program": program,
                            "raw_compiler_output": raw_program,
                        })
                        round_trace["program"] = {
                            "operations": program["steps"],
                            "emit": program["emit"],
                            "raw_compiler_output": raw_program,
                        }

                if execution is None:
                    raise RuntimeError(str(last_error or "Execution failed."))
                added = self._retain_emitted(
                    execution["emitted"], replace=replace
                )
                content = self._feedback_for_execution(
                    execution=execution,
                    program=program,
                    added=added,
                    replace=replace,
                )
            except Exception as exc:
                content = {
                    "status": "execution_error",
                    "error": str(exc),
                    "new_evidence_count": 0,
                }

            result = fixed.base.TemporaryResult(
                id=fixed.base.new_id("result"),
                kind="program",
                content=content,
            )
            round_trace["results"].append(
                fixed.dataclasses.asdict(result)
            )
            self.latest_feedback = content
            self.trace.append(round_trace)

        raise RuntimeError(
            f"Router did not complete within {self.max_router_rounds} rounds."
        )


# Public compatibility surface expected by the existing benchmark runners.
AgentOutput = fixed.AgentOutput
ChatModel = fixed.ChatModel
ContextRecord = fixed.ContextRecord
OpenAICompatibleChatModel = fixed.OpenAICompatibleChatModel
OpenAICompatibleEmbeddingModel = fixed.OpenAICompatibleEmbeddingModel
Retriever = fixed.Retriever
TemporaryResult = fixed.TemporaryResult
