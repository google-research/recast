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

"""RECAST: learned evidence construction for a frozen answer model.

A small RouterLM builds compact, source-grounded evidence for a separate AnswerLM
over heterogeneous sources (documents, tables, profiles). Each round it chooses one
action: a primitive operation (relational SQL, lexical BM25, or semantic dense
retrieval), code synthesis (a specification that a frozen CompilerLM implements as a
Python program run in a Docker sandbox), or ACCEPT_CONTEXT. Retained evidence must
cite valid source record IDs. The AnswerLM answers from the task and the evidence.

Main entry point: ``AdaptiveContextRouter`` (``run()`` for inference; the GRPO
environment in ``runner/`` drives its methods round by round).
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

# RouterLM system prompt.
ROUTER_PROMPT = """You are a low-cost adaptive evidence router. Prepare compact, source-grounded
context for a separate large executor. Do not answer the task.

Choose exactly one action per round and return JSON only.

Call one primitive:
{
  "action": "CALL_PRIMITIVE",
  "evidence_goal": "evidence or computed result this call must produce",
  "primitive": "relational|lexical|semantic",
  "arguments": {},
  "reason": "brief reason"
}

Request one-shot code compilation:
{
  "action": "SYNTHESIZE",
  "level": "code",
  "evidence_goal": "the exact deterministic evidence operation",
  "required_output": "computed or selected evidence with source IDs",
  "reason": "why a single primitive is insufficient"
}

Accept context:
{
  "action": "ACCEPT_CONTEXT",
  "reason": "why the retained evidence already satisfies the task"
}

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

Only call primitives listed in metadata_profile.available_primitives.

Use relational directly when one SQL query can perform exact filtering,
arithmetic, grouping, aggregation, sorting, comparison, or joins over the
normalized source. It queries only metadata_profile.sql.table and its listed
columns; it does not open or query a database, spreadsheet, or other raw file
merely because that file is represented by a source record. Use code to query
or join data stored inside attached files.

Use code when the requested operation requires parsing or an algorithm that
cannot be naturally expressed by one available primitive, such as schema
normalization, a sliding window, graph traversal, regex validation, or
processing an irregular raw file.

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
operation or implementation level."""

# CompilerLM system prompt for code synthesis.
CODE_COMPILER_PROMPT = """Mechanically implement the supplied router specification as one temporary
Python evidence program. You do not receive the original user task. Do not add
new reasoning goals or produce a natural-language answer.

Return JSON only:
{
  "name": "short_program_name",
  "description": "evidence produced",
  "code": "complete Python statements that assign the final value to result"
}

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
and diagnostics. A scope restricts an engine to records selected earlier."""

# AnswerLM system prompt.
EXECUTOR_PROMPT = """Answer the task using the accepted evidence and its source contract. The
evidence may contain facts, computed values, or demonstrations whose patterns
must be applied to the task. Perform the final reasoning yourself.

Return only the concise final answer without explanation. If the evidence is
genuinely insufficient or contradictory, return exactly: I don't know"""


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ACTION_CALL_PRIMITIVE = "CALL_PRIMITIVE"
ACTION_SYNTHESIZE = "SYNTHESIZE"
ACTION_ACCEPT = "ACCEPT_CONTEXT"
ACTION_TYPES = {ACTION_CALL_PRIMITIVE, ACTION_SYNTHESIZE, ACTION_ACCEPT}

PRIMITIVE_RELATIONAL = "relational"
PRIMITIVE_LEXICAL = "lexical"
PRIMITIVE_SEMANTIC = "semantic"
PRIMITIVES = {PRIMITIVE_RELATIONAL, PRIMITIVE_LEXICAL, PRIMITIVE_SEMANTIC}

SYNTHESIS_CODE = "code"
DEFAULT_SYNTHESIS_INPUT_SCOPE = "complete source records and accumulated evidence as needed"

SQL_FORBIDDEN_PATTERN = re.compile(
    r"\b("
    r"attach|detach|pragma|insert|update|delete|create|alter|drop|"
    r"vacuum|reindex|analyze|begin|commit|rollback|savepoint|release"
    r")\b|\breplace\s+(?:or\s+\w+\s+)?into\b",
    flags=re.IGNORECASE,
)
HIERARCHY_TERMS = ("document", "doc", "page", "section", "chapter", "title")


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class ContextRecord:
    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TemporaryResult:
    id: str
    kind: str
    content: Any
    incorporated: bool = False


@dataclass
class AgentOutput:
    answer: str
    working_memory: dict[str, Any]
    trace: list[dict[str, Any]]


def new_id(prefix: str) -> str:
    return f"{prefix}_{time.time_ns()}"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def extract_json(text: str) -> dict[str, Any]:
    """Parse one JSON object, also when it is embedded in surrounding text."""
    text = text.strip()
    try:
        value = json.loads(text)
        if not isinstance(value, dict):
            raise ValueError("Top-level JSON must be an object.")
        return value
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    if start < 0:
        raise ValueError("No JSON object found.")
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        character = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
        elif character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                value = json.loads(text[start:index + 1])
                if not isinstance(value, dict):
                    raise ValueError("Top-level JSON must be an object.")
                return value
    raise ValueError("Could not parse complete JSON object.")


def source_record_ids(value: Any) -> list[str]:
    """Collect record_id / source_record_ids values anywhere in a JSON value."""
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


def field_value(value: Any, path: str) -> Any:
    """Read a dotted path such as ``content.title`` from nested dicts/lists."""
    current = value
    for part in path.split("."):
        if isinstance(current, Mapping) and part in current:
            current = current[part]
        elif isinstance(current, Sequence) and not isinstance(current, (str, bytes)):
            try:
                current = current[int(part)]
            except (ValueError, IndexError):
                return None
        else:
            return None
    return current


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return numerator / (left_norm * right_norm)


def _tokens(text: str) -> list[str]:
    return re.findall(r"[\w]+", str(text).casefold(), flags=re.UNICODE)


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


def _flatten(value: Any, *, prefix: str, output: dict[str, Any], depth: int = 0, max_depth: int = 3) -> None:
    if isinstance(value, Mapping) and depth < max_depth:
        for key, nested in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            _flatten(nested, prefix=path, output=output, depth=depth + 1, max_depth=max_depth)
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


def source_rows(records: Sequence[ContextRecord]) -> list[dict[str, Any]]:
    """Records as dicts, with ``content`` parsed when the text is a JSON object."""
    rows = []
    for record in records:
        row: dict[str, Any] = {"record_id": record.id, "text": record.text, "metadata": dict(record.metadata)}
        try:
            content = json.loads(record.text)
        except (json.JSONDecodeError, TypeError):
            content = None
        if isinstance(content, Mapping):
            row["content"] = dict(content)
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Validation of router actions and compiler programs
# ---------------------------------------------------------------------------

def validate_read_only_sql(query: str) -> str:
    normalized = query.strip()
    if normalized.endswith(";"):
        normalized = normalized[:-1].strip()
    executable = re.sub(r"'(?:''|[^'])*'", "''", normalized)
    executable = re.sub(r'"(?:""|[^"])*"', '""', executable)
    executable = re.sub(r"--[^\n]*|/\*.*?\*/", " ", executable, flags=re.DOTALL)
    if ";" in executable:
        raise ValueError("SQL tool accepts exactly one statement.")
    if not re.match(r"^(select|with)\b", normalized, flags=re.IGNORECASE):
        raise ValueError("SQL tool accepts only SELECT or WITH queries.")
    if SQL_FORBIDDEN_PATTERN.search(executable):
        raise ValueError("SQL query contains a forbidden statement.")
    return normalized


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
    if not (isinstance(raw, list) and all(isinstance(item, str) and item for item in raw)):
        raise ValueError("scope_record_ids must be a list of nonempty strings.")
    # An empty scope is treated as the documented unscoped call.
    normalized = list(dict.fromkeys(raw))
    return normalized or None


def validate_primitive_arguments(primitive: str, arguments: Any) -> dict[str, Any]:
    if primitive not in PRIMITIVES:
        raise ValueError(f"Unsupported primitive: {primitive}")
    if not isinstance(arguments, Mapping):
        raise ValueError("Primitive arguments must be an object.")
    scope = _scope_ids(arguments)
    query = arguments.get("query")
    if primitive == PRIMITIVE_RELATIONAL:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("relational requires a nonempty SQL query.")
        normalized: dict[str, Any] = {"query": validate_read_only_sql(query)}
    else:
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"{primitive} requires a nonempty query.")
        normalized = {
            "query": query.strip(),
            "top_k": _positive_integer(arguments.get("top_k"), name=f"{primitive} top_k"),
        }
    if scope is not None:
        normalized["scope_record_ids"] = scope
    return normalized


def validate_router_action(value: Any, *, available_primitives: set[str]) -> dict[str, Any]:
    """Validate and normalize one RouterLM action (CALL_PRIMITIVE, SYNTHESIZE or ACCEPT_CONTEXT)."""
    if not isinstance(value, Mapping):
        raise ValueError("Router action must be an object.")
    action = str(value.get("action", "")).strip().upper()
    if action == ACTION_SYNTHESIZE and str(value.get("level", "")).strip().lower() != SYNTHESIS_CODE:
        raise ValueError("SYNTHESIZE level must be code.")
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
        # The compiler always sees the complete source and retained evidence, so
        # an omitted input_scope is filled in rather than rejected.
        input_scope = value.get("input_scope")
        if not str(value.get("input_scope", "")).strip():
            input_scope = DEFAULT_SYNTHESIS_INPUT_SCOPE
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
            "level": SYNTHESIS_CODE,
        }

    primitive = str(value.get("primitive", "")).strip().lower()
    normalized = {
        "action": action,
        "evidence_goal": evidence_goal.strip(),
        "primitive": primitive,
        "arguments": validate_primitive_arguments(primitive, value.get("arguments")),
        "reason": reason.strip(),
    }
    if primitive not in available_primitives:
        raise ValueError(
            f"Primitive {primitive} is unavailable. Available primitives: {sorted(available_primitives)}"
        )
    return normalized


def validate_code_program(value: Any) -> dict[str, str]:
    """Validate the CompilerLM's JSON interface (never the generated Python)."""
    if not isinstance(value, Mapping):
        raise ValueError("Code synthesis output must be an object.")
    name = value.get("name")
    description = value.get("description")
    code = value.get("code")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Code synthesis requires a name.")
    if not isinstance(description, str) or not description.strip():
        raise ValueError("Code synthesis requires a description.")
    if not isinstance(code, str) or not code.strip():
        raise ValueError("Code synthesis requires nonempty Python code.")
    return {"name": name.strip(), "description": description.strip(), "code": code}


# ---------------------------------------------------------------------------
# Model clients (OpenAI-compatible HTTP APIs)
# ---------------------------------------------------------------------------

def normalize_provider_usage(value: Any) -> dict[str, int] | None:
    """Normalize common OpenAI-compatible usage field names."""
    if not isinstance(value, Mapping):
        return None

    def read_int(*names: str) -> int | None:
        for name in names:
            candidate = value.get(name)
            if isinstance(candidate, bool):
                continue
            if isinstance(candidate, (int, float)) and candidate >= 0:
                return int(candidate)
        return None

    input_tokens = read_int("prompt_tokens", "input_tokens", "prompt_token_count", "input_token_count")
    output_tokens = read_int("completion_tokens", "output_tokens", "completion_token_count", "output_token_count")
    total_tokens = read_int("total_tokens", "total_token_count")
    if input_tokens is None and output_tokens is None and total_tokens is None:
        return None
    if input_tokens is None:
        input_tokens = max(0, (total_tokens or 0) - (output_tokens or 0))
    if output_tokens is None:
        output_tokens = max(0, (total_tokens or 0) - input_tokens)
    if total_tokens is None:
        total_tokens = input_tokens + output_tokens
    elif total_tokens > input_tokens + output_tokens:
        # Provider-billed tokens that are not broken out (e.g. hidden reasoning)
        # are accounted as output usage.
        output_tokens += total_tokens - (input_tokens + output_tokens)
    else:
        total_tokens = input_tokens + output_tokens
    return {"input_tokens": input_tokens, "output_tokens": output_tokens, "total_tokens": total_tokens}


class OpenAICompatibleChatModel:
    """Chat-completions client with retries on rate limits and server errors."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str,
        timeout_seconds: int = 120,
        include_temperature: bool = True,
        reasoning_effort: str | None = None,
        enable_thinking: bool | None = None,
        max_retries: int = 4,
        retry_base_seconds: float = 2.0,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.include_temperature = include_temperature
        self.reasoning_effort = reasoning_effort
        self.enable_thinking = enable_thinking
        self.max_retries = max(0, int(max_retries))
        self.retry_base_seconds = max(0.0, float(retry_base_seconds))
        self.last_usage: dict[str, int] | None = None

    @classmethod
    def from_env(cls) -> "OpenAICompatibleChatModel":
        values = {
            "model": os.getenv("LLM_MODEL"),
            "api_key": os.getenv("LLM_API_KEY"),
            "base_url": os.getenv("LLM_BASE_URL"),
        }
        missing = [key for key, value in values.items() if not value]
        if missing:
            raise RuntimeError("Missing environment variables: " + ", ".join(missing))
        include_temperature = os.getenv("LLM_INCLUDE_TEMPERATURE", "1").strip().casefold() not in {
            "0", "false", "no", "off"}
        return cls(
            **values,  # type: ignore[arg-type]
            include_temperature=include_temperature,
            reasoning_effort=os.getenv("LLM_REASONING_EFFORT"),
            max_retries=int(os.getenv("LLM_MAX_RETRIES", "4")),
            retry_base_seconds=float(os.getenv("LLM_RETRY_BASE_SECONDS", "2")),
        )

    def complete(self, *, system_prompt: str, user_prompt: str, temperature: float = 0.0, max_tokens: int = 1500) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            "max_tokens": max_tokens,
        }
        if self.include_temperature:
            payload["temperature"] = temperature
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        if self.enable_thinking is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": self.enable_thinking}
        retryable_statuses = {429, 500, 502, 503, 504}
        for attempt in range(self.max_retries + 1):
            request = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                    data = json.loads(response.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                if exc.code not in retryable_statuses or attempt >= self.max_retries:
                    raise RuntimeError(f"LLM HTTP error {exc.code}: {body}") from exc
                retry_after = exc.headers.get("Retry-After")
                delay: Optional[float] = None
                if retry_after:
                    try:
                        delay = float(retry_after)
                    except ValueError:
                        delay = None
                if delay is None:
                    match = re.search(r'"retryDelay"\s*:\s*"([0-9.]+)s"', body)
                    if match is None:
                        match = re.search(r"retry in\s+([0-9.]+)s", body, flags=re.IGNORECASE)
                    if match is not None:
                        delay = float(match.group(1))
                if delay is None:
                    delay = self.retry_base_seconds * (2**attempt)
                time.sleep(min(60.0, max(0.0, delay) + 0.25))
            except urllib.error.URLError as exc:
                if attempt >= self.max_retries:
                    raise RuntimeError(f"LLM connection error: {exc}") from exc
                delay = self.retry_base_seconds * (2**attempt)
                time.sleep(min(60.0, max(0.0, delay)))
        else:  # pragma: no cover - the loop always breaks or raises
            raise RuntimeError("LLM request exhausted retries.")
        self.last_usage = normalize_provider_usage(data.get("usage"))
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"Unexpected LLM response: {data}") from exc


class OpenAICompatibleEmbeddingModel:
    """Embeddings client (BGE-M3 is served through vLLM in this project)."""

    def __init__(self, *, model: str, api_key: str, base_url: str, timeout_seconds: int = 120) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.last_usage: dict[str, int] | None = None

    @classmethod
    def from_env(cls) -> "OpenAICompatibleEmbeddingModel":
        model = os.getenv("EMBEDDING_MODEL")
        api_key = os.getenv("EMBEDDING_API_KEY") or os.getenv("LLM_API_KEY")
        base_url = os.getenv("EMBEDDING_BASE_URL") or os.getenv("LLM_BASE_URL")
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
            raise RuntimeError("Missing embedding configuration: " + ", ".join(missing))
        return cls(model=model, api_key=api_key, base_url=base_url)

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        request = urllib.request.Request(
            f"{self.base_url}/embeddings",
            data=json.dumps({"model": self.model, "input": list(texts)}).encode("utf-8"),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Embedding HTTP error {exc.code}: {body[:2000]}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Embedding connection error: {exc}") from exc
        self.last_usage = normalize_provider_usage(data.get("usage"))
        rows = data.get("data")
        if not isinstance(rows, list):
            raise RuntimeError("Embedding response has no data list.")
        if all(isinstance(row, Mapping) and isinstance(row.get("index"), int) for row in rows):
            rows = sorted(rows, key=lambda row: row["index"])
        try:
            embeddings = [list(row["embedding"]) for row in rows if isinstance(row, Mapping)]
        except (KeyError, TypeError) as exc:
            raise RuntimeError("Embedding response contains an invalid row.") from exc
        if len(embeddings) != len(texts):
            raise RuntimeError("Embedding response count does not match the request.")
        return embeddings


# ---------------------------------------------------------------------------
# Source: records, metadata profile, and the three primitive operations
# ---------------------------------------------------------------------------

class Retriever:
    """The records of one source, plus its description, schema and embeddings."""

    def __init__(
        self,
        records: Sequence[ContextRecord],
        *,
        source_description: Optional[str] = None,
        source_schema: Optional[Mapping[str, Any]] = None,
        embedding_model: Optional[Any] = None,
        embedding_batch_size: int = 64,
    ) -> None:
        self.records = list(records)
        self.embedding_model = embedding_model
        self.embedding_batch_size = embedding_batch_size
        self.source_description = source_description
        self.source_schema = dict(source_schema or {})
        self._record_embeddings: Optional[list[list[float]]] = None

    def record_embeddings(self) -> list[list[float]]:
        if self.embedding_model is None:
            raise RuntimeError("Semantic or hybrid Access requires an embedding model.")
        if self._record_embeddings is not None:
            return self._record_embeddings
        embeddings: list[list[float]] = []
        texts = [record.text for record in self.records]
        for start in range(0, len(texts), self.embedding_batch_size):
            embeddings.extend(self.embedding_model.embed(texts[start:start + self.embedding_batch_size]))
        if len(embeddings) != len(self.records):
            raise RuntimeError("Embedding model returned an unexpected number of vectors.")
        self._record_embeddings = embeddings
        return embeddings


def build_metadata_profile(
    retriever: Retriever,
    *,
    max_profile_records: int = 500,
    max_fields: int = 60,
    max_sample_values: int = 4,
) -> dict[str, Any]:
    """Deterministic, bounded structural profile of a source (fields, SQL columns, hierarchy)."""
    rows = source_rows(retriever.records)
    sampled = rows[:max_profile_records]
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
                and len(values[path]) < max_sample_values
                and item not in values[path]
                and len(str(item)) <= 80
            ):
                values[path].append(item)

    ordered_fields = sorted(types)[:max_fields]
    used_columns = {"record_id", "text"}
    sql_columns = {path: _safe_sql_column(path, used_columns) for path in ordered_fields}

    hierarchy_candidates = []
    for path in ordered_fields:
        leaf = path.rsplit(".", 1)[-1].casefold()
        if not any(term in leaf for term in HIERARCHY_TERMS):
            continue
        observed = {
            json.dumps(field_value(row, path), ensure_ascii=False, sort_keys=True, default=str)
            for row in sampled
            if field_value(row, path) not in (None, "")
        }
        if 1 < len(observed) < max(2, len(sampled)):
            hierarchy_candidates.append({"field": path, "unique_values_in_sample": len(observed)})
    hierarchy_field = hierarchy_candidates[0]["field"] if hierarchy_candidates else None

    supplied = dict(retriever.source_schema or {})
    description = supplied.get("description") or retriever.source_description
    return {
        "representation": supplied.get("representation", "normalized independent records"),
        "description": description,
        "record_count": len(rows),
        "profiled_record_count": len(sampled),
        "record_formats": {"json_object_text": json_object_records, "plain_or_other_text": plain_text_records},
        "fields": {
            path: {"types": sorted(types[path]), "examples": values.get(path, []), "sql_column": sql_columns[path]}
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
        "warnings": (
            []
            if description
            else ["No semantic source description was supplied; the profile contains structural observations only."]
        ),
    }


class PrimitiveTools:
    """Relational (SQLite), lexical (BM25) and semantic (dense) operations over one source."""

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
        self.rows = source_rows(retriever.records)
        self.row_by_id = {str(row["record_id"]): row for row in self.rows}
        self.call_counts = Counter({PRIMITIVE_RELATIONAL: 0, PRIMITIVE_LEXICAL: 0, PRIMITIVE_SEMANTIC: 0})

    def reset_counts(self) -> None:
        for primitive in PRIMITIVES:
            self.call_counts[primitive] = 0

    def execute(self, primitive: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        """Run one primitive; failures are returned as feedback, never raised."""
        started = time.monotonic()
        self.call_counts[primitive] += 1
        try:
            normalized = validate_primitive_arguments(primitive, arguments)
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
        result["elapsed_ms"] = round((time.monotonic() - started) * 1000, 3)
        return result

    # -- result helpers --------------------------------------------------
    def _result(self, *, tool: str, content: list[dict[str, Any]], total_matches: int, truncated: bool,
                diagnostics: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "tool": tool,
            "content": content,
            "results": content,
            "record_count": len(content),
            "returned_count": len(content),
            "total_matches": total_matches,
            "truncated": truncated,
            "source_record_ids": source_record_ids(content),
            "fields_returned": sorted({str(key) for row in content if isinstance(row, Mapping) for key in row}),
            "diagnostics": dict(diagnostics),
            "error_msg": None,
        }

    def _bound(self, result: dict[str, Any]) -> dict[str, Any]:
        """Cap the number and total size of returned items."""
        content = result.get("content")
        if not isinstance(content, list):
            return result
        bounded = []
        consumed = 0
        for item in content[: self.max_returned_records]:
            encoded = json.dumps(item, ensure_ascii=False, default=str)
            if bounded and consumed + len(encoded) > self.max_result_chars:
                result["truncated"] = True
                break
            if len(encoded) > self.max_result_chars:
                encoded = encoded[: self.max_result_chars]
                item = {"text": encoded, "source_record_ids": source_record_ids(item), "content_truncated": True}
                result["truncated"] = True
            bounded.append(item)
            consumed += len(encoded)
        result["content"] = bounded
        result["results"] = bounded
        result["returned_count"] = len(bounded)
        result["record_count"] = len(bounded)
        result["source_record_ids"] = source_record_ids(bounded)
        return result

    def _retrieval_result(self, *, primitive: str, content: list[dict[str, Any]], total_matches: int,
                          diagnostics: Mapping[str, Any]) -> dict[str, Any]:
        result = self._result(tool=primitive, content=content, total_matches=total_matches,
                              truncated=total_matches > len(content), diagnostics=diagnostics)
        result["primitive"] = primitive
        result["tool"] = primitive
        return self._bound(result)

    def _indices(self, scope_record_ids: Optional[Sequence[str]]) -> list[int]:
        if scope_record_ids is None:
            return list(range(len(self.retriever.records)))
        allowed = set(scope_record_ids)
        return [index for index, record in enumerate(self.retriever.records) if record.id in allowed]

    def _scored_record(self, index: int, *, score: float) -> dict[str, Any]:
        row = dict(self.row_by_id[self.retriever.records[index].id])
        row["score"] = round(float(score), 6)
        return row

    # -- lexical (BM25) --------------------------------------------------
    def _lexical(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        query = str(arguments["query"])
        top_k = int(arguments["top_k"])
        indices = self._indices(arguments.get("scope_record_ids"))
        query_terms = _tokens(query)
        if not indices or not query_terms:
            return self._retrieval_result(primitive=PRIMITIVE_LEXICAL, content=[], total_matches=0,
                                          diagnostics={"query": query, "scoped_record_count": len(indices)})
        documents = {index: _tokens(self.retriever.records[index].text) for index in indices}
        document_frequency: Counter[str] = Counter()
        for terms in documents.values():
            document_frequency.update(set(terms))
        average_length = sum(len(terms) for terms in documents.values()) / max(1, len(documents))
        k1, b = 1.5, 0.75
        scored: list[tuple[float, int]] = []
        for index, terms in documents.items():
            counts = Counter(terms)
            length_norm = 1.0 - b + b * (len(terms) / max(1.0, average_length))
            score = 0.0
            for term in query_terms:
                frequency = counts.get(term, 0)
                if not frequency:
                    continue
                frequency_docs = document_frequency.get(term, 0)
                inverse_document_frequency = math.log(
                    1.0 + (len(documents) - frequency_docs + 0.5) / (frequency_docs + 0.5))
                score += inverse_document_frequency * (frequency * (k1 + 1.0)) / (frequency + k1 * length_norm)
            if query.casefold() in self.retriever.records[index].text.casefold():
                score += 1.0
            if score > 0:
                scored.append((score, index))
        scored.sort(key=lambda item: (-item[0], item[1]))
        content = [self._scored_record(index, score=score) for score, index in scored[:top_k]]
        return self._retrieval_result(
            primitive=PRIMITIVE_LEXICAL, content=content, total_matches=len(scored),
            diagnostics={"query": query, "requested_top_k": top_k, "scoped_record_count": len(indices),
                         "ranking": "BM25"})

    # -- semantic (dense cosine) -----------------------------------------
    def _semantic(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        if self.retriever.embedding_model is None:
            raise RuntimeError("semantic requires an embedding model; configure EMBEDDING_MODEL.")
        query = str(arguments["query"])
        top_k = int(arguments["top_k"])
        indices = self._indices(arguments.get("scope_record_ids"))
        embeddings = self.retriever.record_embeddings()
        query_embedding = self.retriever.embedding_model.embed([query])[0]
        scored = [(max(0.0, cosine_similarity(query_embedding, embeddings[index])), index) for index in indices]
        scored.sort(key=lambda item: (-item[0], item[1]))
        positive = [item for item in scored if item[0] > 0.0]
        content = [self._scored_record(index, score=score) for score, index in positive[:top_k]]
        return self._retrieval_result(
            primitive=PRIMITIVE_SEMANTIC, content=content, total_matches=len(positive),
            diagnostics={"query": query, "requested_top_k": top_k, "scoped_record_count": len(indices),
                         "ranking": "dense_cosine"})

    # -- relational (read-only SQLite over the normalized records) -------
    def _relational(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        scope = arguments.get("scope_record_ids")
        rows = self.rows
        if scope is not None:
            allowed = set(scope)
            rows = [row for row in rows if str(row.get("record_id")) in allowed]
        started = time.monotonic()
        try:
            result = self._sql(str(arguments["query"]), rows)
            result["status"] = "SUCCESS"
        except Exception as exc:
            result = {
                "status": "FAILURE",
                "tool": "sql",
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
        result["elapsed_ms"] = round((time.monotonic() - started) * 1000, 3)
        result = self._bound(result)
        result["primitive"] = PRIMITIVE_RELATIONAL
        result["tool"] = PRIMITIVE_RELATIONAL
        result.setdefault("diagnostics", {})["scoped_record_count"] = len(rows)
        return result

    def _sqlite(self, rows: Sequence[Mapping[str, Any]]) -> sqlite3.Connection:
        connection = sqlite3.connect(":memory:")
        field_to_column = self.profile["sql"]["field_to_column"]
        columns = ["record_id TEXT NOT NULL", "text TEXT NOT NULL"]
        columns.extend(f'"{column}"' for column in field_to_column.values())
        connection.execute("CREATE TABLE records (" + ", ".join(columns) + ")")
        paths = list(field_to_column)
        insert_columns = ["record_id", "text"] + [field_to_column[path] for path in paths]
        placeholders = ", ".join("?" for _ in insert_columns)
        quoted = ", ".join(f'"{column}"' for column in insert_columns)
        values = []
        for row in rows:
            cells: list[Any] = [row["record_id"], row["text"]]
            for path in paths:
                item = field_value(row, path)
                if isinstance(item, (Mapping, list)):
                    item = json.dumps(item, ensure_ascii=False)
                cells.append(item)
            values.append(cells)
        connection.executemany(f"INSERT INTO records ({quoted}) VALUES ({placeholders})", values)
        connection.execute("PRAGMA query_only = ON")
        return connection

    def _sql(self, query: str, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        query = validate_read_only_sql(query)
        connection = self._sqlite(rows)
        deadline = time.monotonic() + self.sql_timeout_seconds
        connection.set_progress_handler(lambda: int(time.monotonic() > deadline), 2_000)
        try:
            cursor = connection.execute(query)
            names = [str(description[0]) for description in (cursor.description or [])]
            fetched = cursor.fetchmany(self.max_returned_records + 1)
        finally:
            connection.close()
        truncated = len(fetched) > self.max_returned_records
        fetched = fetched[: self.max_returned_records]
        known_ids = {str(row["record_id"]) for row in rows}
        content = []
        for raw_row in fetched:
            row = {name: value for name, value in zip(names, raw_row)}
            ids: list[str] = []
            if row.get("record_id") is not None:
                ids.append(str(row["record_id"]))
            raw_ids = row.get("source_record_ids")
            if isinstance(raw_ids, str):
                ids.extend(item.strip() for item in raw_ids.split(",") if item.strip())
            elif isinstance(raw_ids, list):
                ids.extend(str(item) for item in raw_ids)
            ids = list(dict.fromkeys(ids))
            if not ids:
                raise ValueError("Every SQL result row must include record_id or source_record_ids.")
            unknown = sorted(set(ids) - known_ids)
            if unknown:
                raise ValueError(f"SQL result cites unknown record IDs: {unknown}")
            row["source_record_ids"] = ids
            content.append(row)
        return self._result(tool="sql", content=content, total_matches=len(content), truncated=truncated,
                            diagnostics={"query": query, "columns": names})


class PrimitiveToolbox:
    """Python-facing API over the primitives, given to CompilerLM programs as ``tools``."""

    def __init__(self, suite: PrimitiveTools) -> None:
        self._suite = suite
        self.available = tuple(sorted(PRIMITIVES))

    def call(self, name: str, **arguments: Any) -> dict[str, Any]:
        return self._suite.execute(str(name).strip().lower(), arguments)

    def relational(self, query: str, scope_record_ids: Optional[Sequence[str]] = None) -> dict[str, Any]:
        arguments: dict[str, Any] = {"query": query}
        if scope_record_ids is not None:
            arguments["scope_record_ids"] = list(scope_record_ids)
        return self.call(PRIMITIVE_RELATIONAL, **arguments)

    def lexical(self, query: str, top_k: int, scope_record_ids: Optional[Sequence[str]] = None) -> dict[str, Any]:
        arguments: dict[str, Any] = {"query": query, "top_k": top_k}
        if scope_record_ids is not None:
            arguments["scope_record_ids"] = list(scope_record_ids)
        return self.call(PRIMITIVE_LEXICAL, **arguments)

    def semantic(self, query: str, top_k: int, scope_record_ids: Optional[Sequence[str]] = None) -> dict[str, Any]:
        arguments: dict[str, Any] = {"query": query, "top_k": top_k}
        if scope_record_ids is not None:
            arguments["scope_record_ids"] = list(scope_record_ids)
        return self.call(PRIMITIVE_SEMANTIC, **arguments)


# ---------------------------------------------------------------------------
# Sandboxed execution of CompilerLM programs (Docker)
# ---------------------------------------------------------------------------

def _json_safe(value: Any) -> Any:
    """Convert common Python results to JSON-compatible values."""
    try:
        json.dumps(value, ensure_ascii=False, allow_nan=False)
        return value
    except (TypeError, ValueError):
        pass
    if hasattr(value, "to_dict"):
        try:
            converted = value.to_dict(orient="records")
        except TypeError:
            converted = value.to_dict()
        return _json_safe(converted)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    return str(value)


def _evidence_list(value: Any) -> list[dict[str, Any]]:
    value = _json_safe(value)
    if isinstance(value, Mapping):
        return [dict(value)]
    if isinstance(value, list):
        return [dict(item) if isinstance(item, Mapping) else {"value": item} for item in value]
    return [{"value": value}]


def _has_substantive_evidence(items: Sequence[Mapping[str, Any]]) -> bool:
    ignored = {"record_id", "source_record_ids", "provenance"}

    def contains_value(value: Any) -> bool:
        if value is None:
            return False
        if isinstance(value, str):
            return bool(value.strip())
        if isinstance(value, Mapping):
            return any(contains_value(item) for key, item in value.items() if str(key) not in ignored)
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            return any(contains_value(item) for item in value)
        return True

    return any(contains_value(item) for item in items)


def _runtime_rows(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Give every record a ``metadata.runtime_path`` inside the sandbox."""
    rows = []
    for index, original in enumerate(records):
        row = dict(original)
        metadata = dict(row.get("metadata") or {})
        suffix = str(metadata.get("suffix", "")).casefold()
        if not re.fullmatch(r"\.[a-z0-9]{1,12}", suffix):
            suffix = ".txt"
        record_name = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(row.get("record_id", "record")))
        metadata["runtime_path"] = f"/work/sources/{index:06d}_{record_name}{suffix}"
        row["metadata"] = metadata
        rows.append(row)
    return rows


def _runtime_payload_rows(records: Sequence[Mapping[str, Any]], runtime_rows: Sequence[Mapping[str, Any]]
                          ) -> list[dict[str, Any]]:
    """Drop host paths; file-backed records are read from their runtime_path instead of inline text."""
    rows = []
    for original, runtime in zip(records, runtime_rows):
        row = dict(runtime)
        source_path = Path(str(dict(original.get("metadata") or {}).get("absolute_path", "")))
        runtime_metadata = dict(row.get("metadata") or {})
        runtime_metadata.pop("absolute_path", None)
        row["metadata"] = runtime_metadata
        if source_path.is_file():
            row["text"] = ""
            row.pop("content", None)
        rows.append(row)
    return rows


def _runtime_safe_value(value: Any, runtime_rows: Sequence[Mapping[str, Any]]) -> Any:
    """Remove host paths and attach sandbox runtime paths throughout a JSON value."""
    runtime_by_id = {
        str(row.get("record_id")): str((row.get("metadata") or {}).get("runtime_path", "")) for row in runtime_rows
    }

    def sanitize(item: Any) -> Any:
        if isinstance(item, Mapping):
            result = {str(key): sanitize(nested) for key, nested in item.items() if str(key) != "absolute_path"}
            runtime_path = runtime_by_id.get(str(item.get("record_id", "")), "")
            if runtime_path:
                metadata = result.get("metadata", {})
                metadata = dict(metadata) if isinstance(metadata, Mapping) else {}
                metadata["runtime_path"] = runtime_path
                metadata.pop("absolute_path", None)
                result["metadata"] = metadata
            return result
        if isinstance(item, (list, tuple)):
            return [sanitize(nested) for nested in item]
        return item

    return sanitize(value)


# Runs inside the container. Primitive calls from the program are brokered back to
# the host through request/response files in /work/calls.
_SANDBOX_WORKER = r"""
import json
import os
import time
import traceback
import uuid

WORK = "/work"

class PrimitiveTools:
    available = ("lexical", "relational", "semantic")

    def call(self, name, **arguments):
        request_id = uuid.uuid4().hex
        pending = os.path.join(WORK, "calls", request_id + ".pending")
        request = os.path.join(WORK, "calls", request_id + ".request.json")
        response = os.path.join(WORK, "calls", request_id + ".response.json")
        with open(pending, "w", encoding="utf-8") as handle:
            json.dump({"name": name, "arguments": arguments}, handle)
        os.replace(pending, request)
        deadline = time.monotonic() + 60
        while not os.path.exists(response):
            if time.monotonic() > deadline:
                raise RuntimeError("Primitive tool broker timed out.")
            time.sleep(0.02)
        with open(response, encoding="utf-8") as handle:
            return json.load(handle)

    def relational(self, query, scope_record_ids=None):
        arguments = {"query": query}
        if scope_record_ids is not None:
            arguments["scope_record_ids"] = list(scope_record_ids)
        return self.call("relational", **arguments)

    def lexical(self, query, top_k, scope_record_ids=None):
        arguments = {"query": query, "top_k": top_k}
        if scope_record_ids is not None:
            arguments["scope_record_ids"] = list(scope_record_ids)
        return self.call("lexical", **arguments)

    def semantic(self, query, top_k, scope_record_ids=None):
        arguments = {"query": query, "top_k": top_k}
        if scope_record_ids is not None:
            arguments["scope_record_ids"] = list(scope_record_ids)
        return self.call("semantic", **arguments)

def json_safe(value):
    try:
        json.dumps(value, ensure_ascii=False, allow_nan=False)
        return value
    except (TypeError, ValueError):
        pass
    if hasattr(value, "to_dict"):
        try:
            return json_safe(value.to_dict(orient="records"))
        except TypeError:
            return json_safe(value.to_dict())
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return str(value)

with open(os.path.join(WORK, "payload.json"), encoding="utf-8") as handle:
    payload = json.load(handle)

namespace = {
    "__name__": "__adaptive_evidence_program__",
    "task": payload["task"],
    "source_records": payload["source_records"],
    "accumulated_evidence": payload["accumulated_evidence"],
    "profile": payload["profile"],
    "tools": PrimitiveTools(),
}
try:
    exec(
        compile(payload["code"], "<adaptive-evidence-program>", "exec"),
        namespace,
    )
    if "result" not in namespace:
        raise ValueError("Generated Python must assign its output to result.")
    envelope = {"status": "SUCCESS", "result": json_safe(namespace["result"])}
except BaseException as exc:
    envelope = {
        "status": "FAILURE",
        "error_type": type(exc).__name__,
        "error_msg": str(exc),
        "traceback": traceback.format_exc(),
    }
with open(os.path.join(WORK, "output.json"), "w", encoding="utf-8") as handle:
    json.dump(envelope, handle, ensure_ascii=False, allow_nan=False)
"""


def execute_unrestricted_program(
    *,
    code: str,
    task: str,
    source_records: Sequence[Mapping[str, Any]],
    accumulated_evidence: Sequence[Mapping[str, Any]],
    profile: Mapping[str, Any],
    tools: PrimitiveToolbox,
    timeout_seconds: int = 90,
) -> list[dict[str, Any]]:
    """Run a CompilerLM program in a disposable, network-less Docker container.

    The program sees ``task``, ``source_records``, ``accumulated_evidence``,
    ``profile`` and ``tools``, may import any installed package, and must assign
    its evidence to ``result``. Limits come from the SYNTHESIS_DOCKER_* variables.
    """
    configured_timeout = os.getenv("SYNTHESIS_DOCKER_TIMEOUT_SECONDS", "").strip()
    if configured_timeout:
        try:
            timeout_seconds = int(configured_timeout)
        except ValueError as exc:
            raise ValueError("SYNTHESIS_DOCKER_TIMEOUT_SECONDS must be a positive integer.") from exc
    if timeout_seconds <= 0:
        raise ValueError("SYNTHESIS_DOCKER_TIMEOUT_SECONDS must be a positive integer.")
    docker_cpus = os.getenv("SYNTHESIS_DOCKER_CPUS", "1").strip()
    docker_memory = os.getenv("SYNTHESIS_DOCKER_MEMORY", "768m").strip()
    docker_pids_limit = os.getenv("SYNTHESIS_DOCKER_PIDS_LIMIT", "128").strip()
    docker_tmpfs = os.getenv("SYNTHESIS_DOCKER_TMPFS", "64m").strip()
    if not all((docker_cpus, docker_memory, docker_pids_limit, docker_tmpfs)):
        raise ValueError("Synthesis Docker resource limits cannot be empty.")
    runtime_rows = _runtime_rows(source_records)
    runtime_evidence = _runtime_safe_value(accumulated_evidence, runtime_rows)
    runtime_profile = _runtime_safe_value(profile, runtime_rows)
    configured_root = os.getenv("SYNTHESIS_WORK_ROOT", "").strip()
    work_root = (Path(configured_root).expanduser() if configured_root
                 else Path.cwd() / "outputs" / "synthesis_runtime").resolve()
    work_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="adaptive-code-synthesis-", dir=work_root) as temporary:
        work = Path(temporary)
        calls = work / "calls"
        sources = work / "sources"
        calls.mkdir()
        sources.mkdir()
        for original, row in zip(source_records, runtime_rows):
            path = work / str(row["metadata"]["runtime_path"]).removeprefix("/work/")
            source_path = Path(str(dict(original.get("metadata") or {}).get("absolute_path", "")))
            if source_path.is_file():
                shutil.copy2(source_path, path)
            else:
                path.write_text(str(row.get("text", "")), encoding="utf-8")
        (work / "payload.json").write_text(
            json.dumps(
                {
                    "code": code,
                    "task": task,
                    "source_records": _runtime_payload_rows(source_records, runtime_rows),
                    "accumulated_evidence": runtime_evidence,
                    "profile": runtime_profile,
                },
                ensure_ascii=False,
                allow_nan=False,
            ),
            encoding="utf-8",
        )
        (work / "worker.py").write_text(_SANDBOX_WORKER, encoding="utf-8")
        docker_command = ["sudo", "-n", "docker"] if os.getenv("SYNTHESIS_DOCKER_USE_SUDO", "0") == "1" else ["docker"]
        command = [
            *docker_command, "run", "--rm",
            "--name", "adaptive-synthesis-" + uuid.uuid4().hex[:12],
            "--network", "none",
            "--read-only",
            "--cpus", docker_cpus,
            "--memory", docker_memory,
            "--pids-limit", docker_pids_limit,
            "--tmpfs", f"/tmp:rw,nosuid,size={docker_tmpfs}",
            "-e", "HOME=/tmp",
            "-e", "XDG_CACHE_HOME=/tmp/.cache",
            "-v", f"{work}:/work:rw",
            "-w", "/work",
            os.getenv("SYNTHESIS_DOCKER_IMAGE", "python:3.11-slim"),
            "python", "worker.py",
        ]
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        processed: set[Path] = set()
        deadline = time.monotonic() + timeout_seconds
        while process.poll() is None:
            if time.monotonic() > deadline:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                raise RuntimeError("Generated Python exceeded its execution timeout.")
            for request_path in calls.glob("*.request.json"):
                if request_path in processed:
                    continue
                processed.add(request_path)
                try:
                    request = json.loads(request_path.read_text(encoding="utf-8"))
                    response = tools.call(request["name"], **request["arguments"])
                except BaseException as exc:
                    response = {"status": "FAILURE", "error_type": type(exc).__name__, "error_msg": str(exc),
                                "content": []}
                response_path = request_path.with_name(request_path.name.replace(".request.json", ".response.json"))
                response_path.write_text(json.dumps(_json_safe(response), ensure_ascii=False, allow_nan=False),
                                         encoding="utf-8")
            time.sleep(0.02)
        stdout, stderr = process.communicate()
        output_path = work / "output.json"
        if process.returncode != 0 or not output_path.exists():
            raise RuntimeError(
                "Generated Python container failed: " + (stderr.strip()[-3000:] or stdout.strip()[-3000:]))
        envelope = json.loads(output_path.read_text(encoding="utf-8"))
        if envelope.get("status") != "SUCCESS":
            raise RuntimeError(
                f"{envelope.get('error_type')}: {envelope.get('error_msg')}\n"
                f"{str(envelope.get('traceback', ''))[-2500:]}"
            )
        return _evidence_list(envelope.get("result"))


# ---------------------------------------------------------------------------
# RECAST router
# ---------------------------------------------------------------------------

def compact_router_state_payload(
    *,
    round_index: int,
    evidence: list[dict[str, Any]],
    feedback_history: list[dict[str, Any]],
) -> dict[str, Any]:
    """Later-round router input: only the state produced since the previous round."""
    latest_feedback = feedback_history[-1:] if feedback_history else []
    new_evidence_count = 0
    if latest_feedback:
        result = latest_feedback[0].get("result", {})
        if isinstance(result, Mapping):
            try:
                new_evidence_count = max(0, int(result.get("new_evidence_count", 0)))
            except (TypeError, ValueError):
                new_evidence_count = 0
    new_evidence = evidence[-new_evidence_count:] if new_evidence_count else []
    retained_ids = sorted({
        str(record_id)
        for item in evidence
        if isinstance(item, Mapping)
        for record_id in item.get("source_record_ids", [])
    })
    return {
        "round": round_index,
        "state_mode": "compact_delta",
        "instruction": (
            "Use the unchanged task and metadata_profile from round 0 "
            "together with the complete preceding conversation. This "
            "message contains only the latest state update."
        ),
        "new_evidence": new_evidence,
        "retained_evidence_summary": {"count": len(evidence), "source_record_ids": retained_ids},
        "latest_execution_feedback": latest_feedback,
    }


def compact_trace(trace: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One summary line per round of a router trace."""
    summary = []
    for item in trace:
        action = item.get("action", {})
        if not isinstance(action, Mapping):
            action = {}
        results = item.get("results", [])
        feedback = results[0].get("content", {}) if results and isinstance(results[0], Mapping) else {}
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
            "accepted_evidence_count": item.get("accepted_evidence_count"),
        })
    return summary


class AdaptiveContextRouter:
    """RECAST: the RouterLM constructs evidence; CompilerLM writes programs; AnswerLM answers.

    Each round the RouterLM returns one action:
      * CALL_PRIMITIVE  relational (SQL), lexical (BM25) or semantic retrieval;
      * SYNTHESIZE      a specification that CompilerLM implements as a Python program
                        executed in the Docker sandbox;
      * ACCEPT_CONTEXT  the retained evidence is sufficient.
    Successful results with valid source IDs are retained (bounded by
    ``max_evidence_chars``); the AnswerLM answers from the retained evidence only.
    """

    router_prompt = ROUTER_PROMPT

    def __init__(
        self,
        *,
        router_llm: Any,
        compiler_llm: Any,
        answer_llm: Any,
        retriever: Retriever,
        max_router_rounds: int = 8,
        max_repairs: int = 1,
        max_evidence_chars: int = 14_000,
        synthesis_sample_records: int = 5,
        compact_router_state: bool = True,
    ) -> None:
        self.router_llm = router_llm
        self.compiler_llm = compiler_llm
        self.answer_llm = answer_llm
        self.retriever = retriever
        self.max_router_rounds = max_router_rounds
        self.max_repairs = max_repairs
        self.max_evidence_chars = max_evidence_chars
        self.synthesis_sample_records = synthesis_sample_records
        self.compact_router_state = compact_router_state

        self.available_primitives = {PRIMITIVE_RELATIONAL, PRIMITIVE_LEXICAL}
        if retriever.embedding_model is not None:
            self.available_primitives.add(PRIMITIVE_SEMANTIC)
        self.profile = build_metadata_profile(retriever)
        self.profile["available_primitives"] = sorted(self.available_primitives)
        self.profile["code_runtime"] = os.environ.get("SYNTHESIS_RUNTIME_DESCRIPTION", "Python 3.11 standard library only")
        self.tools = PrimitiveTools(retriever, self.profile)
        self.reset_task_state()

    def reset_task_state(self) -> None:
        self.trace: list[dict[str, Any]] = []
        self.evidence: list[dict[str, Any]] = []
        self.feedback_history: list[dict[str, Any]] = []
        self._evidence_fingerprints: set[str] = set()
        self.router_validation_events: list[dict[str, Any]] = []
        self._last_router_validation_event: dict[str, Any] = {}
        self.synthesizer_requests = 0
        self.synthesizer_model_calls = 0
        self.tools.reset_counts()

    # -- router input and action validation ------------------------------
    def _router_input(self, task: str, round_index: int) -> str:
        if self.compact_router_state and round_index > 0:
            value = compact_router_state_payload(
                round_index=round_index, evidence=self._bounded_evidence(), feedback_history=self.feedback_history)
        else:
            value = {
                "task": task,
                "round": round_index,
                "metadata_profile": self.profile,
                "accumulated_evidence": self._bounded_evidence(),
                "execution_feedback_history": self.feedback_history[-4:],
            }
        return json.dumps(value, ensure_ascii=False, indent=2)

    def _validate_router_action(self, value: Any) -> dict[str, Any]:
        return validate_router_action(value, available_primitives=self.available_primitives)

    def _call_json(self, model: Any, *, system_prompt: str, user_prompt: str, validator: Any,
                   max_tokens: int) -> tuple[dict[str, Any], str]:
        """Call a model for one JSON object; repair invalid output up to ``max_repairs`` times."""
        candidate = model.complete(system_prompt=system_prompt, user_prompt=user_prompt, temperature=0.0,
                                   max_tokens=max_tokens)
        raw_attempts: list[str] = []
        validation_errors: list[str] = []
        for attempt in range(self.max_repairs + 1):
            raw_attempts.append(candidate)
            try:
                value = validator(extract_json(candidate))
            except Exception as exc:
                validation_errors.append(str(exc))
                if attempt == self.max_repairs:
                    self._record_validation(False, attempt, validation_errors, raw_attempts)
                    raise RuntimeError(f"Could not obtain valid JSON: {exc}") from exc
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
            self._record_validation(True, attempt, validation_errors, raw_attempts)
            return value, candidate
        raise AssertionError("unreachable router validation state")

    def _record_validation(self, success: bool, repairs: int, errors: list[str], attempts: list[str]) -> None:
        event = {"success": success, "repair_count": repairs, "validation_errors": errors, "raw_attempts": attempts}
        self._last_router_validation_event = event
        self.router_validation_events.append(event)

    # -- evidence ---------------------------------------------------------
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
        """Drop duplicate representations (text that equals parsed content) and scores."""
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
        """Add new, de-duplicated items to the evidence until the size budget is reached."""
        items = content if isinstance(content, list) else [content]
        added = 0
        for item in items:
            item = self._compact_evidence_item(item)
            fingerprint = json.dumps(item, ensure_ascii=False, sort_keys=True, default=str)
            if fingerprint in self._evidence_fingerprints:
                continue
            candidate = {"origin": origin, "content": item, "source_record_ids": source_record_ids(item)}
            encoded = json.dumps(candidate, ensure_ascii=False, default=str)
            current_size = sum(len(json.dumps(value, ensure_ascii=False, default=str)) for value in self.evidence)
            if self.evidence and current_size + len(encoded) > self.max_evidence_chars:
                break
            self._evidence_fingerprints.add(fingerprint)
            self.evidence.append(candidate)
            added += 1
        return added

    @staticmethod
    def _feedback_summary(feedback: Mapping[str, Any]) -> dict[str, Any]:
        """Execution feedback shown to the router (evidence itself is retained separately)."""
        keys = ("status", "tool", "tool_name", "record_count", "returned_count", "total_matches", "truncated",
                "source_record_ids", "fields_returned", "diagnostics", "error_type", "error_msg", "elapsed_ms",
                "new_evidence_count")
        return {key: feedback[key] for key in keys if key in feedback}

    # -- code synthesis -----------------------------------------------------
    def _synthesis_samples(self) -> list[dict[str, Any]]:
        """Up to ``synthesis_sample_records`` evenly spaced records, with sandbox paths."""
        rows = self.tools.rows
        if not rows:
            return []
        if len(rows) <= self.synthesis_sample_records:
            indices = list(range(len(rows)))
        elif self.synthesis_sample_records == 1:
            indices = [len(rows) // 2]
        else:
            indices = [round(index * (len(rows) - 1) / (self.synthesis_sample_records - 1))
                       for index in range(self.synthesis_sample_records)]
        runtime_by_id = {str(row.get("record_id")): row for row in _runtime_rows(rows)}
        samples = []
        for index in indices:
            value = dict(rows[index])
            if len(str(value.get("text", ""))) > 1200:
                value["text"] = str(value["text"])[:1200]
                value["sample_truncated"] = True
            runtime = runtime_by_id.get(str(value.get("record_id")))
            if runtime is not None:
                metadata = dict(value.get("metadata") or {})
                metadata.pop("absolute_path", None)
                metadata["runtime_path"] = runtime["metadata"]["runtime_path"]
                value["metadata"] = metadata
            samples.append(value)
        return samples

    def _recent_synthesis_attempts(self, *, limit: int = 2) -> list[dict[str, Any]]:
        attempts = []
        for item in reversed(self.trace):
            action = item.get("action")
            if not (isinstance(action, Mapping) and action.get("action") == ACTION_SYNTHESIZE
                    and action.get("level") == SYNTHESIS_CODE):
                continue
            results = item.get("results", [])
            feedback = results[0].get("content", {}) if results and isinstance(results[0], Mapping) else {}
            attempts.append({
                "router_specification": action,
                "program": item.get("synthesized_program"),
                "status": feedback.get("status") if isinstance(feedback, Mapping) else None,
                "error_msg": feedback.get("error_msg") if isinstance(feedback, Mapping) else None,
            })
            if len(attempts) >= limit:
                break
        return list(reversed(attempts))

    def _synthesize(self, task: str, action: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        """CompilerLM writes a program for the router's specification; it runs in the sandbox."""
        del task  # the compiler sees only the router's specification, never the task
        self.synthesizer_requests += 1
        calls_before = getattr(self.compiler_llm, "calls", None)
        started = time.monotonic()
        try:
            program, raw = self._call_json(
                self.compiler_llm,
                system_prompt=CODE_COMPILER_PROMPT,
                user_prompt=json.dumps(
                    {
                        "router_specification": action,
                        "metadata_profile": self.profile,
                        "bounded_source_samples": self._synthesis_samples(),
                        "accumulated_evidence": self._bounded_evidence(),
                        "recent_execution_feedback": self.feedback_history[-2:],
                        "previous_code_attempts": self._recent_synthesis_attempts(),
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                validator=validate_code_program,
                max_tokens=int(os.getenv("TRAJECTORY_COMPILER_MAX_TOKENS", "5000")),
            )
            emitted = execute_unrestricted_program(
                code=program["code"],
                task=json.dumps(action, ensure_ascii=False),
                source_records=self.tools.rows,
                accumulated_evidence=self._bounded_evidence(),
                profile=self.profile,
                tools=PrimitiveToolbox(self.tools),
            )
            ids = source_record_ids(emitted)
            unknown_ids = sorted(set(ids) - {str(row.get("record_id")) for row in self.tools.rows})
            if not _has_substantive_evidence(emitted):
                status, error_msg = "EMPTY", "Generated code emitted no substantive evidence."
            elif not ids:
                status, error_msg = "FAILURE", "Generated code emitted evidence without source_record_ids."
            elif unknown_ids:
                status, error_msg = "FAILURE", f"Generated code cited unknown source IDs: {unknown_ids}"
            else:
                status, error_msg = "SUCCESS", None
            ok = status == "SUCCESS"
            feedback = {
                "status": status,
                "tool": "synthesized_code",
                "tool_name": program["name"],
                "synthesis_level": SYNTHESIS_CODE,
                "content": emitted if ok else [],
                "results": emitted if ok else [],
                "record_count": len(emitted) if ok else 0,
                "returned_count": len(emitted) if ok else 0,
                "total_matches": len(emitted) if ok else 0,
                "truncated": False,
                "source_record_ids": ids,
                "fields_returned": sorted({str(key) for item in emitted for key in item}),
                "diagnostics": {"description": program["description"]},
                "error_msg": error_msg,
                "raw_synthesizer_output": raw,
            }
        except BaseException as exc:
            program = {"name": "code_synthesis_failed", "description": str(action.get("required_output", "")),
                       "code": ""}
            feedback = {
                "status": "FAILURE",
                "tool": "synthesized_code",
                "tool_name": program["name"],
                "synthesis_level": SYNTHESIS_CODE,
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
        calls_after = getattr(self.compiler_llm, "calls", None)
        if isinstance(calls_before, int) and isinstance(calls_after, int):
            self.synthesizer_model_calls += calls_after - calls_before
        else:
            self.synthesizer_model_calls += 1
        feedback["elapsed_ms"] = round((time.monotonic() - started) * 1000, 3)
        return program, feedback

    # -- answer and full loop ----------------------------------------------
    def _answer(self, task: str) -> str:
        """The AnswerLM answers from the task, the source contract and the retained evidence."""
        source_contract = {
            "description": self.profile.get("description"),
            "representation": self.profile.get("representation"),
            "fields": self.profile.get("fields"),
        }
        return self.answer_llm.complete(
            system_prompt=EXECUTOR_PROMPT,
            user_prompt=json.dumps(
                {"task": task, "source_contract": source_contract, "accepted_evidence": self._bounded_evidence()},
                ensure_ascii=False,
                indent=2,
            ),
            temperature=0.0,
            max_tokens=int(os.getenv("TRAJECTORY_EXECUTOR_MAX_TOKENS", "800")),
        ).strip()

    def _working_memory(self, termination: str) -> dict[str, Any]:
        return {
            "metadata_profile": self.profile,
            "accepted_evidence_count": len(self.evidence),
            "termination": termination,
            "primitive_calls": {name: int(self.tools.call_counts[name]) for name in sorted(PRIMITIVES)},
            "synthesizer_requests": self.synthesizer_requests,
            "synthesizer_model_calls": self.synthesizer_model_calls,
        }

    def run(self, task: str) -> AgentOutput:
        """Run the full RECAST loop for one task with ``router_llm`` as the RouterLM."""
        self.reset_task_state()
        for round_index in range(self.max_router_rounds):
            router_input = self._router_input(task, round_index)
            action, raw_action = self._call_json(
                self.router_llm,
                system_prompt=self.router_prompt,
                user_prompt=router_input,
                validator=self._validate_router_action,
                max_tokens=int(os.getenv("TRAJECTORY_ROUTER_MAX_TOKENS", "1600")),
            )
            trace_item: dict[str, Any] = {
                "round": round_index,
                "router_input": json.loads(router_input),
                "router_output": raw_action,
                "action": action,
                "program": {"operations": [{"op": action["action"].lower(),
                                            **{key: value for key, value in action.items() if key != "action"}}]},
                "results": [],
                "router_validation": dict(self._last_router_validation_event),
            }
            if action["action"] == ACTION_ACCEPT:
                trace_item["accepted_evidence_count"] = len(self.evidence)
                self.trace.append(trace_item)
                return AgentOutput(answer=self._answer(task), working_memory=self._working_memory("router_accept"),
                                   trace=self.trace)
            program = None
            if action["action"] == ACTION_CALL_PRIMITIVE:
                feedback = self.tools.execute(action["primitive"], action["arguments"])
                kind, origin = "primitive", action["primitive"]
            else:
                program, feedback = self._synthesize(task, action)
                trace_item["synthesized_program"] = program
                kind, origin = "synthesize", str((program or {}).get("name", "synthesized_program"))
            added = self._retain(feedback.get("content", []), origin=origin) if feedback["status"] == "SUCCESS" else 0
            feedback["new_evidence_count"] = added
            trace_item["results"].append(dataclasses.asdict(TemporaryResult(id=new_id("result"), kind=kind,
                                                                            content=feedback)))
            self.feedback_history.append({"round": round_index, "action": action,
                                          "result": self._feedback_summary(feedback)})
            self.trace.append(trace_item)
        self.trace.append({
            "round": self.max_router_rounds,
            "action": {"action": ACTION_ACCEPT, "reason": "router round budget exhausted"},
            "program": {"operations": [{"op": ACTION_ACCEPT.lower(), "reason": "router round budget exhausted"}]},
            "results": [],
            "accepted_evidence_count": len(self.evidence),
            "automatic_budget_termination": True,
        })
        return AgentOutput(answer=self._answer(task), working_memory=self._working_memory("max_router_rounds"),
                           trace=self.trace)
