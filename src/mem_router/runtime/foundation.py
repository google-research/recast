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

"""
mem_router.runtime.foundation.py

Compact multi-round context-management framework.

Small router LLM:
    Access -> Abstract -> Maintain -> ... -> Stop

Large execution LLM:
    Receives the original task, persistent working memory, and the latest
    unincorporated result, then produces the final answer.

Python 3.10+
Requires scikit-learn for local TF-IDF semantic retrieval.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
import hashlib
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Protocol, Sequence

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine_similarity


ROUTER_SYSTEM_PROMPT = """
You are a router that prepares evidence for a larger execution model.
Do not answer the task. Return one JSON program per round.

Inputs:
- task: original task
- working_memory: compact persistent facts
- latest_results: previous operation results
- operation_history: compact earlier metadata

Decision policy:
1. Inspect when the data format or useful fields are unclear.
2. Access evidence:
   - exact/semantic/hybrid for a small set of relevant passages;
   - exhaustive when the answer requires complete coverage or computation.
3. Synthesize only for deterministic computation over stored exhaustive Access results; do not use it for ordinary semantic comparison or multi-hop QA over retrieved passages.
4. Abstract for semantic compression; Maintain for compact persistent state.
5. Stop only when the evidence directly supports the final answer.

Core rules:
- Preserve the task's exact entity, metric, relation, scope, and output format.
- Do not invent field names or substitute a different concept.
- If Access diagnostics show missing required evidence, revise Access.
- If an Access attempt repeats an earlier query, mode, and breadth and returns the same evidence, change the query, mode, or breadth before trying again.
- Exhaustive Access gathers evidence; Synthesize performs computation.
- A Synthesize result with status "ok" is valid even when its value is 0,
  false, an empty string, or an empty collection. Do not retry only because
  the result is empty; retry only for failed status or a clear semantic error.
- For relative time expressions such as this year, last year, today, or
  recently, ground them in observed_temporal_metadata from the offline
  context. Do not use the machine clock unless the task explicitly concerns
  the actual runtime date.
- For computations, name the requested target entity and metric explicitly.
  Do not replace them with generic words such as rows, entries, or records.
- For entity computations, use all visible representations and deduplicate by
  a stable identifier when appropriate.

Operations:

Inspect:
{"op":"inspect","strategy":"diverse|random|head_tail|length_stratified",
 "k":1-20,"purpose":"..."}

Access:
{"op":"access","mode":"exact|semantic|hybrid|exhaustive",
 "query":"...","keywords":["optional entity or phrase", "..."],
 "top_k":1-20,"required_cues":[],
 "evidence_format":"structured|text","extract_fields":[],
 "conditions":[],"max_returned_records":1-500}
For exact Access, provide keywords as complete entity names or phrases when
possible. When the corpus may be large or the query is ambiguous, avoid
top_k=1 unless one uniquely matching passage is strongly expected; retrieve
enough candidates to resolve ambiguity without flooding the next model.

Synthesize:
{"op":"synthesize","name":"...","source_result_ids":["..."],
 "capability_gap":"...","specification":"...","parameters":{},
 "reason":"..."}
Synthesize source_result_ids must refer only to exhaustive Access results.
For semantic comparison or multi-hop QA over a small retrieved set, normally
Stop when evidence is sufficient, or Abstract when compression is needed.

Abstract:
{"op":"abstract",
 "abstraction_type":"current_state|preferences|constraints|summary|event_history|custom",
 "source_refs":["..."],"focus":"...",
 "output_format":"text|key_value|json",
 "custom_instruction":"required only for custom"}

Maintain:
{"op":"maintain","mode":"write|overwrite|merge|invalidate",
 "target":"dot.separated.path","content":null,"reason":"..."}
Use Maintain when useful information must persist beyond the temporary
latest-result window or be combined with later evidence.
In an interactive environment, one router episode prepares one executor
action. After that action, all temporary Inspect, Access, Abstract, and
Synthesize results expire. Only working-memory entries written with Maintain
persist across environment steps. The raw action-observation history remains
available for future Access, so store only compact task state that will be
useful after the next action.

Stop:
{"op":"stop","reason":"..."}

Return JSON only in this form:
{"reasoning_summary":"brief next-step rationale",
 "operations":[<one to four operations from the schemas above>]}
"""


ABSTRACTION_SYSTEM_PROMPT = """
You compress supplied operation results for later reasoning.

Follow the requested abstraction_type, focus, output_format, and optional
custom_instruction. Preserve all task-relevant entities, relations, numbers,
dates, qualifiers, comparisons, negations, and uncertainty. Do not introduce
facts that are not supported by the sources, and do not silently choose among
multiple plausible values.

Return JSON only:
{
  "content": <text, object, or list matching output_format>,
  "source_ids": ["source result id", "..."],
  "preserved_facts": ["brief task-relevant fact", "..."],
  "uncertainties": ["remaining ambiguity or missing evidence", "..."]
}
""".strip()


OPERATOR_SYNTHESIS_SYSTEM_PROMPT = """
You generate one Python transformation for a context-management system.

Use the supplied original task, router specification, schema signatures,
representative records, and observed temporal metadata. The function runs on
already-parsed JSON-compatible trajectory objects.

The original_task is authoritative. The router specification is a proposed
plan and may omit necessary semantics. Preserve the exact entity, metric,
relation, uniqueness requirement, temporal condition, scope, and output format
requested by the original task.

For relative temporal expressions such as "this year", "last year", "today",
or "recently":
- use observed_temporal_metadata from the offline context;
- prefer explicit current/environment timestamps when present;
- otherwise infer from the most relevant repeated timestamp field;
- do not use datetime.now(), date.today(), time.time(), or the machine clock
  unless the task explicitly asks about the actual runtime date;
- when the reference remains ambiguous, make the assumption explicit and use
  a router-provided parameter when available.

Return JSON only:
{
  "name": "snake_case_name",
  "description": "one sentence",
  "target_entity": "requested entity or value",
  "representations_used": ["relevant schema representation", "..."],
  "aggregation_semantics": "brief description of how representations combine",
  "code": "def transform(records, params):\n    ...",
  "assumptions": ["..."]
}

Required interface:
    def transform(records, params):
        ...

Inputs:
- records: complete JSON-compatible parsed evidence;
- params: JSON-compatible router parameters.

Output:
- one JSON-compatible value.

Rules:
- Ordinary Python and standard-library imports are allowed.
- Keep deterministic tasks deterministic.
- Do not mutate supplied records unless necessary.
- Keep the implementation compact.
- If the router specification conflicts with original_task, follow
  original_task.
- Before writing code, identify the requested target entity and all relevant
  schema representations of it. State how those representations combine.
- Use that declaration in the implementation; do not count containers or
  source records when the task asks for the entities they contain.
- Do not assume the router named every relevant representation.
- Return the exact transform source inside the JSON code field.
"""


EXECUTION_SYSTEM_PROMPT = """
You are the large execution model.

Answer the original task using the supplied working memory and latest
unincorporated results. Do not mention the internal router or memory system.
Do not claim facts unsupported by the supplied context. If necessary
information is missing, state what is missing.
""".strip()


REPAIR_PROMPT = """
Your previous router output was invalid.
Return a corrected JSON object only:
{{"reasoning_summary":"brief rationale","operations":[{{"op":"..."}}]}}
Use the exact operation fields shown in the system prompt.

Validation errors:
{errors}

Invalid output:
{output}
""".strip()


class ChatModel(Protocol):
    def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 1500,
    ) -> str:
        ...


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

    input_tokens = read_int(
        "prompt_tokens",
        "input_tokens",
        "prompt_token_count",
        "input_token_count",
    )
    output_tokens = read_int(
        "completion_tokens",
        "output_tokens",
        "completion_token_count",
        "output_token_count",
    )
    total_tokens = read_int(
        "total_tokens",
        "total_token_count",
    )

    if input_tokens is None and output_tokens is None and total_tokens is None:
        return None

    if input_tokens is None:
        input_tokens = max(0, (total_tokens or 0) - (output_tokens or 0))
    if output_tokens is None:
        output_tokens = max(0, (total_tokens or 0) - input_tokens)
    if total_tokens is None:
        total_tokens = input_tokens + output_tokens
    elif total_tokens > input_tokens + output_tokens:
        # Preserve provider-billed tokens not broken out separately, such as
        # hidden reasoning tokens, by accounting them with output usage.
        output_tokens += total_tokens - (input_tokens + output_tokens)
    else:
        total_tokens = input_tokens + output_tokens

    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }



class OpenAICompatibleChatModel:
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
        include_temperature = os.getenv(
            "LLM_INCLUDE_TEMPERATURE",
            "1",
        ).strip().casefold() not in {"0", "false", "no", "off"}
        return cls(
            **values,  # type: ignore[arg-type]
            include_temperature=include_temperature,
            reasoning_effort=os.getenv("LLM_REASONING_EFFORT"),
            max_retries=int(os.getenv("LLM_MAX_RETRIES", "4")),
            retry_base_seconds=float(
                os.getenv("LLM_RETRY_BASE_SECONDS", "2")
            ),
        )

    def complete(self, *, system_prompt: str, user_prompt: str, temperature: float = 0.0, max_tokens: int = 1500) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": max_tokens,
        }
        if self.include_temperature:
            payload["temperature"] = temperature
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        if self.enable_thinking is not None:
            payload["chat_template_kwargs"] = {
                "enable_thinking": self.enable_thinking
            }
        retryable_statuses = {429, 500, 502, 503, 504}
        for attempt in range(self.max_retries + 1):
            request = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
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
                break
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                if (
                    exc.code not in retryable_statuses
                    or attempt >= self.max_retries
                ):
                    raise RuntimeError(
                        f"LLM HTTP error {exc.code}: {body}"
                    ) from exc

                retry_after = exc.headers.get("Retry-After")
                delay: Optional[float] = None
                if retry_after:
                    try:
                        delay = float(retry_after)
                    except ValueError:
                        delay = None
                if delay is None:
                    match = re.search(
                        r'"retryDelay"\s*:\s*"([0-9.]+)s"',
                        body,
                    )
                    if match is None:
                        match = re.search(
                            r"retry in\s+([0-9.]+)s",
                            body,
                            flags=re.IGNORECASE,
                        )
                    if match is not None:
                        delay = float(match.group(1))
                if delay is None:
                    delay = self.retry_base_seconds * (2**attempt)
                time.sleep(min(60.0, max(0.0, delay) + 0.25))
            except urllib.error.URLError as exc:
                if attempt >= self.max_retries:
                    raise RuntimeError(
                        f"LLM connection error: {exc}"
                    ) from exc
                delay = self.retry_base_seconds * (2**attempt)
                time.sleep(min(60.0, max(0.0, delay)))
        else:  # pragma: no cover - loop always breaks or raises
            raise RuntimeError("LLM request exhausted retries.")

        usage = data.get("usage")
        self.last_usage = normalize_provider_usage(usage)

        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"Unexpected LLM response: {data}") from exc



class EmbeddingModel(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        ...


class OpenAICompatibleEmbeddingModel:
    """Minimal OpenAI-compatible embeddings client."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str,
        timeout_seconds: int = 120,
    ) -> None:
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
            raise RuntimeError(
                "Missing embedding configuration: " + ", ".join(missing)
            )
        return cls(
            model=model,
            api_key=api_key,
            base_url=base_url,
        )

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        payload = {
            "model": self.model,
            "input": list(texts),
        }
        request = urllib.request.Request(
            f"{self.base_url}/embeddings",
            data=json.dumps(payload).encode("utf-8"),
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
                f"Embedding HTTP error {exc.code}: {body}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Embedding connection error: {exc}") from exc

        usage = data.get("usage")
        self.last_usage = normalize_provider_usage(usage)

        try:
            rows = sorted(data["data"], key=lambda row: row["index"])
            return [row["embedding"] for row in rows]
        except (KeyError, TypeError) as exc:
            raise RuntimeError(
                f"Unexpected embedding response: {data}"
            ) from exc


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
class MemoryEntry:
    value: Any
    valid: bool = True
    reason: Optional[str] = None
    version: int = 1


@dataclass
class AgentOutput:
    answer: str
    working_memory: dict[str, Any]
    trace: list[dict[str, Any]]


class WorkingMemory:
    def __init__(self) -> None:
        self._entries: dict[str, MemoryEntry] = {}

    def apply(self, *, mode: str, target: str, content: Any = None, reason: Optional[str] = None) -> None:
        if not is_valid_path(target):
            raise ValueError(f"Invalid memory path: {target}")

        existing = self._entries.get(target)

        if mode == "write":
            if existing is not None and existing.valid:
                raise ValueError(f"Memory path '{target}' already exists. Use overwrite or merge.")
            self._entries[target] = MemoryEntry(value=copy.deepcopy(content))
        elif mode == "overwrite":
            version = existing.version + 1 if existing else 1
            self._entries[target] = MemoryEntry(value=copy.deepcopy(content), version=version)
        elif mode == "merge":
            if existing is None or not existing.valid:
                self._entries[target] = MemoryEntry(value=copy.deepcopy(content))
            else:
                existing.value = deep_merge(existing.value, content)
                existing.version += 1
                existing.valid = True
                existing.reason = None
        elif mode == "invalidate":
            if existing is None:
                raise ValueError(f"Cannot invalidate missing path '{target}'.")
            existing.valid = False
            existing.reason = reason or "Invalidated by router"
            existing.version += 1
        else:
            raise ValueError(f"Unsupported maintain mode: {mode}")

    def to_prompt_dict(self) -> dict[str, Any]:
        return {
            path: copy.deepcopy(entry.value)
            for path, entry in self._entries.items()
            if entry.valid
        }

    def to_full_dict(self) -> dict[str, Any]:
        return {path: dataclasses.asdict(entry) for path, entry in self._entries.items()}


class Retriever:
    """
    Unified retriever over raw context records.

    Semantic retrieval uses dense embeddings over record text. Exact retrieval
    remains lexical. Hybrid combines both scores. No task-specific metadata is
    assumed or required.
    """

    def __init__(
        self,
        records: Sequence[ContextRecord],
        embedding_model: Optional[EmbeddingModel] = None,
        embedding_batch_size: int = 64,
    ) -> None:
        self.records = list(records)
        self.embedding_model = embedding_model
        self.embedding_batch_size = embedding_batch_size
        self._record_embeddings: Optional[list[list[float]]] = None

    def _ensure_record_embeddings(self) -> list[list[float]]:
        if self.embedding_model is None:
            raise RuntimeError(
                "Semantic or hybrid Access requires an embedding model."
            )
        if self._record_embeddings is not None:
            return self._record_embeddings

        embeddings: list[list[float]] = []
        texts = [record.text for record in self.records]
        for start in range(0, len(texts), self.embedding_batch_size):
            embeddings.extend(
                self.embedding_model.embed(
                    texts[start : start + self.embedding_batch_size]
                )
            )
        if len(embeddings) != len(self.records):
            raise RuntimeError(
                "Embedding model returned an unexpected number of vectors."
            )
        self._record_embeddings = embeddings
        return embeddings

    def inspect(
        self,
        *,
        strategy: str,
        k: int,
    ) -> list[dict[str, Any]]:
        if strategy not in {
            "diverse",
            "random",
            "head_tail",
            "length_stratified",
        }:
            raise ValueError(f"Unsupported inspect strategy: {strategy}")
        if not self.records:
            return []

        k = min(k, len(self.records))

        if strategy == "random":
            # Deterministic pseudo-random sample for reproducible evaluation.
            step = max(1, len(self.records) // k)
            indices = list(range(0, len(self.records), step))[:k]

        elif strategy == "head_tail":
            if k == 1:
                indices = [0]
            else:
                head_count = (k + 1) // 2
                tail_count = k - head_count
                indices = list(range(head_count))
                if tail_count:
                    indices.extend(
                        range(len(self.records) - tail_count, len(self.records))
                    )

        elif strategy == "length_stratified":
            ranked = sorted(
                range(len(self.records)),
                key=lambda index: len(self.records[index].text),
            )
            if k == 1:
                indices = [ranked[len(ranked) // 2]]
            else:
                indices = [
                    ranked[round(i * (len(ranked) - 1) / (k - 1))]
                    for i in range(k)
                ]

        else:  # diverse
            if self.embedding_model is None or len(self.records) == 1:
                # Position-stratified fallback remains format-agnostic.
                if k == 1:
                    indices = [len(self.records) // 2]
                else:
                    indices = [
                        round(i * (len(self.records) - 1) / (k - 1))
                        for i in range(k)
                    ]
            else:
                embeddings = self._ensure_record_embeddings()
                indices = [0]
                while len(indices) < k:
                    best_index = None
                    best_distance = -1.0
                    for candidate in range(len(self.records)):
                        if candidate in indices:
                            continue
                        max_similarity = max(
                            cosine_similarity(
                                embeddings[candidate],
                                embeddings[selected],
                            )
                            for selected in indices
                        )
                        distance = 1.0 - max_similarity
                        if distance > best_distance:
                            best_distance = distance
                            best_index = candidate
                    if best_index is None:
                        break
                    indices.append(best_index)

        # Deduplicate while preserving order.
        seen: set[int] = set()
        unique_indices = []
        for index in indices:
            if index not in seen:
                seen.add(index)
                unique_indices.append(index)

        sampled = [
            {
                "record_id": self.records[index].id,
                "text": self.records[index].text,
            }
            for index in unique_indices[:k]
        ]
        return sampled

    def exhaustive_scan(
        self,
        *,
        query: str,
        required_cues: Optional[Sequence[str]] = None,
        extract_fields: Optional[Sequence[str]] = None,
        max_returned_records: int = 200,
    ) -> dict[str, Any]:
        """
        Deterministically scan every raw record.

        This method is domain- and format-agnostic. It uses:
        - lexical matching over raw text,
        - generic parsing of JSON/Python-literal-like structures,
        - recursive extraction of requested field names,
        - compact evidence excerpts for unstructured text.

        It never sends the full context to an LLM.
        """
        cues = [
            str(cue).strip()
            for cue in (required_cues or [])
            if str(cue).strip()
        ]
        fields = [
            str(field).strip()
            for field in (extract_fields or [])
            if str(field).strip()
        ]

        matches: list[dict[str, Any]] = []
        unresolved_candidates: list[dict[str, Any]] = []
        observed_keys: set[str] = set()
        scanned_records = len(self.records)

        for record in self.records:
            lexical = exact_score(query, record)
            cue_score = content_cue_score(cues, record.text)
            parsed_values = parse_generic_structures(record.text)

            def collect_observed_keys(value: Any) -> None:
                if isinstance(value, Mapping):
                    for key, item in value.items():
                        observed_keys.add(str(key))
                        collect_observed_keys(item)
                elif isinstance(value, (list, tuple)):
                    for item in value:
                        collect_observed_keys(item)

            for parsed_value in parsed_values:
                collect_observed_keys(parsed_value)

            extracted = extract_requested_fields(parsed_values, fields)
            for extracted_row in extracted:
                observed_keys.update(str(key) for key in extracted_row.keys())

            if extracted:
                for row in extracted:
                    matches.append(
                        {
                            "record_id": record.id,
                            "fields": row,
                            "match_type": "deterministic_structured",
                        }
                    )
                continue

            # High-recall text candidate selection. Any explicit cue match or
            # nonzero lexical overlap is retained for possible local extraction.
            if cue_score > 0.0 or lexical > 0.0:
                candidate = {
                    "record_id": record.id,
                    "cue_score": round(float(cue_score), 6),
                    "lexical_score": round(float(lexical), 6),
                    "raw_text": record.text,
                }
                unresolved_candidates.append(candidate)

        # Preserve deterministic structured matches first. Candidate truncation
        # affects only what is returned, not whether every record was scanned.
        structured_count = len(matches)
        remaining = max(0, max_returned_records - structured_count)
        unresolved_candidates.sort(
            key=lambda item: (
                item["cue_score"],
                item["lexical_score"],
            ),
            reverse=True,
        )
        returned_unresolved = unresolved_candidates[:remaining]
        normalized_observed_keys = {
            normalize_field_name(key)
            for key in observed_keys
            if normalize_field_name(key)
        }

        return {
            "query": query,
            "selection_method": "deterministic_exhaustive_scan",
            "coverage_guarantee": True,
            "total_records": scanned_records,
            "scanned_records": scanned_records,
            "scanned_fraction": 1.0 if scanned_records else 0.0,
            "required_cues": cues,
            "extract_fields": fields,
            "observed_keys": sorted(observed_keys),
            "unmatched_requested_fields": sorted(
                field
                for field in fields
                if normalize_field_name(field)
                not in normalized_observed_keys
            ),
            "structured_matches": matches,
            # Kept internally for deterministic post-processing. Raw text is removed
            # before the result is exposed to later LLM calls.
            "unresolved_candidates": returned_unresolved,
            "structured_match_count": structured_count,
            "unresolved_candidate_count": len(unresolved_candidates),
            "returned_record_limit": max_returned_records,
            "truncated": False,
        }

    def search(
        self,
        *,
        query: str,
        mode: str,
        top_k: int = 5,
        required_cues: Optional[Sequence[str]] = None,
        keywords: Optional[Sequence[str]] = None,
    ) -> list[dict[str, Any]]:
        """INIT-style exact retrieval plus query-local TF-IDF retrieval."""
        if mode not in {"exact", "semantic", "hybrid"}:
            raise ValueError(f"Unsupported access mode: {mode}")

        cues = [
            str(cue).strip()
            for cue in (required_cues or [])
            if str(cue).strip()
        ]
        explicit_keywords = [
            str(keyword).strip()
            for keyword in (keywords or [])
            if str(keyword).strip()
        ]
        exact_keywords = (
            explicit_keywords if explicit_keywords else derive_exact_keywords(query)
        )

        exact_scores: list[float] = []
        for record in self.records:
            searchable = (
                record.text
                + "\n"
                + json.dumps(record.metadata, ensure_ascii=False, default=str)
            )
            exact_scores.append(
                sum(
                    1.0
                    for keyword in exact_keywords
                    if phrase_word_boundary_match(keyword, searchable)
                )
            )

        semantic_scores: list[float] = [0.0] * len(self.records)
        if mode in {"semantic", "hybrid"} and self.records:
            docs = [query] + [record.text for record in self.records]
            vectorizer = TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                ngram_range=(1, 2),
                sublinear_tf=True,
            )
            tfidf_matrix = vectorizer.fit_transform(docs)
            semantic_scores = sklearn_cosine_similarity(
                tfidf_matrix[0:1],
                tfidf_matrix[1:],
            ).flatten().tolist()

        max_exact = max(exact_scores, default=0.0)
        max_semantic = max(semantic_scores, default=0.0)
        scored: list[tuple[int, ContextRecord, float, float, float]] = []

        for index, record in enumerate(self.records):
            lexical = exact_scores[index]
            semantic = semantic_scores[index]
            cue_score = content_cue_score(cues, record.text)
            lexical_norm = lexical / max_exact if max_exact > 0 else 0.0
            semantic_norm = semantic / max_semantic if max_semantic > 0 else 0.0

            if mode == "exact":
                if lexical <= 0.0 and cue_score <= 0.0:
                    continue
                score = 0.85 * lexical_norm + 0.15 * cue_score
            elif mode == "semantic":
                score = 0.85 * semantic_norm + 0.15 * cue_score
            else:
                if lexical <= 0.0 and semantic <= 0.0 and cue_score <= 0.0:
                    continue
                score = (
                    0.40 * lexical_norm
                    + 0.45 * semantic_norm
                    + 0.15 * cue_score
                )

            scored.append((index, record, float(score), lexical, semantic))

        scored.sort(key=lambda item: (-item[2], item[0]))
        return [
            {
                "record_id": record.id,
                "text": record.text,
                "score": round(score, 6),
                "exact_match_count": int(lexical),
                "semantic_score": round(float(semantic), 6),
            }
            for _, record, score, lexical, semantic in scored[:top_k]
        ]


class AdaptiveContextRouter:
    def __init__(
        self,
        *,
        router_llm: ChatModel,
        abstraction_llm: ChatModel,
        execution_llm: ChatModel,
        retriever: Retriever,
        operator_llm: Optional[ChatModel] = None,
        max_router_rounds: int = 10,
        max_repairs: int = 2,
    ) -> None:
        self.router_llm = router_llm
        self.abstraction_llm = abstraction_llm
        self.execution_llm = execution_llm
        self.operator_llm = operator_llm or abstraction_llm
        self.retriever = retriever
        self.max_router_rounds = max_router_rounds
        self.max_repairs = max_repairs

        self.memory = WorkingMemory()
        self.latest_results: list[TemporaryResult] = []
        self.operation_history: list[dict[str, Any]] = []
        self.trace: list[dict[str, Any]] = []
        self.synthesized_operators: dict[str, dict[str, Any]] = {}
        self.access_result_store: dict[str, list[Any]] = {}
        self.synthesis_failure_counts: Counter[tuple[str, str]] = Counter()
        self.current_task: str = ""
        self.observed_temporal_metadata = summarize_temporal_metadata(
            self.retriever.records
        )

    def reset_task_state(self) -> None:
        """Reset persistent and temporary state for a new independent task."""
        self.memory = WorkingMemory()
        self.latest_results = []
        self.operation_history = []
        self.trace = []
        self.synthesized_operators = {}
        self.access_result_store = {}
        self.synthesis_failure_counts = Counter()
        self.current_task = ""
        self.observed_temporal_metadata = summarize_temporal_metadata(
            self.retriever.records
        )

    def begin_environment_step(self, retriever: Retriever) -> None:
        """
        Start one outer environment step while preserving only working memory.

        The retriever must contain the complete raw history available at this
        step, including the current observation. Temporary results and
        operation state are cleared. Thus, extracted information survives into
        the next environment step only if Maintain wrote it to working memory;
        otherwise it must be retrieved again from raw history.
        """
        self.retriever = retriever
        self.latest_results = []
        self.operation_history = []
        self.trace = []
        self.synthesized_operators = {}
        self.access_result_store = {}
        self.synthesis_failure_counts = Counter()
        self.current_task = ""
        self.observed_temporal_metadata = summarize_temporal_metadata(
            self.retriever.records
        )

    def run(self, task: str) -> AgentOutput:
        self.current_task = task
        for round_index in range(self.max_router_rounds):
            router_input = self._build_router_input(task, round_index)
            program, raw_output = self._call_router(router_input)

            round_trace: dict[str, Any] = {
                "round": round_index,
                "router_input": json.loads(router_input),
                "router_output": raw_output,
                "program": program,
                "results": [],
            }

            new_results: list[TemporaryResult] = []
            local_refs: dict[str, str] = {}
            should_stop = False

            for operation_index, raw_operation in enumerate(program["operations"]):
                operation = resolve_refs(raw_operation, local_refs)
                kind = operation["op"]

                if kind == "inspect":
                    result = self._run_inspect(operation)
                elif kind == "access":
                    result = self._run_access(operation)
                elif kind == "abstract":
                    result = self._run_abstract(operation, new_results)
                elif kind == "maintain":
                    result = self._run_maintain(operation, new_results)
                elif kind == "synthesize":
                    result = self._run_synthesize(operation)
                elif kind == "stop":
                    should_stop = True
                    round_trace["stop_reason"] = operation["reason"]
                    continue
                else:
                    raise RuntimeError(f"Unknown operation: {kind}")

                new_results.append(result)
                local_refs[f"$op{operation_index}"] = result.id
                round_trace["results"].append(dataclasses.asdict(result))

            self._update_temporary_results(new_results)
            self.operation_history.append(
                {
                    "round": round_index,
                    "operations": [op["op"] for op in program["operations"]],
                    "result_ids": [result.id for result in new_results],
                    "result_statuses": [
                        result.content.get("status", "ok")
                        if isinstance(result.content, Mapping)
                        else "ok"
                        for result in new_results
                    ],
                }
            )
            self.trace.append(round_trace)

            if should_stop:
                answer = self._run_execution_model(task)
                return AgentOutput(answer=answer, working_memory=self.memory.to_full_dict(), trace=self.trace)

        raise RuntimeError(f"Router did not stop within {self.max_router_rounds} rounds.")

    def _build_router_input(self, task: str, round_index: int) -> str:
        payload = {
            "task": task,
            "router_round": round_index,
            "working_memory": self.memory.to_prompt_dict(),
            "observed_temporal_metadata": self.observed_temporal_metadata,
            "latest_results": [
                {"id": result.id, "kind": result.kind, "content": result.content}
                for result in self.latest_results
                if not result.incorporated
            ],
            "operation_history": self.operation_history[-5:],
        }
        return json.dumps(payload, ensure_ascii=False, indent=2)

    def _call_router(self, router_input: str) -> tuple[dict[str, Any], str]:
        candidate = self.router_llm.complete(
            system_prompt=ROUTER_SYSTEM_PROMPT,
            user_prompt=router_input,
            temperature=0.0,
            max_tokens=1800,
        )
        last_error: Optional[Exception] = None

        for _ in range(self.max_repairs + 1):
            try:
                parsed = normalize_router_program(
                    extract_json(candidate)
                )
                validate_program(parsed)
                self._validate_program_against_state(parsed)
                return parsed, candidate
            except Exception as exc:
                last_error = exc
                candidate = self.router_llm.complete(
                    system_prompt=ROUTER_SYSTEM_PROMPT,
                    user_prompt=REPAIR_PROMPT.format(errors=str(exc), output=candidate[:6000]),
                    temperature=0.0,
                    max_tokens=1800,
                )

        raise RuntimeError(f"Could not obtain valid router output: {last_error}")

    def _validate_program_against_state(
        self,
        program: Mapping[str, Any],
    ) -> None:
        """
        Validate operation references that depend on runtime state.

        Synthesize may consume only exhaustive Access results. Same-round
        symbolic references such as $op0 are allowed only when they point to
        an earlier exhaustive Access operation in the same program.
        """
        operations = program.get("operations", [])
        for operation_index, operation in enumerate(operations):
            if operation.get("op") != "synthesize":
                continue

            source_ids = operation.get("source_result_ids", [])
            for raw_source_id in source_ids:
                source_id = str(raw_source_id)

                same_round = re.fullmatch(r"\$op(\d+)", source_id)
                if same_round:
                    referenced_index = int(same_round.group(1))
                    if referenced_index >= operation_index:
                        raise ValueError(
                            "Synthesize may reference only an earlier "
                            "same-round operation."
                        )
                    referenced_operation = operations[referenced_index]
                    if not (
                        referenced_operation.get("op") == "access"
                        and referenced_operation.get("mode") == "exhaustive"
                    ):
                        raise ValueError(
                            "Synthesize source references must point to "
                            "exhaustive Access results. Use Stop or Abstract "
                            "for ordinary retrieved passages."
                        )
                    continue

                if source_id not in self.access_result_store:
                    raise ValueError(
                        "Synthesize source_result_ids must be IDs from "
                        "exhaustive Access results. Invalid source: "
                        f"{source_id}. Use Stop or Abstract for ordinary "
                        "retrieved passages."
                    )

    def _run_inspect(
        self,
        operation: Mapping[str, Any],
    ) -> TemporaryResult:
        sampled_records = self.retriever.inspect(
            strategy=operation["strategy"],
            k=operation["k"],
        )
        total_records = len(self.retriever.records)
        return TemporaryResult(
            id=new_id("result"),
            kind="inspect",
            content={
                "purpose": operation["purpose"],
                "context_statistics": {
                    "total_records": total_records,
                    "sampled_records": len(sampled_records),
                    "sample_fraction": (
                        len(sampled_records) / total_records
                        if total_records else 0.0
                    ),
                },
                "observed_keys": discover_observed_keys(sampled_records),
                "sampled_records": sampled_records,
            },
        )


    def _run_access(self, operation: Mapping[str, Any]) -> TemporaryResult:
        mode = operation["mode"]

        if mode == "exhaustive":
            if operation.get("conditions"):
                raise ValueError(
                    "Exhaustive Access cannot filter. Use Synthesize."
                )
            if operation.get("aggregation") is not None:
                raise ValueError(
                    "Exhaustive Access cannot aggregate. Use Synthesize."
                )

            evidence_format = operation.get(
                "evidence_format",
                "structured",
            )
            extract_fields = list(operation.get("extract_fields", []))
            scan = self.retriever.exhaustive_scan(
                query=operation["query"],
                required_cues=operation.get("required_cues", []),
                extract_fields=extract_fields,
                max_returned_records=operation.get(
                    "max_returned_records",
                    500,
                ),
            )

            stored_items: list[dict[str, Any]] = []

            if evidence_format == "text":
                for record in self.retriever.records:
                    stored_items.append(
                        {
                            "text": record.text,
                            "_source_record_id": record.id,
                        }
                    )
            elif evidence_format == "structured":
                for record in self.retriever.records:
                    for parsed in parse_generic_structures(record.text):
                        found_mapping = False
                        for obj in iter_mapping_objects(parsed):
                            found_mapping = True
                            full_obj = copy.deepcopy(dict(obj))
                            full_obj["_source_record_id"] = record.id
                            stored_items.append(full_obj)
                        if not found_mapping:
                            stored_items.append(
                                {
                                    "value": copy.deepcopy(parsed),
                                    "_source_record_id": record.id,
                                }
                            )
            else:
                raise ValueError(
                    "evidence_format must be 'structured' or 'text'."
                )
            result_id = new_id("access")
            self.access_result_store[result_id] = stored_items

            preview = stored_items[:20]
            content = {
                "status": (
                    "ok"
                    if stored_items
                    else "no_complete_rows"
                ),
                "result_id": result_id,
                "mode": "exhaustive",
                "evidence_format": evidence_format,
                "extract_fields": extract_fields,
                "num_stored_items": len(stored_items),
                "source_record_ids": [
                    record.id for record in self.retriever.records
                ],
                "source_record_count": len(self.retriever.records),
                "observed_keys": scan.get("observed_keys", []),
                "unmatched_requested_fields": scan.get(
                    "unmatched_requested_fields",
                    [],
                ),
                "preview": preview,
                "stored_internally": True,
                "message": (
                    "Structured evidence was collected. Use Synthesize "
                    "with this result_id for filtering, sorting, counting, "
                    "deduplication, joins, or other computation."
                ),
            }
            return TemporaryResult(
                id=result_id,
                kind="access",
                content=content,
            )

        results = self.retriever.search(
            query=operation["query"],
            mode=mode,
            top_k=operation["top_k"],
            required_cues=operation.get("required_cues", []),
            keywords=operation.get("keywords", []),
        )
        total_records = len(self.retriever.records)
        return TemporaryResult(
            id=new_id("result"),
            kind="access",
            content={
                "query": operation["query"],
                "keywords": operation.get("keywords", []),
                "selection_method": f"{mode}_top_k",
                "coverage_guarantee": False,
                "total_records": total_records,
                "retrieved_records": len(results),
                "retrieved_fraction": (
                    len(results) / total_records
                    if total_records
                    else 0.0
                ),
                "results": results,
            },
        )

    def _run_synthesize(
        self,
        operation: Mapping[str, Any],
    ) -> TemporaryResult:
        raw = ""
        code = ""
        try:
            source_result_ids = list(operation["source_result_ids"])
            missing_ids = [
                result_id
                for result_id in source_result_ids
                if result_id not in self.access_result_store
            ]
            if missing_ids:
                raise ValueError(
                    "Unknown exhaustive Access result IDs: "
                    + ", ".join(missing_ids)
                )

            parsed_records: list[Any] = []
            for result_id in source_result_ids:
                parsed_records.extend(
                    copy.deepcopy(self.access_result_store[result_id])
                )

            schema_signatures = summarize_schema_signatures(parsed_records)
            sample_records = select_schema_diverse_samples(
                parsed_records,
                max_samples=12,
            )

            coder_payload = {
                "original_task": self.current_task,
                "requested_name": operation["name"],
                "source_result_ids": source_result_ids,
                "capability_gap": operation["capability_gap"],
                "specification": operation["specification"],
                "parameters": operation.get("parameters", {}),
                "observed_temporal_metadata": (
                    self.observed_temporal_metadata
                ),
                "schema_signatures": schema_signatures[:20],
                "sample_records": sample_records,
            }
            raw = self.operator_llm.complete(
                system_prompt=OPERATOR_SYNTHESIS_SYSTEM_PROMPT,
                user_prompt=json.dumps(
                    coder_payload,
                    ensure_ascii=False,
                    indent=2,
                ),
                temperature=0.0,
                max_tokens=2200,
            )
            generated = extract_json(raw)
            if not isinstance(generated.get("representations_used", []), list):
                generated["representations_used"] = []
            code = str(generated.get("code", ""))
            generated_name = str(
                generated.get("name") or operation["name"]
            )

            validation = validate_synthesized_operator_code(code)
            transform = compile_synthesized_operator(code)

            params = copy.deepcopy(operation.get("parameters", {}))
            sample_a = transform(copy.deepcopy(sample_records), copy.deepcopy(params))
            sample_b = transform(copy.deepcopy(sample_records), copy.deepcopy(params))
            sample_a = json_safe_runtime(sample_a)
            sample_b = json_safe_runtime(sample_b)
            if sample_a != sample_b:
                raise ValueError(
                    "Synthesized operator failed determinism validation."
                )

            result = transform(
                copy.deepcopy(parsed_records),
                copy.deepcopy(params),
            )
            result = json_safe_runtime(result)

            serialized_result = json.dumps(
                result,
                ensure_ascii=False,
                default=repr,
            )
            if len(serialized_result) > 100_000:
                raise ValueError(
                    "Synthesized operator output exceeds 100,000 characters."
                )

            fingerprint = hashlib.sha256(
                code.encode("utf-8")
            ).hexdigest()[:16]
            self.synthesized_operators[generated_name] = {
                "name": generated_name,
                "description": generated.get("description", ""),
                "target_entity": generated.get("target_entity"),
                "representations_used": generated.get(
                    "representations_used",
                    [],
                ),
                "aggregation_semantics": generated.get(
                    "aggregation_semantics",
                    "",
                ),
                "code": code,
                "raw_coder_response": raw,
                "code_fingerprint": fingerprint,
                "validation": validation,
            }

            return TemporaryResult(
                id=new_id("result"),
                kind="synthesize",
                content={
                    "status": "ok",
                    "operator_name": generated_name,
                    "description": generated.get("description", ""),
                    "target_entity": generated.get("target_entity"),
                    "representations_used": generated.get(
                        "representations_used",
                        [],
                    ),
                    "aggregation_semantics": generated.get(
                        "aggregation_semantics",
                        "",
                    ),
                    "capability_gap": operation["capability_gap"],
                    "specification": operation["specification"],
                    "parameters": params,
                    "source_result_ids": source_result_ids,
                    "original_task_provided_to_coder": True,
                    "generated_code": code,
                    "raw_coder_response": raw,
                    "code_fingerprint": fingerprint,
                    "validation": validation,
                    "sample_validation_result": sample_a,
                    "result": result,
                    "result_valid_even_if_empty": True,
                    "message": (
                        "Synthesis executed successfully. Treat the result as "
                        "valid even if it is zero or empty; retry only for a "
                        "clear semantic mismatch."
                    ),
                    "ephemeral": True,
                },
            )
        except Exception as exc:
            failure_key = (
                str(operation.get("name", "")),
                f"{type(exc).__name__}: {exc}",
            )
            self.synthesis_failure_counts[failure_key] += 1
            repeated = self.synthesis_failure_counts[failure_key]

            return TemporaryResult(
                id=new_id("result"),
                kind="synthesize",
                content={
                    "status": "synthesis_failed",
                    "operator_name": operation.get("name"),
                    "source_result_ids": operation.get(
                        "source_result_ids",
                        [],
                    ),
                    "capability_gap": operation.get("capability_gap"),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "generated_code": code,
                    "raw_coder_response": raw,
                    "same_failure_count": repeated,
                    "recoverable": repeated < 2,
                    "message": (
                        "Revise the specification or implementation, and "
                        "re-check target entity, requested metric, evidence "
                        "representations, and deduplication semantics."
                        if repeated < 2
                        else (
                            "The same synthesis failure occurred twice. "
                            "Do not retry the same specification unchanged."
                        )
                    ),
                },
            )


    def _run_abstract(self, operation: Mapping[str, Any], current_round_results: Sequence[TemporaryResult]) -> TemporaryResult:
        sources = self._find_results(operation["source_refs"], current_round_results)
        prompt = {
            "abstraction_type": operation["abstraction_type"],
            "focus": operation.get("focus", []),
            "output_format": operation["output_format"],
            "custom_instruction": operation.get("custom_instruction"),
            "sources": [
                {"id": result.id, "kind": result.kind, "content": result.content}
                for result in sources
            ],
        }
        raw = self.abstraction_llm.complete(
            system_prompt=ABSTRACTION_SYSTEM_PROMPT,
            user_prompt=json.dumps(prompt, ensure_ascii=False, indent=2),
            temperature=0.0,
            max_tokens=1800,
        )
        return TemporaryResult(id=new_id("result"), kind="abstract", content=extract_json(raw))

    def _run_maintain(self, operation: Mapping[str, Any], current_round_results: Sequence[TemporaryResult]) -> TemporaryResult:
        content = operation.get("content")
        if isinstance(content, dict) and set(content.keys()) == {"from_ref"}:
            referenced = self._find_results([content["from_ref"]], current_round_results)[0]
            if referenced.kind == "abstract" and isinstance(referenced.content, dict) and "content" in referenced.content:
                content = referenced.content["content"]
            else:
                content = referenced.content
            referenced.incorporated = True

        self.memory.apply(
            mode=operation["mode"],
            target=operation["target"],
            content=content,
            reason=operation.get("reason"),
        )
        return TemporaryResult(
            id=new_id("result"),
            kind="maintain",
            content={"mode": operation["mode"], "target": operation["target"], "success": True},
            incorporated=True,
        )

    def _find_results(
        self,
        refs: Sequence[str],
        current_round_results: Sequence[TemporaryResult],
    ) -> list[TemporaryResult]:
        """
        Resolve references to visible temporary results.

        Preferred reference forms:
        - actual runtime IDs, such as result_1784686669367877000
        - same-round symbolic references, such as $op0, which are resolved
          before this method is called

        For robustness, also accept common LLM-generated aliases:
        - result_0
        - result0
        - op0
        - latest_0

        Alias indices refer first to results created earlier in the current
        round. If the current round has no results, they refer to visible
        unincorporated results from previous rounds.
        """
        visible_previous = [
            result
            for result in self.latest_results
            if not result.incorporated
        ]
        visible_current = [
            result
            for result in current_round_results
            if not result.incorporated
        ]
        visible_all = [*visible_previous, *visible_current]
        available = {result.id: result for result in visible_all}

        def resolve_alias(ref: str) -> TemporaryResult | None:
            match = re.fullmatch(
                r"(?:result_|result|op|latest_?)(\d+)",
                ref.strip(),
                flags=re.IGNORECASE,
            )
            if not match:
                return None

            index = int(match.group(1))

            # Same-round aliases naturally refer to operations/results already
            # created in this round.
            if index < len(visible_current):
                return visible_current[index]

            # When Abstract is issued in a later round, models often write
            # result_0 to mean the first visible latest result.
            if index < len(visible_previous):
                return visible_previous[index]

            # Final fallback: index over all currently visible results.
            if index < len(visible_all):
                return visible_all[index]

            return None

        found: list[TemporaryResult] = []
        for raw_ref in refs:
            ref = str(raw_ref)

            if ref in available:
                found.append(available[ref])
                continue

            alias_result = resolve_alias(ref)
            if alias_result is not None:
                found.append(alias_result)
                continue

            visible_ids = [result.id for result in visible_all]
            raise ValueError(
                f"Unknown result reference: {ref}. "
                f"Visible result IDs: {visible_ids}"
            )

        return found

    def _update_temporary_results(
        self,
        current_round_results: Sequence[TemporaryResult],
    ) -> None:
        visible_new_results = [
            result
            for result in current_round_results
            if (
                not result.incorporated
                and result.kind in {"inspect", "access", "abstract", "synthesize"}
            )
        ]
        if visible_new_results:
            # Results produced by one router program are a coordinated batch.
            # Keep the complete latest batch visible for the next decision.
            self.latest_results = visible_new_results
        # A Stop-only round produces no new temporary result. Preserve the
        # previous latest batch so it remains available to execution.

    def _run_execution_model(self, task: str) -> str:
        execution_input = {
            "task": task,
            "working_memory": self.memory.to_prompt_dict(),
            "observed_temporal_metadata": self.observed_temporal_metadata,
            "latest_unincorporated_results": [
                {"id": result.id, "kind": result.kind, "content": result.content}
                for result in self.latest_results
                if not result.incorporated
            ],
        }
        return self.execution_llm.complete(
            system_prompt=EXECUTION_SYSTEM_PROMPT,
            user_prompt=json.dumps(execution_input, ensure_ascii=False, indent=2),
            temperature=0.0,
            max_tokens=2200,
        ).strip()


def normalize_router_program(program: Mapping[str, Any]) -> dict[str, Any]:
    normalized = dict(program)

    # Accept a bare operation object.
    if "op" in normalized and "operations" not in normalized:
        operation = dict(normalized)
        normalized = {
            "reasoning_summary": f"Run {operation.get('op', 'next')} operation.",
            "operations": [operation],
        }

    operations = normalized.get("operations")
    if isinstance(operations, Mapping):
        operations = [dict(operations)]
    elif isinstance(operations, list):
        operations = [
            dict(operation) if isinstance(operation, Mapping) else operation
            for operation in operations
        ]
    normalized["operations"] = operations

    if isinstance(operations, list):
        normalized_operations: list[Any] = []
        for operation in operations:
            if not isinstance(operation, dict):
                normalized_operations.append(operation)
                continue

            op = dict(operation)
            kind = op.get("op")

            # A top-level reason is commonly emitted instead of per-operation.
            top_reason = normalized.get("reason")
            default_reason = (
                str(top_reason)
                if isinstance(top_reason, str) and top_reason.strip()
                else f"Run the {kind or 'next'} operation."
            )
            op.setdefault("reason", default_reason)

            if kind == "inspect":
                op.setdefault("strategy", "diverse")
                op.setdefault("k", 8)
                op.setdefault("purpose", default_reason)

            elif kind == "access":
                op.setdefault("mode", "hybrid")
                op.setdefault("query", default_reason)
                op.setdefault("keywords", [])
                if op.get("mode") != "exhaustive":
                    op.setdefault("top_k", 10)
                else:
                    op.setdefault("evidence_format", "structured")
                    op.setdefault("extract_fields", [])
                    op.setdefault("conditions", [])
                    op.setdefault("max_returned_records", 200)
                op.setdefault("required_cues", [])

            elif kind == "abstract":
                # Support the concise aliases used in earlier V9-V11 prompts.
                if "source_refs" not in op and "source_result_ids" in op:
                    op["source_refs"] = op.pop("source_result_ids")
                if "focus" not in op and "instruction" in op:
                    op["focus"] = op["instruction"]
                op.setdefault("abstraction_type", "summary")
                op.setdefault("source_refs", [])
                op.setdefault("focus", default_reason)
                op.setdefault("output_format", "text")
                if op.get("abstraction_type") == "custom":
                    op.setdefault(
                        "custom_instruction",
                        op.get("instruction", op["focus"]),
                    )

            elif kind == "maintain":
                # Support {"updates":[{"path":...,"value":...}]} by converting
                # the first update to the runtime's single maintain operation.
                updates = op.get("updates")
                if isinstance(updates, list) and updates:
                    first = updates[0]
                    if isinstance(first, Mapping):
                        op.setdefault("target", first.get("path"))
                        if "content" not in op and "value" in first:
                            op["content"] = first["value"]
                op.setdefault("mode", "merge")
                op.setdefault("target", "notes")
                if op.get("mode") != "invalidate":
                    op.setdefault("content", {})
                op.setdefault("reason", default_reason)

            elif kind == "synthesize":
                if "source_result_ids" not in op and "source_refs" in op:
                    op["source_result_ids"] = op.pop("source_refs")
                op.setdefault("parameters", {})
                op.setdefault("capability_gap", default_reason)
                op.setdefault("specification", default_reason)
                op.setdefault("reason", default_reason)

            elif kind == "stop":
                op.setdefault("reason", default_reason)

            normalized_operations.append(op)

        normalized["operations"] = normalized_operations

    reasoning = normalized.get("reasoning_summary")
    if not isinstance(reasoning, str) or not reasoning.strip():
        ops = normalized.get("operations")
        if isinstance(ops, list) and ops:
            names = [
                str(op.get("op", "operation"))
                for op in ops
                if isinstance(op, Mapping)
            ]
            normalized["reasoning_summary"] = (
                "Run " + ", then ".join(names) + "."
                if names
                else "Prepare the next evidence."
            )
        else:
            normalized["reasoning_summary"] = "Prepare the next evidence."

    return normalized


def validate_program(program: Mapping[str, Any]) -> None:
    operations = program.get("operations")
    if not isinstance(operations, list) or not operations:
        raise ValueError("operations must be a non-empty list.")
    if len(operations) > 4:
        raise ValueError("Use at most four operations in one round.")

    stop_seen = False
    for index, operation in enumerate(operations):
        if not isinstance(operation, dict):
            raise ValueError(f"operations[{index}] must be an object.")

        kind = operation.get("op")
        if kind not in {
            "inspect",
            "access",
            "abstract",
            "maintain",
            "synthesize",
            "stop",
        }:
            raise ValueError(f"Unsupported operation: {kind}")
        if stop_seen:
            raise ValueError("No operation may appear after Stop.")

        if kind == "inspect":
            require(operation, "strategy", "k", "purpose")
            if operation["strategy"] not in {
                "diverse",
                "random",
                "head_tail",
                "length_stratified",
            }:
                raise ValueError("Invalid Inspect strategy.")
            if not isinstance(operation["k"], int) or not 1 <= operation["k"] <= 20:
                raise ValueError("Inspect k must be an integer from 1 to 20.")
            if not isinstance(operation["purpose"], str):
                raise ValueError("Inspect purpose must be a string.")
        elif kind == "access":
            require(operation, "mode", "query")
            if operation["mode"] != "exhaustive":
                require(operation, "top_k")
            if "filters" in operation:
                raise ValueError(
                    "Access filters are unsupported; search the full context."
                )
            if "keywords" in operation:
                keywords = operation["keywords"]
                if not isinstance(keywords, list) or not all(
                    isinstance(keyword, str) for keyword in keywords
                ):
                    raise ValueError(
                        "Access keywords must be a list of strings."
                    )
            if "required_cues" in operation:
                cues = operation["required_cues"]
                if not isinstance(cues, list) or not all(
                    isinstance(cue, str) for cue in cues
                ):
                    raise ValueError(
                        "Access required_cues must be a list of strings."
                    )
            if operation["mode"] not in {
                "exact",
                "semantic",
                "hybrid",
                "exhaustive",
            }:
                raise ValueError("Invalid Access mode.")

            if operation["mode"] == "exhaustive":
                if operation.get("conditions"):
                    raise ValueError(
                        "Exhaustive Access cannot use conditions; "
                        "use Synthesize."
                    )
                if operation.get("aggregation") is not None:
                    raise ValueError(
                        "Exhaustive Access cannot use aggregation; "
                        "use Synthesize."
                    )

                evidence_format = operation.get(
                    "evidence_format",
                    "structured",
                )
                if evidence_format not in {"structured", "text"}:
                    raise ValueError(
                        "evidence_format must be 'structured' or 'text'."
                    )

                fields = operation.get("extract_fields", [])
                if not isinstance(fields, list) or not all(
                    isinstance(field, str) for field in fields
                ):
                    raise ValueError(
                        "extract_fields must be a list of strings."
                    )
                max_returned = operation.get("max_returned_records", 200)
                if (
                    not isinstance(max_returned, int)
                    or not 1 <= max_returned <= 500
                ):
                    raise ValueError(
                        "max_returned_records must be from 1 to 500."
                    )

                conditions = operation.get("conditions", [])
                if not isinstance(conditions, list):
                    raise ValueError("conditions must be a list.")
                valid_condition_ops = {
                    "equals",
                    "not_equals",
                    "contains",
                    "gt",
                    "gte",
                    "lt",
                    "lte",
                }
                for condition in conditions:
                    if not isinstance(condition, Mapping):
                        raise ValueError("Each condition must be an object.")
                    if (
                        "field" not in condition
                        or "operator" not in condition
                        or "value" not in condition
                    ):
                        raise ValueError(
                            "Each condition requires field, operator, and value."
                        )
                    if condition["operator"] not in valid_condition_ops:
                        raise ValueError("Invalid condition operator.")

                aggregation = operation.get("aggregation")
                if aggregation is not None:
                    if not isinstance(aggregation, Mapping):
                        raise ValueError("aggregation must be an object.")
                    if aggregation.get("operation") not in {
                        "top_k",
                        "count",
                        "min",
                        "max",
                    }:
                        raise ValueError("Invalid aggregation operation.")
                    if aggregation.get("operation") != "count" and not aggregation.get("field"):
                        raise ValueError(
                            "Aggregation field is required except for count."
                        )
                    if aggregation.get("operation") == "top_k":
                        k = aggregation.get("k")
                        if not isinstance(k, int) or not 1 <= k <= 500:
                            raise ValueError(
                                "top_k aggregation requires k from 1 to 500."
                            )
            elif (
                not isinstance(operation["top_k"], int)
                or not 1 <= operation["top_k"] <= 20
            ):
                raise ValueError(
                    "Access top_k must be an integer from 1 to 20."
                )
        elif kind == "abstract":
            require(operation, "abstraction_type", "source_refs", "focus", "output_format")
            if operation["abstraction_type"] not in {"current_state", "preferences", "constraints", "summary", "event_history", "custom"}:
                raise ValueError("Invalid abstraction_type.")
            if operation["output_format"] not in {"text", "key_value", "json"}:
                raise ValueError("Invalid Abstract output_format.")
            if operation["abstraction_type"] == "custom" and not operation.get("custom_instruction"):
                raise ValueError("custom_instruction is required for custom abstraction.")
        elif kind == "maintain":
            require(operation, "mode", "target")
            if operation["mode"] not in {"write", "overwrite", "merge", "invalidate"}:
                raise ValueError("Invalid Maintain mode.")
            if operation["mode"] != "invalidate" and "content" not in operation:
                raise ValueError("Maintain content is required.")
            if not is_valid_path(operation["target"]):
                raise ValueError("Maintain target must be a dot-separated path.")
        elif kind == "synthesize":
            require(
                operation,
                "name",
                "capability_gap",
                "specification",
                "source_result_ids",
                "parameters",
            )
            if not re.fullmatch(r"[a-z][a-z0-9_]{1,63}", operation["name"]):
                raise ValueError(
                    "Synthesize name must be snake_case and 2-64 characters."
                )
            if (
                not isinstance(operation["source_result_ids"], list)
                or not operation["source_result_ids"]
                or not all(
                    isinstance(item, str)
                    for item in operation["source_result_ids"]
                )
            ):
                raise ValueError(
                    "Synthesize source_result_ids must be a non-empty "
                    "list of strings."
                )
            if not isinstance(operation["parameters"], Mapping):
                raise ValueError("Synthesize parameters must be an object.")
            if not str(operation["capability_gap"]).strip():
                raise ValueError("Synthesize capability_gap cannot be empty.")
            if not str(operation["specification"]).strip():
                raise ValueError("Synthesize specification cannot be empty.")
        elif kind == "stop":
            require(operation, "reason")
            if index != len(operations) - 1:
                raise ValueError("Stop must be the final operation.")
            stop_seen = True


def require(operation: Mapping[str, Any], *fields: str) -> None:
    for field_name in fields:
        if field_name not in operation:
            raise ValueError(f"Missing required field: {field_name}")


def extract_json(text: str) -> dict[str, Any]:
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


def resolve_refs(value: Any, refs: Mapping[str, str]) -> Any:
    if isinstance(value, str):
        return refs.get(value, value)
    if isinstance(value, list):
        return [resolve_refs(item, refs) for item in value]
    if isinstance(value, dict):
        return {key: resolve_refs(item, refs) for key, item in value.items()}
    return value


def new_id(prefix: str) -> str:
    return f"{prefix}_{time.time_ns()}"


def is_valid_path(path: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*(\.[A-Za-z][A-Za-z0-9_-]*)*", path))


def deep_merge(left: Any, right: Any) -> Any:
    if isinstance(left, dict) and isinstance(right, dict):
        merged = copy.deepcopy(left)
        for key, value in right.items():
            merged[key] = deep_merge(merged[key], value) if key in merged else copy.deepcopy(value)
        return merged
    if isinstance(left, list) and isinstance(right, list):
        merged = copy.deepcopy(left)
        for item in right:
            if item not in merged:
                merged.append(copy.deepcopy(item))
        return merged
    return copy.deepcopy(right)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9_'-]+", text.lower())


def values_equal(left: Any, right: Any) -> bool:
    if isinstance(left, str) or isinstance(right, str):
        return str(left).casefold() == str(right).casefold()
    return left == right



def validate_synthesized_operator_code(code: str) -> dict[str, Any]:
    """
    Perform only basic structural validation.

    Generated operators may use ordinary Python, imports, standard-library
    modules, helper functions, exceptions, and normal language features.
    """
    if len(code) > 20_000:
        raise ValueError("Synthesized operator code is too long.")

    tree = ast.parse(code, mode="exec")
    top_level_functions = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    transform_defs = [
        node
        for node in top_level_functions
        if node.name == "transform"
    ]
    if len(transform_defs) != 1:
        raise ValueError(
            "Synthesized code must define exactly one top-level "
            "transform function."
        )

    node_count = sum(1 for _ in ast.walk(tree))
    if node_count > 5000:
        raise ValueError("Synthesized operator AST is too large.")

    defined_functions = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }

    return {
        "ast_node_count": node_count,
        "defined_functions": sorted(defined_functions),
        "imports_allowed": True,
        "ordinary_python_allowed": True,
        "denylist_enabled": False,
    }


def compile_synthesized_operator(code: str):
    validate_synthesized_operator_code(code)

    # Use normal Python built-ins so imports and standard-library operations
    # generated by the coder work as expected.
    namespace: dict[str, Any] = {
        "__builtins__": __builtins__,
    }
    exec(compile(code, "<synthesized_operator>", "exec"), namespace)

    transform = namespace.get("transform")
    if not callable(transform):
        raise ValueError("transform is not callable.")
    return transform


def json_safe_runtime(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {
            str(key): json_safe_runtime(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return [json_safe_runtime(item) for item in value]
    raise ValueError(
        "Synthesized operator returned a non-JSON-compatible value: "
        f"{type(value).__name__}"
    )


_ISO_TEMPORAL_PATTERN = re.compile(
    r"\b\d{4}-\d{2}-\d{2}"
    r"(?:[T ][0-2]\d:[0-5]\d:[0-5]\d(?:\.\d+)?)?"
    r"(?:Z|[+-][0-2]\d:[0-5]\d)?\b"
)


def summarize_temporal_metadata(
    records: Sequence[Any],
    *,
    max_fields: int = 20,
    max_examples_per_field: int = 5,
) -> dict[str, Any]:
    """
    Summarize timestamp-like values without deciding which one is authoritative.

    The output is neutral metadata for the router/coder: counts, ranges,
    frequent values, and example source fields.
    """
    values_by_field: dict[str, Counter[str]] = {}
    source_counts: Counter[str] = Counter()

    def add(field_name: str, value: str) -> None:
        matches = _ISO_TEMPORAL_PATTERN.findall(value)
        if not matches:
            return
        counter = values_by_field.setdefault(field_name, Counter())
        for match in matches:
            counter[match] += 1
            source_counts[field_name] += 1

    def visit(value: Any, field_name: str = "$text") -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                key_name = str(key)
                if isinstance(item, str):
                    add(key_name, item)
                else:
                    visit(item, key_name)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item, field_name)
        elif isinstance(value, str):
            add(field_name, value)

    for record in records:
        if hasattr(record, "text"):
            add("$raw_text", str(record.text))
            for parsed in parse_generic_structures(str(record.text)):
                visit(parsed)
        else:
            visit(record)

    fields: dict[str, Any] = {}
    for field_name, total_count in source_counts.most_common(max_fields):
        counter = values_by_field[field_name]
        distinct = sorted(counter)
        fields[field_name] = {
            "count": total_count,
            "distinct_count": len(counter),
            "min": distinct[0] if distinct else None,
            "max": distinct[-1] if distinct else None,
            "most_frequent": [
                {"value": value, "count": count}
                for value, count in counter.most_common(max_examples_per_field)
            ],
        }

    all_values = Counter()
    for counter in values_by_field.values():
        all_values.update(counter)

    distinct_all = sorted(all_values)
    return {
        "status": "available" if all_values else "none_found",
        "note": (
            "Neutral timestamp summary only. The model must decide which "
            "field, if any, defines the task's reference time."
        ),
        "overall": {
            "count": sum(all_values.values()),
            "distinct_count": len(all_values),
            "min": distinct_all[0] if distinct_all else None,
            "max": distinct_all[-1] if distinct_all else None,
            "most_frequent": [
                {"value": value, "count": count}
                for value, count in all_values.most_common(
                    max_examples_per_field
                )
            ],
        },
        "fields": fields,
    }



def select_schema_diverse_samples(
    parsed_records: Sequence[Any],
    max_samples: int = 12,
) -> list[Any]:
    samples: list[Any] = []
    seen_signatures: set[tuple[str, ...]] = set()

    def visit(value: Any) -> None:
        if len(samples) >= max_samples:
            return
        if isinstance(value, Mapping):
            signature = tuple(sorted(str(key) for key in value.keys()))
            if signature and signature not in seen_signatures:
                seen_signatures.add(signature)
                samples.append(copy.deepcopy(dict(value)))
            for item in value.values():
                visit(item)
                if len(samples) >= max_samples:
                    return
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)
                if len(samples) >= max_samples:
                    return

    for record in parsed_records:
        visit(record)
        if len(samples) >= max_samples:
            break

    if not samples:
        return [copy.deepcopy(item) for item in parsed_records[:max_samples]]
    return samples



def summarize_schema_signatures(
    parsed_records: Sequence[Any],
) -> list[dict[str, Any]]:
    counts: Counter[tuple[str, ...]] = Counter()

    def visit(value: Any) -> None:
        if isinstance(value, Mapping):
            signature = tuple(sorted(str(key) for key in value.keys()))
            if signature:
                counts[signature] += 1
            for item in value.values():
                visit(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)

    for record in parsed_records:
        visit(record)

    return [
        {
            "keys": list(signature),
            "occurrences": count,
        }
        for signature, count in counts.most_common(50)
    ]


def iter_mapping_objects(value: Any):
    if isinstance(value, Mapping):
        yield value
        for item in value.values():
            yield from iter_mapping_objects(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from iter_mapping_objects(item)



def apply_conditions(
    rows: Sequence[Mapping[str, Any]],
    conditions: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    if not conditions:
        return [dict(row) for row in rows]

    def matches(row: Mapping[str, Any], condition: Mapping[str, Any]) -> bool:
        field = str(condition.get("field", ""))
        operator = str(condition.get("operator", "equals"))
        target = condition.get("value")
        if field not in row:
            return False
        value = row[field]

        if operator == "equals":
            return values_equal(value, target)
        if operator == "not_equals":
            return not values_equal(value, target)
        if operator == "contains":
            return str(target).casefold() in str(value).casefold()

        try:
            left_num = float(value)
            right_num = float(target)
        except (TypeError, ValueError):
            return False

        if operator == "gt":
            return left_num > right_num
        if operator == "gte":
            return left_num >= right_num
        if operator == "lt":
            return left_num < right_num
        if operator == "lte":
            return left_num <= right_num
        return False

    return [
        dict(row)
        for row in rows
        if all(matches(row, condition) for condition in conditions)
    ]


def discover_numeric_fields(
    rows: Sequence[Mapping[str, Any]],
) -> list[str]:
    numeric_fields: set[str] = set()
    for row in rows:
        for key, value in row.items():
            if str(key).startswith("_") or isinstance(value, bool):
                continue
            if isinstance(value, (int, float)):
                numeric_fields.add(str(key))
                continue
            if isinstance(value, str):
                try:
                    float(value)
                except ValueError:
                    continue
                numeric_fields.add(str(key))
    return sorted(numeric_fields)


def apply_aggregation(
    rows: Sequence[Mapping[str, Any]],
    aggregation: Optional[Mapping[str, Any]],
) -> Any:
    rows_list = [dict(row) for row in rows]
    if not aggregation:
        return rows_list

    operation = str(aggregation.get("operation", ""))
    field = str(aggregation.get("field", ""))

    if operation == "count":
        return {"count": len(rows_list)}

    comparable = [row for row in rows_list if field in row]
    if not comparable:
        return []

    def key_fn(row: Mapping[str, Any]) -> tuple[int, Any]:
        value = row[field]
        try:
            return (1, float(value))
        except (TypeError, ValueError):
            return (0, str(value).casefold())

    reverse = str(aggregation.get("order", "descending")) == "descending"
    comparable.sort(key=key_fn, reverse=reverse)

    if operation == "top_k":
        k = int(aggregation.get("k", 1))
        return comparable[:k]
    if operation == "min":
        return comparable[-1:] if reverse else comparable[:1]
    if operation == "max":
        return comparable[:1] if reverse else comparable[-1:]

    return comparable


def discover_observed_keys(records: Sequence[Mapping[str, Any]]) -> list[str]:
    keys: set[str] = set()

    def visit(value: Any) -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                keys.add(str(key))
                visit(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)

    for record in records:
        for value in parse_generic_structures(str(record.get("text", ""))):
            visit(value)
    return sorted(keys)


def parse_generic_structures(text: str) -> list[Any]:
    """
    Parse JSON-like or Python-literal-like values found anywhere in raw text.

    This is intentionally generic: it does not know any domain, API, entity,
    or benchmark schema.
    """
    values: list[Any] = []
    decoder = json.JSONDecoder()

    # JSON values embedded in logs, markdown, prose, or code output.
    for index, character in enumerate(text):
        if character not in "[{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
            values.append(value)
        except (json.JSONDecodeError, ValueError):
            continue

    # Python literal fallback for single-quoted dictionaries/lists.
    for match in re.finditer(r"(?s)(\{.*?\}|\[.*?\])", text):
        snippet = match.group(1)
        try:
            value = ast.literal_eval(snippet)
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            continue
        if isinstance(value, (dict, list, tuple)):
            values.append(value)

    return values


def normalize_field_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.casefold())


def extract_requested_fields(
    values: Sequence[Any],
    requested_fields: Sequence[str],
) -> list[dict[str, Any]]:
    if not requested_fields:
        return []

    requested = {
        normalize_field_name(field): field
        for field in requested_fields
        if normalize_field_name(field)
    }
    required_names = set(requested.values())
    extracted: list[dict[str, Any]] = []

    def visit(value: Any) -> None:
        if isinstance(value, Mapping):
            row: dict[str, Any] = {}
            for key, item in value.items():
                normalized = normalize_field_name(str(key))
                if normalized in requested and isinstance(
                    item,
                    (str, int, float, bool, type(None)),
                ):
                    row[requested[normalized]] = item

            # Keep only complete rows. Partial rows are not useful for reliable
            # deterministic filtering or aggregation.
            if required_names and required_names.issubset(row.keys()):
                extracted.append(row)

            for item in value.values():
                visit(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)

    for value in values:
        visit(value)

    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in extracted:
        key = json.dumps(row, ensure_ascii=False, sort_keys=True, default=repr)
        if key not in seen:
            seen.add(key)
            unique.append(row)
    return unique


def compact_excerpt(
    text: str,
    cues: Sequence[str],
    max_chars: int = 1200,
) -> str:
    if len(text) <= max_chars:
        return text

    lowered = text.casefold()
    positions = [
        lowered.find(str(cue).casefold())
        for cue in cues
        if str(cue).strip()
    ]
    positions = [position for position in positions if position >= 0]
    center = min(positions) if positions else 0
    start = max(0, center - max_chars // 3)
    end = min(len(text), start + max_chars)
    return text[start:end]


def content_cue_score(cues: Sequence[str], text: str) -> float:
    """
    Score whether raw content contains task-required cues.

    Cues are ordinary words or phrases supplied by the router, not metadata or
    assumed schema fields. They can describe any format, such as:
    - "play count"
    - "deadline"
    - "final decision"
    - "error message"
    - "supporting quote"
    """
    if not cues:
        return 0.0

    normalized_text = " ".join(tokenize(text))
    matched = 0.0
    for cue in cues:
        normalized_cue = " ".join(tokenize(cue))
        if not normalized_cue:
            continue
        if normalized_cue in normalized_text:
            matched += 1.0
        else:
            cue_tokens = set(tokenize(cue))
            text_tokens = set(tokenize(text))
            if cue_tokens:
                matched += len(cue_tokens & text_tokens) / len(cue_tokens)

    return matched / len(cues)


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return numerator / (left_norm * right_norm)


def semantic_score(query: str, text: str) -> float:
    query_counts = Counter(tokenize(query))
    text_counts = Counter(tokenize(text))
    if not query_counts or not text_counts:
        return 0.0
    overlap = sum(min(query_counts[token], text_counts[token]) for token in query_counts)
    return overlap / math.sqrt(max(1, sum(query_counts.values())) * max(1, sum(text_counts.values())))


def phrase_word_boundary_match(phrase: str, text: str) -> bool:
    """Case-insensitive whole-word/phrase matching."""
    normalized = str(phrase).strip()
    if not normalized:
        return False
    pattern = r"(?<!\\w)" + re.escape(normalized) + r"(?!\\w)"
    return re.search(pattern, text, re.IGNORECASE) is not None


def derive_exact_keywords(query: str) -> list[str]:
    """Backward-compatible keyword fallback when none are supplied."""
    quoted = [
        match.strip()
        for match in re.findall(r'["“](.+?)["”]', query)
        if match.strip()
    ]
    capitalized = [
        match.strip()
        for match in re.findall(
            r"\\b(?:[A-Z][\\w'’-]*)(?:\\s+[A-Z][\\w'’-]*)+",
            query,
        )
        if match.strip()
    ]
    stopwords = {
        "a", "an", "and", "are", "as", "at", "be", "before", "between",
        "by", "did", "do", "does", "for", "from", "had", "has", "have",
        "how", "in", "is", "it", "of", "on", "or", "same", "than", "that",
        "the", "their", "this", "to", "was", "were", "what", "when",
        "where", "which", "who", "why", "with",
    }
    words = [
        word
        for word in re.findall(r"\\b[\\w'’-]+\\b", query)
        if word.lower() not in stopwords and len(word) > 1
    ]
    ordered: list[str] = []
    seen: set[str] = set()
    for item in quoted + capitalized + words:
        key = item.casefold()
        if key not in seen:
            seen.add(key)
            ordered.append(item)
    return ordered


def exact_score(query: str, record: ContextRecord) -> float:
    haystack = (record.text + "\n" + json.dumps(record.metadata, ensure_ascii=False, default=str)).lower()
    query_lower = query.lower().strip()
    phrase_bonus = 3.0 if query_lower and query_lower in haystack else 0.0
    tokens = tokenize(query)
    token_hits = sum(1.0 for token in tokens if token in haystack)
    identifier_bonus = sum(0.4 for token in tokens if any(character.isdigit() for character in token) or len(token) >= 8)
    return phrase_bonus + token_hits + identifier_bonus


def normalize(value: float) -> float:
    return value / (1.0 + abs(value))


def metadata_matches(metadata: Mapping[str, Any], filters: Mapping[str, Any]) -> bool:
    for key, expected in filters.items():
        actual = metadata.get(key)
        if isinstance(expected, list):
            if isinstance(actual, list):
                if not any(item in actual for item in expected):
                    return False
            elif actual not in expected:
                return False
        elif isinstance(expected, str) and isinstance(actual, str):
            if expected.lower() not in actual.lower():
                return False
        elif actual != expected:
            return False
    return True


class DemoLLM:
    """Offline deterministic example."""

    def __init__(self) -> None:
        self.router_calls = 0

    def complete(self, *, system_prompt: str, user_prompt: str, temperature: float = 0.0, max_tokens: int = 1500) -> str:
        if "small ROUTER model" in system_prompt:
            self.router_calls += 1
            payload = json.loads(user_prompt)
            if self.router_calls == 1:
                return json.dumps({
                    "reasoning_summary": "Retrieve the latest flight and hotel updates.",
                    "operations": [{
                        "op": "access",
                        "mode": "exact",
                        "query": "Seattle trip latest flight status and hotel reservation",
                        "top_k": 5,
                    }],
                })
            if self.router_calls == 2:
                latest = payload["latest_results"][0]["id"]
                return json.dumps({
                    "reasoning_summary": "Reconcile the retrieved updates into a current state.",
                    "operations": [{
                        "op": "abstract",
                        "abstraction_type": "current_state",
                        "source_refs": [latest],
                        "focus": ["flight status", "replacement booking", "hotel status"],
                        "output_format": "json",
                    }],
                })
            if self.router_calls == 3:
                latest = payload["latest_results"][-1]["id"]
                return json.dumps({
                    "reasoning_summary": "Store the compact current state in working memory.",
                    "operations": [{
                        "op": "maintain",
                        "mode": "write",
                        "target": "current_trip_status",
                        "content": {"from_ref": latest},
                        "reason": "The final model needs the latest trip state.",
                    }],
                })
            return json.dumps({
                "reasoning_summary": "The necessary current state is available.",
                "operations": [{
                    "op": "stop",
                    "reason": "Working memory contains the latest flight and hotel status.",
                }],
            })

        if "abstraction component" in system_prompt:
            return json.dumps({
                "content": {
                    "flight": "cancelled",
                    "replacement_booked": False,
                    "hotel": "booked",
                },
                "uncertainties": [],
                "supporting_refs": [],
            })

        return "Your Seattle flight was cancelled, no replacement flight has been booked, and the hotel remains booked."


def demo() -> None:
    records = [
        ContextRecord(id="record_1", text="United 382 was booked for the Seattle trip.", metadata={"trip": "Seattle"}),
        ContextRecord(id="record_2", text="United 382 was later cancelled. No replacement was booked.", metadata={"trip": "Seattle"}),
        ContextRecord(id="record_3", text="The downtown hotel reservation remains active.", metadata={"trip": "Seattle"}),
    ]
    llm = DemoLLM()
    agent = AdaptiveContextRouter(router_llm=llm, abstraction_llm=llm, execution_llm=llm, retriever=Retriever(records))
    output = agent.run("What is the current status of my Seattle trip?")
    print(json.dumps(dataclasses.asdict(output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    demo()
