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

"""Evaluate inference baselines under one answer/judge and token-cost contract."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import importlib
import json
import math
import os
import re
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import mem_router.policy.compact as framework  # noqa: E402
from mem_router.data import manifest  # noqa: E402
from mem_router.evaluation.metrics import normalize, obvious_abstention, token_f1  # noqa: E402
from mem_router.evaluation.policy import (  # noqa: E402
    StatefulOpenAIChatModel,
    evaluate_one as evaluate_router_one,
)
import mem_router.evaluation.policy as trajectory_evaluator  # noqa: E402
from mem_router.evaluation.judge import (  # noqa: E402
    DEFAULT_GEMINI_BASE_URL,
    DEFAULT_GEMINI_MODEL,
    SharedRequestRateLimiter,
    TrackedModel,
    Usage,
    judge_answer,
)
from mem_router.runtime.run import FRAMEWORKS, make_embedding  # noqa: E402
from mem_router.data.records import EXPAND_FLAG, expand_source_records  # noqa: E402

BASELINES = (
    "direct",
    "long_context",
    "standard_rag",
    "ir_cot",
    "interact_rag",
    "primitive_only",
)


def retryable_failure(row: Mapping[str, Any]) -> bool:
    """Return whether a completed row needs another inference attempt."""
    return bool(row.get("error") or row.get("judge_error"))

DIRECT_EXECUTOR_PROMPT = """
Answer the task directly. Return only the concise final answer without
explanation. If the answer cannot be determined, return exactly: I don't know
""".strip()

EVIDENCE_EXECUTOR_PROMPT = """
Answer the task using the supplied evidence and its source contract. The
evidence may contain facts, computed values, or demonstrations whose patterns
must be applied to the task. Perform the final reasoning yourself.

Return only the concise final answer without explanation. If the evidence is
genuinely insufficient or contradictory, return exactly: I don't know
""".strip()


# Adapted from the official ICLR 2026 supplementary snapshot supplied with
# Interact-RAG. The original workflow uses OpenAI function calling; this
# evaluator asks the same Qwen controller to emit the function arguments as
# JSON because our raw vLLM servers intentionally do not enable a
# model-specific tool-call parser. The available parameters and retrieval
# semantics are preserved below.
INTERACT_PLANNER_PROMPT = """
You are the Global Planner in a training-free Interact-RAG workflow. A corpus
search tool is available, but you must only plan here and must not answer from
internal knowledge.

Analyze the task, identify entities and constraints, and produce a concise
research plan. A direct task may need one search. A complex task should be
split into simple sub-tasks, identifying up to two searches that can be
performed in parallel. End with a numbered section titled `Primary Plan:`.
""".strip()

INTERACT_FIRST_REASONER_PROMPT = """
You are the Adaptive Reasoner in a training-free Interact-RAG workflow. This is
the first research step. Continue naturally from the supplied plan: identify
the first information need and recommend effective search parameters. You may
recommend a semantic query, exact BM25 keywords, a fusion weight, an entity
anchor, document inclusion/exclusion, and a retrieval size. Do not answer from
internal knowledge and do not emit JSON. Keep the analysis concise.
""".strip()

INTERACT_REASONER_PROMPT = """
You are the Adaptive Reasoner in a training-free Interact-RAG workflow. Review
the plan and interaction state, briefly summarize useful evidence, identify
what remains missing, and recommend exactly one next path:

- PROCEED when the previous search resolved a sub-task and another is needed;
- CONCLUDE when the gathered evidence resolves the complete task;
- REFLECT & REFINE when retrieval was ineffective and its parameters should be
  changed.

Recommend up to two parallel searches when appropriate. Do not execute a
search, emit JSON, or answer from internal knowledge. Keep the analysis concise.
""".strip()

INTERACT_EXECUTOR_PROMPT = """
You are the Executor in a training-free Interact-RAG workflow. Follow the
Adaptive Reasoner's instruction. Choose exactly one of these JSON outputs.

To search, return:
{
  "action": "SEARCH",
  "search_plans": [
    {
      "semantic_query": "required descriptive semantic query",
      "bm25_query_keywords": ["optional exact phrase", "optional identifier"],
      "bm25_weight": 0.3,
      "entity_match": "optional named entity",
      "include_doc_ids": ["optional previously useful record id"],
      "exclude_doc_ids": ["optional irrelevant record id"],
      "top_k": 3
    }
  ]
}

`search_plans` may contain at most two plans. Semantic search is always run.
BM25 keyword search is optional and is fused with semantic results using
`bm25_weight`, which must be between 0 and 1. `entity_match` requests focused
supplementary snippets. `include_doc_ids` and `exclude_doc_ids` shape the
working context. `top_k` must be between 3 and 5.

When the evidence is sufficient, return:
{"action": "CONCLUDE", "answer": "concise evidence-grounded answer"}

Return only one JSON object. Do not use internal knowledge to conclude.
""".strip()

INTERACT_REPAIR_PROMPT = """
Repair the candidate into exactly one valid Interact-RAG Executor JSON object.
Preserve its intended search parameters or answer. Return JSON only, with
action SEARCH or CONCLUDE and the schema previously specified.
""".strip()

def zero_usage() -> dict[str, int]:
    return Usage().as_dict()


def external_model(role: str, limiter: SharedRequestRateLimiter) -> TrackedModel:
    key = (
        os.getenv(f"TRAJECTORY_{role.upper()}_API_KEY")
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("LLM_API_KEY")
    )
    if not key:
        raise RuntimeError("GEMINI_API_KEY or LLM_API_KEY is required")
    model = os.getenv(f"TRAJECTORY_{role.upper()}_MODEL", DEFAULT_GEMINI_MODEL)
    base_url = os.getenv(
        f"TRAJECTORY_{role.upper()}_BASE_URL", DEFAULT_GEMINI_BASE_URL
    )
    client = framework.OpenAICompatibleChatModel(
        model=model,
        api_key=key,
        base_url=base_url,
        include_temperature=True,
        reasoning_effort=(
            os.getenv(f"TRAJECTORY_{role.upper()}_REASONING_EFFORT")
            or os.getenv("LLM_REASONING_EFFORT")
        ),
        max_retries=int(os.getenv("TRAJECTORY_API_MAX_RETRIES", "8")),
    )
    return TrackedModel(
        client,
        role=role,
        before_request=limiter.acquire,
        forced_temperature=0.0,
    )


class PromptBudget:
    """Apply the Qwen tokenizer to the final Gemini input when available."""

    def __init__(
        self,
        tokenizer_path: str,
        max_input_tokens: int,
        fallback_chars_per_token: float,
    ) -> None:
        self.max_input_tokens = max_input_tokens
        self.fallback_chars_per_token = fallback_chars_per_token
        self.tokenizer = None
        if tokenizer_path:
            from transformers import AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(
                tokenizer_path,
                trust_remote_code=True,
            )

    def count(self, text: str) -> int:
        if self.tokenizer is not None:
            return len(self.tokenizer.encode(text, add_special_tokens=False))
        return math.ceil(len(text) / self.fallback_chars_per_token)

    def fits(self, system_prompt: str, user_prompt: str) -> bool:
        return self.count(system_prompt + "\n" + user_prompt) <= self.max_input_tokens


def split_text(text: str, *, size: int, overlap: int) -> list[str]:
    value = str(text)
    if not value:
        return []
    if size < 1 or overlap < 0 or overlap >= size:
        raise ValueError("chunk size must be positive and overlap smaller than size")
    chunks = []
    start = 0
    while start < len(value):
        chunks.append(value[start : start + size])
        if start + size >= len(value):
            break
        start += size - overlap
    return chunks


def _file_rows(path: Path) -> Iterable[Mapping[str, Any]]:
    suffix = path.suffix.casefold()
    if suffix == ".parquet":
        import pyarrow.parquet as pq

        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=128):
            yield from batch.to_pylist()
        return
    if suffix in {".csv", ".tsv"}:
        with path.open(encoding="utf-8", errors="replace", newline="") as handle:
            yield from csv.DictReader(
                handle,
                delimiter="\t" if suffix == ".tsv" else ",",
            )
        return
    yield {"text": path.read_text(encoding="utf-8", errors="replace")}


def materialize_record(
    record: Mapping[str, Any],
    *,
    chunk_chars: int,
    chunk_overlap: int,
    max_file_rows: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    record_id = str(record["record_id"])
    text = str(record.get("text", ""))
    metadata = dict(record.get("metadata", {}))
    chunks: list[dict[str, Any]] = []
    file_rows_seen = 0
    file_rows_truncated = False
    path_value = str(metadata.get("absolute_path", "")).strip()
    if metadata.get(EXPAND_FLAG) and path_value:
        expanded = expand_source_records(
            [record], max_file_records=max_file_rows
        )
        for source in expanded:
            for piece_index, piece in enumerate(
                split_text(
                    str(source["text"]),
                    size=chunk_chars,
                    overlap=chunk_overlap,
                )
            ):
                chunks.append({
                    "chunk_id": f"{source['record_id']}:text:{piece_index}",
                    "record_id": str(source["record_id"]),
                    "text": piece,
                })
        return chunks, {
            "record_id": record_id,
            "file_backed": True,
            "file_rows_seen": len(expanded),
            "file_rows_truncated": False,
        }
    if not text and path_value and Path(path_value).is_file():
        buffer = ""
        for row_index, row in enumerate(_file_rows(Path(path_value))):
            if row_index >= max_file_rows:
                file_rows_truncated = True
                break
            file_rows_seen += 1
            serialized = json.dumps(
                row, ensure_ascii=False, sort_keys=True, default=str
            )
            if buffer and len(buffer) + len(serialized) + 1 > chunk_chars:
                chunks.append({
                    "chunk_id": f"{record_id}:file:{len(chunks)}",
                    "record_id": record_id,
                    "text": buffer,
                })
                buffer = ""
            if len(serialized) > chunk_chars:
                for piece in split_text(
                    serialized, size=chunk_chars, overlap=chunk_overlap
                ):
                    chunks.append({
                        "chunk_id": f"{record_id}:file:{len(chunks)}",
                        "record_id": record_id,
                        "text": piece,
                    })
            else:
                buffer = serialized if not buffer else buffer + "\n" + serialized
        if buffer:
            chunks.append({
                "chunk_id": f"{record_id}:file:{len(chunks)}",
                "record_id": record_id,
                "text": buffer,
            })
    else:
        for index, piece in enumerate(
            split_text(text, size=chunk_chars, overlap=chunk_overlap)
        ):
            chunks.append({
                "chunk_id": f"{record_id}:text:{index}",
                "record_id": record_id,
                "text": piece,
            })
    return chunks, {
        "record_id": record_id,
        "file_backed": bool(not text and path_value),
        "file_rows_seen": file_rows_seen,
        "file_rows_truncated": file_rows_truncated,
    }


def materialize_source(example: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    chunk_chars = int(os.getenv("BASELINE_CHUNK_CHARS", "1800"))
    chunk_overlap = int(os.getenv("BASELINE_CHUNK_OVERLAP", "200"))
    max_file_rows = int(os.getenv("BASELINE_MAX_FILE_ROWS", "100000"))
    chunks = []
    records = []
    for record in example["records"]:
        current, diagnostics = materialize_record(
            record,
            chunk_chars=chunk_chars,
            chunk_overlap=chunk_overlap,
            max_file_rows=max_file_rows,
        )
        chunks.extend(current)
        records.append(diagnostics)
    return chunks, {
        "source_records": len(example["records"]),
        "source_chunks": len(chunks),
        "source_chars": sum(len(row["text"]) for row in chunks),
        "records": records,
    }


def executor_payload(example: Mapping[str, Any], evidence: list[dict[str, Any]]) -> str:
    return json.dumps(
        {
            "task": example["task"],
            "source_contract": {
                "description": example.get("source_description", ""),
                "schema": example.get("source_schema", {}),
            },
            "accepted_evidence": evidence,
        },
        ensure_ascii=False,
        indent=2,
        default=str,
    )


def pack_long_context(
    example: Mapping[str, Any],
    chunks: list[dict[str, Any]],
    budget: PromptBudget,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Pack an original-order prefix with bounded tokenizer passes.

    The former append-and-retokenize loop was quadratic and unsuitable for a
    million-token control. We tokenize the full payload once, estimate a prefix,
    and refine it multiplicatively. A 0.5% margin covers tokenizer/template
    differences between the local Qwen estimate and Gemini's server tokenizer.
    """
    if not chunks:
        final_prompt = executor_payload(example, [])
        estimated = budget.count(EVIDENCE_EXECUTOR_PROMPT + "\n" + final_prompt)
        return [], {
            "packing": "original_order_prefix_qwen_token_budget",
            "max_input_tokens": budget.max_input_tokens,
            "estimated_input_tokens": estimated,
            "selected_chunks": 0,
            "selected_chars": 0,
            "source_truncated": False,
        }

    target = max(1, int(budget.max_input_tokens * 0.995))
    full_prompt = executor_payload(example, chunks)
    full_count = budget.count(EVIDENCE_EXECUTOR_PROMPT + "\n" + full_prompt)
    if full_count <= target:
        selected = list(chunks)
        estimated = full_count
    else:
        count = max(1, min(len(chunks) - 1, int(len(chunks) * target / full_count)))
        selected = list(chunks[:count])
        estimated = 0
        for _ in range(8):
            prompt = executor_payload(example, selected)
            estimated = budget.count(EVIDENCE_EXECUTOR_PROMPT + "\n" + prompt)
            if estimated > target:
                count = max(1, int(count * target / estimated * 0.995))
            elif estimated < int(target * 0.985) and count < len(chunks):
                proposed = min(
                    len(chunks),
                    max(count + 1, int(count * target / max(1, estimated) * 0.995)),
                )
                if proposed == count:
                    break
                count = proposed
            else:
                break
            selected = list(chunks[:count])
        while estimated > target and len(selected) > 1:
            remove = max(1, int(len(selected) * (estimated - target) / estimated) + 1)
            selected = selected[:-remove]
            prompt = executor_payload(example, selected)
            estimated = budget.count(EVIDENCE_EXECUTOR_PROMPT + "\n" + prompt)
        if estimated > target and selected:
            base = selected[:-1]
            final_chunk = selected[-1]
            low, high = 0, len(str(final_chunk["text"]))
            while low < high:
                middle = (low + high + 1) // 2
                partial = {**final_chunk, "text": str(final_chunk["text"])[:middle]}
                prompt = executor_payload(example, base + [partial])
                if budget.count(EVIDENCE_EXECUTOR_PROMPT + "\n" + prompt) <= target:
                    low = middle
                else:
                    high = middle - 1
            selected = base
            if low:
                selected.append({
                    **final_chunk,
                    "text": str(final_chunk["text"])[:low],
                })
            prompt = executor_payload(example, selected)
            estimated = budget.count(EVIDENCE_EXECUTOR_PROMPT + "\n" + prompt)
    return selected, {
        "packing": "original_order_prefix_qwen_token_budget",
        "max_input_tokens": budget.max_input_tokens,
        "target_input_tokens_with_margin": target,
        "estimated_input_tokens": estimated,
        "full_estimated_input_tokens": full_count,
        "selected_chunks": len(selected),
        "selected_chars": sum(len(row["text"]) for row in selected),
        "source_truncated": (
            len(selected) < len(chunks)
            or sum(len(str(row["text"])) for row in selected)
            < sum(len(str(row["text"])) for row in chunks)
        ),
    }


def cosine(left: list[float], right: list[float]) -> float:
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    return numerator / (left_norm * right_norm) if left_norm and right_norm else 0.0


def semantic_search(
    query: str,
    chunks: list[dict[str, Any]],
    embedding_model: Any,
    *,
    top_k: int,
) -> list[dict[str, Any]]:
    if embedding_model is None:
        raise RuntimeError("EMBEDDING_MODEL is required for semantic retrieval")
    if not chunks:
        return []
    query_embedding = embedding_model.embed([query])[0]
    document_embeddings = []
    batch_size = int(os.getenv("BASELINE_EMBEDDING_BATCH_SIZE", "64"))
    for start in range(0, len(chunks), batch_size):
        document_embeddings.extend(
            embedding_model.embed(
                [row["text"] for row in chunks[start : start + batch_size]]
            )
        )
    ranked = sorted(
        (
            (cosine(query_embedding, vector), index)
            for index, vector in enumerate(document_embeddings)
        ),
        key=lambda item: (-item[0], item[1]),
    )
    return [
        {**chunks[index], "score": round(float(score), 6)}
        for score, index in ranked[: min(top_k, len(ranked))]
    ]


_INTERACT_TOKEN_RE = re.compile(r"(?u)\b\w+\b")


def interact_terms(value: Any) -> list[str]:
    """Tokenize lexical queries without changing the semantic retriever."""
    return _INTERACT_TOKEN_RE.findall(str(value).casefold())


def minmax_scores(values: Mapping[str, float]) -> dict[str, float]:
    if not values:
        return {}
    low = min(values.values())
    high = max(values.values())
    if low == high:
        return {key: 1.0 for key in values}
    return {key: (value - low) / (high - low) for key, value in values.items()}


class InteractRetrievalEngine:
    """Per-example Interact-RAG engine over the existing normalized records.

    Dense search is exactly the configured embedding service (BGE-M3 in the
    launcher). BM25 is an in-memory lexical index over the same chunks, which
    keeps every lookup scoped to the current example and avoids cross-example
    leakage or a second persistent corpus.
    """

    def __init__(self, chunks: list[dict[str, Any]], embedding_model: Any) -> None:
        if embedding_model is None:
            raise RuntimeError("EMBEDDING_MODEL is required for Interact-RAG")
        self.chunks = [dict(row) for row in chunks]
        self.embedding_model = embedding_model
        self.embedding_batch_size = int(
            os.getenv("BASELINE_EMBEDDING_BATCH_SIZE", "64")
        )
        self.document_embeddings: list[list[float]] = []
        for start in range(0, len(self.chunks), self.embedding_batch_size):
            self.document_embeddings.extend(
                embedding_model.embed(
                    [
                        str(row.get("text", ""))
                        for row in self.chunks[
                            start : start + self.embedding_batch_size
                        ]
                    ]
                )
            )
        self.query_embedding_cache: dict[str, list[float]] = {}
        self.term_frequencies: list[Counter[str]] = []
        self.document_frequencies: Counter[str] = Counter()
        self.document_lengths: list[int] = []
        for row in self.chunks:
            terms = interact_terms(row.get("text", ""))
            frequencies = Counter(terms)
            self.term_frequencies.append(frequencies)
            self.document_frequencies.update(frequencies.keys())
            self.document_lengths.append(len(terms))
        self.average_document_length = (
            sum(self.document_lengths) / len(self.document_lengths)
            if self.document_lengths
            else 0.0
        )

    def semantic_search(self, query: str, top_k: int) -> list[dict[str, Any]]:
        if not self.chunks:
            return []
        query_key = str(query)
        query_embedding = self.query_embedding_cache.get(query_key)
        if query_embedding is None:
            query_embedding = self.embedding_model.embed([query_key])[0]
            self.query_embedding_cache[query_key] = query_embedding
        ranked = sorted(
            (
                (cosine(query_embedding, vector), index)
                for index, vector in enumerate(self.document_embeddings)
            ),
            key=lambda item: (-item[0], item[1]),
        )
        return [
            {
                **self.chunks[index],
                "score": float(score),
                "semantic_score": float(score),
                "bm25_score": None,
            }
            for score, index in ranked[: min(top_k, len(ranked))]
        ]

    def bm25_search(
        self,
        keywords: Iterable[str] | str,
        top_k: int,
        *,
        require_phrase: str = "",
    ) -> list[dict[str, Any]]:
        if isinstance(keywords, str):
            query_terms = interact_terms(keywords)
        else:
            query_terms = []
            for keyword in keywords:
                query_terms.extend(interact_terms(keyword))
        if not query_terms or not self.chunks:
            return []
        query_counts = Counter(query_terms)
        corpus_size = len(self.chunks)
        average_length = max(self.average_document_length, 1.0)
        k1 = float(os.getenv("BASELINE_INTERACT_BM25_K1", "1.5"))
        b = float(os.getenv("BASELINE_INTERACT_BM25_B", "0.75"))
        phrase = str(require_phrase).casefold().strip()
        scored: list[tuple[float, int]] = []
        for index, (frequencies, length) in enumerate(
            zip(self.term_frequencies, self.document_lengths, strict=False)
        ):
            searchable = (
                str(self.chunks[index].get("record_id", ""))
                + "\n"
                + str(self.chunks[index].get("text", ""))
            ).casefold()
            if phrase and phrase not in searchable:
                continue
            score = 0.0
            for term, query_frequency in query_counts.items():
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                document_frequency = self.document_frequencies.get(term, 0)
                inverse_frequency = math.log(
                    1.0
                    + (corpus_size - document_frequency + 0.5)
                    / (document_frequency + 0.5)
                )
                denominator = frequency + k1 * (
                    1.0 - b + b * length / average_length
                )
                score += (
                    query_frequency
                    * inverse_frequency
                    * frequency
                    * (k1 + 1.0)
                    / denominator
                )
            if score > 0.0:
                scored.append((score, index))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [
            {
                **self.chunks[index],
                "score": float(score),
                "semantic_score": None,
                "bm25_score": float(score),
            }
            for score, index in scored[: min(top_k, len(scored))]
        ]

    @staticmethod
    def _record_id(row: Mapping[str, Any]) -> str:
        return str(row.get("record_id", ""))

    @staticmethod
    def _evidence_row(
        row: Mapping[str, Any], *, retrieval_kind: str
    ) -> dict[str, Any]:
        return {
            "chunk_id": str(row.get("chunk_id", "")),
            "record_id": str(row.get("record_id", "")),
            "text": str(row.get("text", "")),
            "semantic_score": row.get("semantic_score"),
            "bm25_score": row.get("bm25_score"),
            "combined_score": row.get("combined_score", row.get("score")),
            "retrieval_kind": retrieval_kind,
        }

    def _entity_snippets(
        self,
        entity: str,
        semantic_query: str,
        keywords: list[str],
        selected_chunk_ids: set[str],
    ) -> list[dict[str, Any]]:
        entity_value = str(entity).strip()
        if not entity_value:
            return []
        entity_chunks = self.bm25_search(
            [entity_value, semantic_query, *keywords],
            top_k=20,
            require_phrase=entity_value,
        )
        snippets: list[dict[str, Any]] = []
        for row in entity_chunks:
            if str(row.get("chunk_id", "")) in selected_chunk_ids:
                continue
            sentences = [
                sentence.strip()
                for sentence in re.split(
                    r"(?<=[.!?])\s+", str(row.get("text", "")).strip()
                )
                if sentence.strip()
            ]
            if not sentences:
                continue
            entity_lower = entity_value.casefold()
            matching = [
                index
                for index, sentence in enumerate(sentences)
                if entity_lower in sentence.casefold()
            ]
            index = matching[0] if matching else 0
            snippet = " ".join(sentences[index : index + 2])
            snippets.append({
                "chunk_id": f"{row.get('chunk_id', '')}:entity:{index}",
                "record_id": str(row.get("record_id", "")),
                "text": snippet,
                "semantic_score": None,
                "bm25_score": row.get("bm25_score"),
                "combined_score": row.get("bm25_score"),
                "retrieval_kind": "entity_match",
            })
            if len(snippets) >= 3:
                break
        return snippets

    def execute_search_plan(
        self, plan: Mapping[str, Any]
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        semantic_query = str(plan["semantic_query"])
        keywords = [str(value) for value in plan.get("bm25_query_keywords", [])]
        bm25_weight = max(0.0, min(float(plan.get("bm25_weight", 0.3)), 1.0))
        top_k = max(3, min(int(plan.get("top_k", 3)), 5))
        include_ids = {str(value) for value in plan.get("include_doc_ids", [])}
        operations = ["semantic_search"]
        if top_k != 3:
            operations.append("adjust_scale")
        exclude_ids = {str(value) for value in plan.get("exclude_doc_ids", [])}
        fusion_fetch_k = min(20, len(self.chunks))
        semantic = self.semantic_search(semantic_query, fusion_fetch_k)
        semantic_by_id = {
            str(row["chunk_id"]): float(row["semantic_score"])
            for row in semantic
        }
        bm25: list[dict[str, Any]] = []
        if keywords:
            operations.extend(["exact_search", "weighted_fusion"])
            bm25 = self.bm25_search(keywords, fusion_fetch_k)
            bm25_by_id = {
                str(row["chunk_id"]): float(row["bm25_score"])
                for row in bm25
            }
            normalized_semantic = minmax_scores(semantic_by_id)
            normalized_bm25 = minmax_scores(bm25_by_id)
            rows_by_id = {
                str(row["chunk_id"]): dict(row) for row in [*semantic, *bm25]
            }
            fused = []
            for chunk_id, row in rows_by_id.items():
                combined = (
                    (1.0 - bm25_weight) * normalized_semantic.get(chunk_id, 0.0)
                    + bm25_weight * normalized_bm25.get(chunk_id, 0.0)
                )
                fused.append({
                    **row,
                    "semantic_score": semantic_by_id.get(chunk_id),
                    "bm25_score": bm25_by_id.get(chunk_id),
                    "combined_score": combined,
                })
            fused.sort(
                key=lambda row: (
                    -float(row.get("combined_score", 0.0)),
                    str(row.get("chunk_id", "")),
                )
            )
            main_results = fused
            retrieval_kind = "weighted_fusion"
        else:
            main_results = semantic
            retrieval_kind = "semantic_search"
        if exclude_ids:
            operations.append("exclude_docs")
            main_results = [
                row
                for row in main_results
                if self._record_id(row) not in exclude_ids
            ]
        selected = [
            self._evidence_row(row, retrieval_kind=retrieval_kind)
            for row in main_results[:top_k]
        ]
        selected_chunk_ids = {row["chunk_id"] for row in selected}
        if include_ids:
            operations.append("include_docs")
            minimum_score = float(
                os.getenv("BASELINE_INTERACT_INCLUDE_MIN_SCORE", "0.8")
            )
            included_candidates = [
                row
                for row in semantic
                if self._record_id(row) in include_ids
                and self._record_id(row) not in exclude_ids
                and float(row.get("semantic_score", 0.0)) >= minimum_score
                and str(row.get("chunk_id", "")) not in selected_chunk_ids
            ]
            for row in included_candidates[: max(1, top_k // 2)]:
                evidence_row = self._evidence_row(
                    row, retrieval_kind="include_docs"
                )
                selected.append(evidence_row)
                selected_chunk_ids.add(evidence_row["chunk_id"])
        entity = str(plan.get("entity_match", "")).strip()
        if entity:
            operations.append("entity_match")
            selected.extend(
                self._entity_snippets(
                    entity,
                    semantic_query,
                    keywords,
                    selected_chunk_ids,
                )
            )
        diagnostics = {
            "semantic_query": semantic_query,
            "bm25_query_keywords": keywords,
            "bm25_weight": bm25_weight,
            "entity_match": entity or None,
            "include_doc_ids": sorted(include_ids),
            "exclude_doc_ids": sorted(exclude_ids),
            "top_k": top_k,
            "operations": operations,
            "semantic_candidates": len(semantic),
            "bm25_candidates": len(bm25),
            "returned": len(selected),
        }
        return selected, diagnostics


def extract_json_object(text: str) -> dict[str, Any]:
    stripped = str(text).strip()
    try:
        value = json.loads(stripped)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    for index, character in enumerate(stripped):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(stripped[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    answer_match = re.search(r"<answer>(.*?)</answer>", stripped, re.DOTALL)
    if answer_match:
        return {"action": "CONCLUDE", "answer": answer_match.group(1).strip()}
    raise ValueError("no JSON object or <answer> block found")


def normalize_interact_action(value: Mapping[str, Any]) -> dict[str, Any]:
    action = str(value.get("action", "")).strip().upper()
    if not action and value.get("semantic_query"):
        action = "SEARCH"
        value = {"action": action, "search_plans": [dict(value)]}
    if action in {"ANSWER", "FINISH"}:
        action = "CONCLUDE"
    if action == "CONCLUDE":
        answer = str(value.get("answer", "")).strip()
        if not answer:
            raise ValueError("CONCLUDE requires a non-empty answer")
        return {"action": "CONCLUDE", "answer": answer}
    if action != "SEARCH":
        raise ValueError("action must be SEARCH or CONCLUDE")
    raw_plans = value.get("search_plans")
    if raw_plans is None:
        raw_plan = value.get("search_plan")
        raw_plans = [raw_plan] if raw_plan else []
    if not isinstance(raw_plans, list) or not raw_plans:
        raise ValueError("SEARCH requires a non-empty search_plans list")
    plans = []
    for raw_plan in raw_plans[:2]:
        if not isinstance(raw_plan, Mapping):
            raise ValueError("every search plan must be an object")
        semantic_query = str(raw_plan.get("semantic_query", "")).strip()
        if not semantic_query:
            raise ValueError("semantic_query is required")
        keywords = raw_plan.get("bm25_query_keywords", [])
        if isinstance(keywords, str):
            keywords = [keywords]
        if not isinstance(keywords, list):
            raise ValueError("bm25_query_keywords must be a list")
        try:
            weight = float(raw_plan.get("bm25_weight", 0.3))
            top_k = int(raw_plan.get("top_k", 3))
        except (TypeError, ValueError) as exc:
            raise ValueError("bm25_weight and top_k must be numeric") from exc
        include_ids = raw_plan.get("include_doc_ids") or []
        exclude_ids = raw_plan.get("exclude_doc_ids") or []
        if isinstance(include_ids, str):
            include_ids = [include_ids]
        if isinstance(exclude_ids, str):
            exclude_ids = [exclude_ids]
        plan = {
            "semantic_query": semantic_query,
            "bm25_query_keywords": [
                str(item).strip() for item in keywords if str(item).strip()
            ],
            "bm25_weight": max(0.0, min(weight, 1.0)),
            "entity_match": str(raw_plan.get("entity_match", "")).strip(),
            "include_doc_ids": [str(item) for item in include_ids],
            "exclude_doc_ids": [str(item) for item in exclude_ids],
            "top_k": max(3, min(top_k, 5)),
        }
        plans.append(plan)
    return {"action": "SEARCH", "search_plans": plans}


def stateless_router_call(
    router: StatefulOpenAIChatModel,
    *,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    json_mode: bool = False,
) -> str:
    previous_json_mode = router.json_object_mode
    router.messages = []
    router.json_object_mode = json_mode
    try:
        return router.complete(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.0,
            max_tokens=max_tokens,
        )
    finally:
        router.messages = []
        router.json_object_mode = previous_json_mode


def interact_question_payload(example: Mapping[str, Any]) -> str:
    return json.dumps(
        {
            "task": example["task"],
            "source_contract": {
                "description": example.get("source_description", ""),
                "schema": example.get("source_schema", {}),
            },
        },
        ensure_ascii=False,
        indent=2,
        default=str,
    )


def interact_rag_evidence(
    example: Mapping[str, Any],
    chunks: list[dict[str, Any]],
    router: StatefulOpenAIChatModel,
    embedding_model: Any,
    *,
    max_rounds: int,
    max_evidence_chars: int,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
]:
    """Run the official three-role workflow under our shared inference contract."""
    engine = InteractRetrievalEngine(chunks, embedding_model)
    question = interact_question_payload(example)
    max_tokens = int(os.getenv("TRAJECTORY_ROUTER_MAX_TOKENS", "1600"))
    max_repairs = int(os.getenv("BASELINE_INTERACT_MAX_REPAIRS", "1"))
    plan = stateless_router_call(
        router,
        system_prompt=INTERACT_PLANNER_PROMPT,
        user_prompt=question,
        max_tokens=max_tokens,
    ).strip()
    evidence: list[dict[str, Any]] = []
    trace: list[dict[str, Any]] = []
    validation_events: list[dict[str, Any]] = []
    operations: Counter[str] = Counter()
    excluded_ids: set[str] = set()
    terminal_reason = "max_rounds"
    reasoner_calls = 0
    executor_calls = 0
    repair_calls = 0
    for round_index in range(max_rounds):
        compact_state = {
            "task_and_source_contract": json.loads(question),
            "primary_plan": plan,
            "round": round_index + 1,
            "excluded_doc_ids": sorted(excluded_ids),
            "accepted_evidence": evidence,
            "previous_actions": [
                {
                    "round": row.get("round"),
                    "action": row.get("action"),
                    "results": row.get("results"),
                }
                for row in trace[-4:]
            ],
        }
        reasoner = stateless_router_call(
            router,
            system_prompt=(
                INTERACT_FIRST_REASONER_PROMPT
                if round_index == 0
                else INTERACT_REASONER_PROMPT
            ),
            user_prompt=json.dumps(
                compact_state, ensure_ascii=False, indent=2, default=str
            ),
            max_tokens=max_tokens,
        ).strip()
        reasoner_calls += 1
        executor_input = {
            **compact_state,
            "adaptive_reasoner_instruction": reasoner,
        }
        raw_action = stateless_router_call(
            router,
            system_prompt=INTERACT_EXECUTOR_PROMPT,
            user_prompt=json.dumps(
                executor_input, ensure_ascii=False, indent=2, default=str
            ),
            max_tokens=max_tokens,
            json_mode=True,
        ).strip()
        executor_calls += 1
        repairs = 0
        parse_error = None
        normalized_action = None
        while True:
            try:
                normalized_action = normalize_interact_action(
                    extract_json_object(raw_action)
                )
                break
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                parse_error = f"{type(exc).__name__}: {exc}"
                if repairs >= max_repairs:
                    break
                raw_action = stateless_router_call(
                    router,
                    system_prompt=(
                        INTERACT_EXECUTOR_PROMPT + "\n\n" + INTERACT_REPAIR_PROMPT
                    ),
                    user_prompt=json.dumps(
                        {
                            "candidate": raw_action,
                            "validation_error": parse_error,
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    max_tokens=max_tokens,
                    json_mode=True,
                ).strip()
                repairs += 1
                repair_calls += 1
        event = {
            "round": round_index,
            "success": normalized_action is not None,
            "repair_count": repairs,
            "parse_error": parse_error if normalized_action is None else None,
        }
        validation_events.append(event)
        if normalized_action is None:
            trace.append({
                "round": round_index,
                "reasoner": reasoner,
                "action": {"action": "INTERACT_PARSE_ERROR"},
                "results": [],
                "parse_error": parse_error,
            })
            continue
        if normalized_action["action"] == "CONCLUDE":
            terminal_reason = "controller_concluded"
            trace.append({
                "round": round_index,
                "reasoner": reasoner,
                "action": {
                    "action": "INTERACT_CONCLUDE",
                    "controller_answer": normalized_action["answer"],
                },
                "results": [],
            })
            break
        round_results = []
        for search_plan in normalized_action["search_plans"]:
            excluded_ids.update(search_plan.get("exclude_doc_ids", []))
            if excluded_ids:
                evidence = [
                    row
                    for row in evidence
                    if str(row.get("record_id", "")) not in excluded_ids
                ]
            retrieved, diagnostics = engine.execute_search_plan(search_plan)
            operations.update(diagnostics["operations"])
            round_results.append(diagnostics)
            by_chunk_id = {
                str(row.get("chunk_id", "")): row for row in evidence
            }
            for row in retrieved:
                if str(row.get("record_id", "")) in excluded_ids:
                    continue
                by_chunk_id.setdefault(str(row.get("chunk_id", "")), row)
            evidence = bound_evidence(
                list(by_chunk_id.values()), max_evidence_chars
            )
        trace.append({
            "round": round_index,
            "reasoner": reasoner,
            "action": {
                "action": "INTERACT_SEARCH_PLAN",
                "search_plans": normalized_action["search_plans"],
            },
            "results": round_results,
        })
    if validation_events:
        validation_events[-1]["terminal_reason"] = terminal_reason
    diagnostics = {
        "workflow": "global_planner_adaptive_reasoner_executor",
        "planner_calls": 1,
        "reasoner_calls": reasoner_calls,
        "executor_calls": executor_calls,
        "repair_calls": repair_calls,
        "retrieval_queries": int(operations["semantic_search"]),
        "selected_chunks": len(evidence),
        "interact_operation_counts": dict(sorted(operations.items())),
        "terminal_reason": terminal_reason,
        "method_contract": {
            "semantic_retriever": "configured project retriever (BGE-M3 launcher)",
            "lexical_retriever": "per-example BM25",
            "max_rounds": max_rounds,
            "max_parallel_searches": 2,
            "top_k_range": [3, 5],
            "thinking": False,
            "router_temperature": 0.0,
            "shared_gemini_executor": True,
            "shared_gemini_judge": True,
            "controlled_deviations": [
                "JSON tool arguments replace provider-specific function calling",
                "Qwen3.5-9B replaces Qwen3-8B",
                "BGE-M3 replaces E5",
                "per-example supplied sources replace the 2018 Wikipedia corpus",
                "Gemini executor produces the reported answer",
                "deterministic no-thinking decoding replaces temperature 0.6",
            ],
        },
    }
    return evidence, trace, validation_events, diagnostics


def bound_evidence(rows: list[dict[str, Any]], max_chars: int) -> list[dict[str, Any]]:
    selected = []
    used = 0
    for row in rows:
        serialized = json.dumps(row, ensure_ascii=False, default=str)
        remaining = max_chars - used
        if remaining <= 0:
            break
        if len(serialized) <= remaining:
            selected.append(row)
            used += len(serialized)
            continue
        text = str(row.get("text", ""))
        overhead = len(serialized) - len(text)
        keep = max(0, remaining - overhead)
        if keep:
            selected.append({**row, "text": text[:keep]})
        break
    return selected


def ir_cot_evidence(
    example: Mapping[str, Any],
    chunks: list[dict[str, Any]],
    router: StatefulOpenAIChatModel,
    embedding_model: Any,
    *,
    max_rounds: int,
    max_evidence_chars: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    from mem_router.baselines.ircot import run_zero_shot_ircot
    def generate(prompt: str) -> str:
        # The released IRCoT generator is a stateless completion call over the
        # complete context/Q/A prefix. Reset chat history to preserve that
        # behavior with the local OpenAI-compatible Qwen endpoint.
        router.messages = []
        return router.complete(
            system_prompt="",
            user_prompt=prompt,
            temperature=0.0,
            max_tokens=int(os.getenv("TRAJECTORY_ROUTER_MAX_TOKENS", "1600")),
            stop=["\n"],
        )

    def retrieve(query: str, top_k: int) -> list[dict[str, Any]]:
        return semantic_search(query, chunks, embedding_model, top_k=top_k)

    result = run_zero_shot_ircot(
        question=str(example["task"]),
        generate=generate,
        retrieve=retrieve,
        retrieval_count=int(os.getenv("BASELINE_IRCOT_TOP_K", "3")),
        max_num_sentences=max_rounds,
        max_num_evidence=int(os.getenv("BASELINE_IRCOT_MAX_EVIDENCE", "15")),
        retain_evidence=lambda rows: bound_evidence(rows, max_evidence_chars),
    )
    validation_events = [
        {
            "round": item["round"],
            "success": bool(item.get("cot_sentence")),
            "repair_count": 0,
        }
        for item in result.trace
    ]
    if validation_events:
        validation_events[-1]["terminal_reason"] = result.terminal_reason
    return result.evidence, result.trace, validation_events


def terminal_judgment(
    judge: TrackedModel,
    example: Mapping[str, Any],
    prediction: str,
) -> tuple[dict[str, Any], str | None]:
    if obvious_abstention(prediction, str(example["golden_answer"])):
        return ({
            "correct": False,
            "reason": "explicit abstention; LLM judge skipped",
            "raw": "",
        }, None)
    try:
        return (judge_answer(
            judge,
            question=str(example["task"]),
            reference_answer=str(example["golden_answer"]),
            candidate_answer=prediction,
        ), None)
    except Exception as exc:
        return ({
            "correct": False,
            "reason": "terminal judge error; prediction preserved",
            "raw": "",
        }, f"{type(exc).__name__}: {exc}")


def evaluate_static_or_ir(
    example: dict[str, Any],
    *,
    baseline: str,
    router_model: str,
    router_base_url: str,
    router_api_key: str,
    max_router_rounds: int,
    limiter: SharedRequestRateLimiter,
    budget: PromptBudget,
) -> dict[str, Any]:
    started = time.monotonic()
    executor = external_model("executor", limiter)
    judge = external_model("judge", limiter)
    router = None
    trace: list[dict[str, Any]] = []
    validation_events: list[dict[str, Any]] = []
    source_diagnostics: dict[str, Any] = {}
    evidence: list[dict[str, Any]] = []
    error = None
    judge_error = None
    prediction = ""
    try:
        if baseline == "direct":
            chunks = []
            source_diagnostics = {
                "source_records": len(example["records"]),
                "source_loaded": False,
            }
        else:
            chunks, source_diagnostics = materialize_source(example)
        if baseline == "direct":
            system_prompt = DIRECT_EXECUTOR_PROMPT
            user_prompt = str(example["task"])
            source_diagnostics["selected_chunks"] = 0
        elif baseline == "long_context":
            evidence, packing = pack_long_context(example, chunks, budget)
            source_diagnostics.update(packing)
            system_prompt = EVIDENCE_EXECUTOR_PROMPT
            user_prompt = executor_payload(example, evidence)
        elif baseline == "standard_rag":
            retrieved = semantic_search(
                str(example["task"]),
                chunks,
                make_embedding(framework),
                top_k=int(os.getenv("BASELINE_RAG_TOP_K", "3")),
            )
            evidence = bound_evidence(
                retrieved,
                int(os.getenv("TRAJECTORY_MAX_EVIDENCE_CHARS", "4000")),
            )
            source_diagnostics.update({
                "retrieval_queries": 1,
                "retrieved_chunks": len(retrieved),
                "selected_chunks": len(evidence),
            })
            trace = [{
                "round": 0,
                "action": {"action": "SEMANTIC_RETRIEVE", "query": example["task"]},
                "results": [{"returned": len(retrieved)}],
            }]
            system_prompt = EVIDENCE_EXECUTOR_PROMPT
            user_prompt = executor_payload(example, evidence)
        elif baseline in {"ir_cot", "interact_rag"}:
            router = StatefulOpenAIChatModel(
                model=router_model,
                api_key=router_api_key,
                base_url=router_base_url,
                sampling_temperature=0.0,
                sampling_top_p=1.0,
                enable_thinking=False,
                json_object_mode=False,
            )
            max_evidence_chars = int(
                os.getenv("TRAJECTORY_MAX_EVIDENCE_CHARS", "4000")
            )
            embedding_model = make_embedding(framework)
            if baseline == "ir_cot":
                evidence, trace, validation_events = ir_cot_evidence(
                    example,
                    chunks,
                    router,
                    embedding_model,
                    max_rounds=max_router_rounds,
                    max_evidence_chars=max_evidence_chars,
                )
                source_diagnostics.update({
                    "retrieval_queries": sum(
                        row.get("action", {}).get("action")
                        == "SEMANTIC_RETRIEVE"
                        for row in trace
                    ),
                    "selected_chunks": len(evidence),
                })
            else:
                evidence, trace, validation_events, interact_diagnostics = (
                    interact_rag_evidence(
                        example,
                        chunks,
                        router,
                        embedding_model,
                        max_rounds=max_router_rounds,
                        max_evidence_chars=max_evidence_chars,
                    )
                )
                source_diagnostics.update(interact_diagnostics)
            system_prompt = EVIDENCE_EXECUTOR_PROMPT
            user_prompt = executor_payload(example, evidence)
        else:
            raise ValueError(f"unsupported static/router baseline: {baseline}")
        prediction = executor.complete(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.0,
            max_tokens=int(os.getenv("TRAJECTORY_EXECUTOR_MAX_TOKENS", "800")),
        ).strip()
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

    if error:
        judgment = {"correct": False, "reason": "pipeline error", "raw": ""}
    else:
        judgment, judge_error = terminal_judgment(judge, example, prediction)
    exact = normalize(prediction) == normalize(str(example["golden_answer"]))
    f1 = token_f1(prediction, str(example["golden_answer"]))
    return {
        "uid": example["uid"],
        "benchmark": example["benchmark"],
        "question_type": example["question_type"],
        "framework": baseline,
        "sample_index": 0,
        "task": example["task"],
        "golden_answer": example["golden_answer"],
        "prediction": prediction,
        "judge": judgment,
        "reward": float(bool(judgment["correct"])),
        "answer_exact": exact,
        "answer_f1": f1,
        "router_turns": len(trace),
        "trace": trace,
        "compact_trace": trace,
        "working_memory": {"accepted_evidence_count": len(evidence)},
        "router_validation_events": validation_events,
        "source_diagnostics": source_diagnostics,
        "usage": {
            "router": router.usage() if router is not None else zero_usage(),
            "compiler": zero_usage(),
            "executor": executor.usage(),
            "judge": judge.usage(),
        },
        "error": error,
        "judge_error": judge_error,
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }


def family_name(value: Any) -> str:
    name = str(value or "unknown").casefold()
    return "lamp" if name.startswith("lamp") else name


def summarize(rows: list[dict[str, Any]], baseline: str) -> dict[str, Any]:
    usage = {
        role: {name: 0 for name in ("calls", "input_tokens", "output_tokens", "total_tokens")}
        for role in ("router", "compiler", "executor", "judge")
    }
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    actions: Counter[str] = Counter()
    interact_operations: Counter[str] = Counter()
    for row in rows:
        grouped[family_name(row.get("benchmark"))].append(row)
        for role in usage:
            values = row.get("usage", {}).get(role, {})
            for name in usage[role]:
                usage[role][name] += int(values.get(name, 0) or 0)
        for item in row.get("trace", []):
            action = item.get("action", {})
            actions[str(action.get("action", "UNKNOWN"))] += 1
        interact_operations.update(
            row.get("source_diagnostics", {}).get(
                "interact_operation_counts", {}
            )
        )

    def metrics(items: list[dict[str, Any]]) -> dict[str, Any]:
        count = len(items)
        correct = sum(bool(row.get("reward")) for row in items)
        return {
            "examples": count,
            "correct": correct,
            "llm_judge_accuracy": correct / count if count else None,
            "normalized_exact_match": (
                sum(bool(row.get("answer_exact")) for row in items) / count if count else None
            ),
            "token_f1": (
                sum(float(row.get("answer_f1", 0.0)) for row in items) / count if count else None
            ),
            "pipeline_errors": sum(bool(row.get("error")) for row in items),
            "judge_errors": sum(bool(row.get("judge_error")) for row in items),
        }

    overall = metrics(rows)
    per_family = {
        name: metrics(items) for name, items in sorted(grouped.items())
    }
    macro = (
        sum(value["llm_judge_accuracy"] for value in per_family.values())
        / len(per_family)
        if per_family
        else None
    )
    external = {
        name: sum(
            usage[role][name] for role in ("compiler", "executor", "judge")
        )
        for name in next(iter(usage.values()))
    }
    all_roles = {
        name: sum(usage[role][name] for role in usage)
        for name in next(iter(usage.values()))
    }
    return {
        "baseline": baseline,
        **overall,
        "macro_llm_judge_accuracy": macro,
        "per_family": per_family,
        "actions": dict(sorted(actions.items())),
        "interact_operations": dict(sorted(interact_operations.items())),
        "mean_router_turns": (
            sum(int(row.get("router_turns", 0)) for row in rows) / len(rows)
            if rows
            else None
        ),
        "usage": {**usage, "external": external, "all": all_roles},
        "mean_usage_per_example": {
            role: {
                name: round(value / len(rows), 3) if rows else None
                for name, value in values.items()
            }
            for role, values in {
                **usage,
                "external": external,
                "all": all_roles,
            }.items()
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", choices=BASELINES, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path)
    parser.add_argument("--router-model", default="router-baseline")
    parser.add_argument(
        "--router-base-url", default="http://127.0.0.1:8100/v1"
    )
    parser.add_argument("--router-api-key", default="local")
    parser.add_argument("--tokenizer", default="")
    parser.add_argument("--max-input-tokens", type=int, default=16384)
    parser.add_argument("--fallback-chars-per-token", type=float, default=3.5)
    parser.add_argument("--max-router-rounds", type=int, default=6)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--requests-per-second", type=float, default=3.0)
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--omit-golden-answer", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    examples = manifest.load_shard(
        args.manifest,
        start=args.start,
        limit=args.limit,
        shard_id=args.shard_id,
        num_shards=args.num_shards,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    by_uid: dict[str, dict[str, Any]] = {}
    if args.output.exists():
        for line in args.output.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                by_uid[str(row["uid"])] = row
    pending = [
        row
        for row in examples
        if str(row["uid"]) not in by_uid
        or (
            args.retry_errors
            and retryable_failure(by_uid[str(row["uid"])])
        )
    ]
    limiter = SharedRequestRateLimiter(args.requests_per_second)
    budget = PromptBudget(
        args.tokenizer,
        args.max_input_tokens,
        args.fallback_chars_per_token,
    )
    if args.baseline == "primitive_only":
        trajectory_evaluator.FRAMEWORK_NAME = "primitive-only"
        trajectory_evaluator.framework = importlib.import_module(
            FRAMEWORKS["primitive-only"]
        )
    lock = threading.Lock()

    def process(example: dict[str, Any]) -> None:
        if args.baseline == "primitive_only":
            row = evaluate_router_one(
                example,
                router_model=args.router_model,
                router_base_url=args.router_base_url,
                router_api_key=args.router_api_key,
                router_temperature=0.0,
                router_top_p=1.0,
                max_router_rounds=args.max_router_rounds,
                limiter=limiter,
            )
            row["framework"] = args.baseline
        else:
            row = evaluate_static_or_ir(
                example,
                baseline=args.baseline,
                router_model=args.router_model,
                router_base_url=args.router_base_url,
                router_api_key=args.router_api_key,
                max_router_rounds=args.max_router_rounds,
                limiter=limiter,
                budget=budget,
            )
        if args.omit_golden_answer:
            row.pop("golden_answer", None)
        with lock, args.output.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(row, ensure_ascii=False, default=str) + "\n"
            )
            handle.flush()
            by_uid[str(row["uid"])] = row
        print(
            f"{row['uid']} {'correct' if row['reward'] else 'wrong'} "
            f"turns={row['router_turns']} error={bool(row['error'])}",
            flush=True,
        )

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=max(1, args.workers)
    ) as pool:
        list(pool.map(process, pending))

    rows = sorted(by_uid.values(), key=lambda row: str(row["uid"]))
    temporary = args.output.with_name(f".{args.output.name}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(row, ensure_ascii=False, default=str) + "\n"
            )
    temporary.replace(args.output)
    result = summarize(rows, args.baseline)
    summary_path = args.summary_output or args.output.with_suffix(
        ".summary.json"
    )
    summary_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
