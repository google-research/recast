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

from pathlib import Path

import pytest

from mem_router.baselines.evaluate import (
    InteractRetrievalEngine,
    PromptBudget,
    interact_rag_evidence,
    normalize_interact_action,
    materialize_record,
    pack_long_context,
    retryable_failure,
    summarize,
)
import mem_router.policy.primitive_only as primitive
from mem_router.baselines.ircot import (
    build_zero_shot_prompt,
    run_zero_shot_ircot,
)


def example() -> dict:
    return {
        "task": "Which item is relevant?",
        "source_description": "test records",
        "source_schema": {},
        "records": [],
    }


def test_primitive_only_prompt_and_validator_exclude_synthesis() -> None:
    assert "SYNTHESIZE" not in primitive.ROUTER_PROMPT
    assert all(name in primitive.ROUTER_PROMPT for name in (
        "relational", "lexical", "semantic"
    ))
    router = object.__new__(primitive.AdaptiveContextRouter)
    with pytest.raises(ValueError, match="unavailable"):
        router._validate_router_action({
            "action": "SYNTHESIZE",
            "level": "code",
        })
    accepted = router._validate_router_action({
        "action": "ACCEPT_CONTEXT",
        "reason": "the evidence is sufficient",
    })
    assert accepted["action"] == "ACCEPT_CONTEXT"



def test_file_backed_csv_is_materialized_into_bounded_chunks(
    tmp_path: Path,
) -> None:
    table = tmp_path / "sample.csv"
    table.write_text("name,value\na,1\nb,2\n", encoding="utf-8")
    chunks, diagnostics = materialize_record(
        {
            "record_id": "table",
            "text": "",
            "metadata": {"absolute_path": str(table)},
        },
        chunk_chars=20,
        chunk_overlap=2,
        max_file_rows=100,
    )
    assert chunks
    assert diagnostics["file_backed"] is True
    assert diagnostics["file_rows_seen"] == 2
    assert any('"name": "a"' in chunk["text"] for chunk in chunks)

class _KeywordEmbedding:
    vocabulary = ("apple", "banana", "mars", "apollo")

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            terms = str(text).casefold().split()
            vector = [float(terms.count(word)) for word in self.vocabulary]
            vectors.append(vector if any(vector) else [0.0, 0.0, 0.0, 1.0])
        return vectors


def test_interact_bm25_finds_exact_identifier_and_stays_example_scoped() -> None:
    engine = InteractRetrievalEngine(
        [
            {
                "chunk_id": "a",
                "record_id": "doc-a",
                "text": "An apple is described here.",
            },
            {
                "chunk_id": "b",
                "record_id": "doc-b",
                "text": "The product identifier ZXQ-417 belongs to banana.",
            },
        ],
        _KeywordEmbedding(),
    )
    results = engine.bm25_search(["ZXQ-417"], top_k=3)
    assert [row["chunk_id"] for row in results] == ["b"]
    assert all(row["record_id"] in {"doc-a", "doc-b"} for row in results)


def test_interact_search_plan_fuses_and_excludes_documents() -> None:
    engine = InteractRetrievalEngine(
        [
            {"chunk_id": "a", "record_id": "noise", "text": "apple apple"},
            {
                "chunk_id": "b",
                "record_id": "target",
                "text": "banana code ZXQ-417",
            },
            {"chunk_id": "c", "record_id": "other", "text": "mars"},
        ],
        _KeywordEmbedding(),
    )
    results, diagnostics = engine.execute_search_plan({
        "semantic_query": "apple",
        "bm25_query_keywords": ["ZXQ-417"],
        "bm25_weight": 1.0,
        "exclude_doc_ids": ["noise"],
        "top_k": 5,
    })
    assert results[0]["record_id"] == "target"
    assert all(row["record_id"] != "noise" for row in results)
    assert diagnostics["operations"] == [
        "semantic_search",
        "adjust_scale",
        "exact_search",
        "weighted_fusion",
        "exclude_docs",
    ]


def test_interact_action_validation_is_generic_and_bounded() -> None:
    action = normalize_interact_action({
        "action": "SEARCH",
        "search_plans": [{
            "semantic_query": "find the relevant record",
            "bm25_query_keywords": "Exact Name",
            "bm25_weight": 3,
            "include_doc_ids": "record-7",
            "top_k": 99,
        }],
    })
    plan = action["search_plans"][0]
    assert plan["bm25_query_keywords"] == ["Exact Name"]
    assert plan["bm25_weight"] == 1.0
    assert plan["include_doc_ids"] == ["record-7"]
    assert plan["top_k"] == 5


class _FakeRouter:
    def __init__(self, outputs: list[str]) -> None:
        self.outputs = iter(outputs)
        self.messages: list[dict] = []
        self.json_object_mode = False
        self.calls = 0

    def complete(self, **_kwargs) -> str:
        self.calls += 1
        return next(self.outputs)


def test_interact_training_free_workflow_collects_evidence_then_concludes() -> None:
    router = _FakeRouter([
        "Primary Plan:\n1. Find the identifier.\n2. Conclude.",
        "First search for the exact identifier and its meaning.",
        '{"action":"SEARCH","search_plans":[{"semantic_query":"apple",'
        '"bm25_query_keywords":["ZXQ-417"],"bm25_weight":0.7,"top_k":3}]}',
        "The evidence resolves the task, so CONCLUDE.",
        '{"action":"CONCLUDE","answer":"banana"}',
    ])
    evidence, trace, validation, diagnostics = interact_rag_evidence(
        {
            **example(),
            "task": "Which item has identifier ZXQ-417?",
        },
        [
            {"chunk_id": "a", "record_id": "doc-a", "text": "apple"},
            {
                "chunk_id": "b",
                "record_id": "doc-b",
                "text": "banana has identifier ZXQ-417",
            },
            {"chunk_id": "c", "record_id": "doc-c", "text": "mars"},
        ],
        router,
        _KeywordEmbedding(),
        max_rounds=3,
        max_evidence_chars=4000,
    )
    assert evidence
    assert [row["action"]["action"] for row in trace] == [
        "INTERACT_SEARCH_PLAN",
        "INTERACT_CONCLUDE",
    ]
    assert all(event["success"] for event in validation)
    assert diagnostics["terminal_reason"] == "controller_concluded"
    assert diagnostics["interact_operation_counts"]["semantic_search"] == 1
    assert router.calls == 5

def test_long_context_packing_respects_budget() -> None:
    budget = PromptBudget("", max_input_tokens=700, fallback_chars_per_token=1.0)
    chunks = [
        {"chunk_id": "a", "record_id": "r", "text": "x" * 1000},
    ]
    evidence, diagnostics = pack_long_context(example(), chunks, budget)
    assert diagnostics["estimated_input_tokens"] <= 700
    assert diagnostics["source_truncated"] is True
    assert len(evidence) <= 1


def test_summary_reports_family_macro_and_role_usage() -> None:
    def row(uid: str, family: str, reward: int) -> dict:
        usage = {
            role: {
                "calls": 1,
                "input_tokens": 2,
                "output_tokens": 3,
                "total_tokens": 5,
            }
            for role in ("router", "compiler", "executor", "judge")
        }
        return {
            "uid": uid,
            "benchmark": family,
            "reward": reward,
            "answer_exact": bool(reward),
            "answer_f1": float(reward),
            "usage": usage,
            "trace": [],
            "router_turns": 0,
            "error": None,
            "judge_error": None,
        }

    result = summarize(
        [row("1", "lamp_1", 1), row("2", "hotpotqa", 0)],
        "direct",
    )
    assert result["llm_judge_accuracy"] == 0.5
    assert result["macro_llm_judge_accuracy"] == 0.5
    assert set(result["per_family"]) == {"lamp", "hotpotqa"}
    assert result["usage"]["executor"]["total_tokens"] == 10


def test_retryable_failure_includes_pipeline_and_judge_errors() -> None:
    assert retryable_failure({"error": "timeout", "judge_error": None})
    assert retryable_failure({"error": None, "judge_error": "empty response"})
    assert not retryable_failure({"error": None, "judge_error": None})


class _Sentence:
    def __init__(self, text: str) -> None:
        self.text = text


class _Document:
    def __init__(self, text: str) -> None:
        self.sents = [_Sentence(text)] if text else []


def test_ircot_zero_shot_prompt_has_no_json_controller_or_examples() -> None:
    prompt = build_zero_shot_prompt(
        "Which entity is connected?",
        [{"record_id": "r1", "text": "Entity A links to Entity B."}],
        ["Entity A is relevant."],
    )
    assert prompt == (
        "Source: r1\nEntity A links to Entity B.\n\n"
        "Q: Which entity is connected?\nA: Entity A is relevant."
    )
    assert "SEARCH" not in prompt
    assert "ACCEPT_CONTEXT" not in prompt


def test_ircot_uses_last_factual_cot_sentence_as_retrieval_query() -> None:
    generations = iter([
        "Entity A is linked to Entity B.",
        "Therefore this establishes the relation.",
        "So the answer is: Entity B.",
    ])
    queries: list[str] = []

    def retrieve(query: str, top_k: int) -> list[dict]:
        queries.append(query)
        return [{
            "chunk_id": f"c{len(queries)}",
            "record_id": "r1",
            "text": f"evidence {len(queries)}",
        }][:top_k]

    result = run_zero_shot_ircot(
        question="Which entity is connected?",
        generate=lambda _prompt: next(generations),
        retrieve=retrieve,
        retrieval_count=3,
        max_num_sentences=6,
        segmenter=_Document,
    )
    assert queries == [
        "Which entity is connected?",
        "Entity A is linked to Entity B.",
        "Entity A is linked to Entity B.",
    ]
    assert result.terminal_reason == "answer_regex"
    assert result.extracted_answer == "Entity B"
