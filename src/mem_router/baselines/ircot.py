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

"""Zero-shot adapter around the official IRCoT inference participants.

The installed ``commaqa`` package is vendored under ``src/commaqa`` from
StonyBrookNLP/ircot commit 3c1820f698eea5eeddb4fba3c56b64c961e063e4
(Apache-2.0). This adapter invokes its actual ``StepByStepCOTGenParticipant``
and ``StepByStepExitControllerParticipant`` classes.

Only the model/retrieval interfaces, generic source label, and result schema
are adapted. Dataset-specific few-shot prompt files are intentionally not
loaded, so the official participant runs through its empty-prompt path.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, Mapping, Sequence


from commaqa.inference.data_instances import StructuredDataInstance  # noqa: E402
from commaqa.inference.ircot import (  # noqa: E402
    StepByStepCOTGenParticipant,
    StepByStepExitControllerParticipant,
    is_reasoning_sentence,
    is_para_closely_matching,
    remove_reasoning_sentences,
)
from commaqa.inference.model_search import SearchState  # noqa: E402


def question_or_last_generated_sentence(
    question: str,
    generated_sentences: Sequence[str],
) -> str:
    """Upstream ``query_source=question_or_last_generated_sentence`` rule."""

    factual = remove_reasoning_sentences(list(generated_sentences))
    last_generated = factual[-1].strip() if factual else ""
    return last_generated if last_generated else question


def source_to_text(source_id: str, text: str, max_num_words: int = 350) -> str:
    """Mirror the one required generic-label adaptation in upstream code."""

    bounded = " ".join(str(text).split(" ")[:max_num_words]).strip()
    return f"Source: {source_id}\n{bounded}"


def build_zero_shot_prompt(
    question: str,
    evidence: Sequence[Mapping[str, Any]],
    generated_sentences: Sequence[str],
    *,
    max_source_words: int = 350,
) -> str:
    """Expose the official participant's empty-few-shot prompt for auditing."""

    context = "\n\n".join(
        source_to_text(
            str(row.get("record_id") or row.get("chunk_id") or "source"),
            str(row.get("text", "")),
            max_source_words,
        )
        for row in evidence
    )
    generation_so_far = " ".join(generated_sentences)
    test_example = f"Q: {question}\nA: {generation_so_far}"
    return (context + "\n\n" + test_example if context else test_example).strip()


@lru_cache(maxsize=1)
def _spacy_pipeline() -> Any:
    try:
        import spacy
    except ImportError as exc:  # pragma: no cover - environment preflight
        raise RuntimeError(
            "Official IRCoT sentence segmentation requires spaCy. Run "
            "scripts/setup_official_ircot_baseline.sh."
        ) from exc
    try:
        return spacy.load("en_core_web_sm")
    except OSError as exc:  # pragma: no cover - environment preflight
        raise RuntimeError(
            "Official IRCoT sentence segmentation requires en_core_web_sm. Run "
            "scripts/setup_official_ircot_baseline.sh."
        ) from exc


ANSWER_EXTRACTOR_PATTERN = r".* answer is:? (.*)\.?"
ANSWER_EXTRACTOR = re.compile(ANSWER_EXTRACTOR_PATTERN)


def extracted_answer(sentence: str) -> str | None:
    """Apply the answer-exit regex from the released IRCoT QA config."""

    match = ANSWER_EXTRACTOR.match(sentence)
    if match is None:
        return None
    answer = match.group(1)
    return answer[:-1] if answer.endswith(".") else answer


class _GeneratorAdapter:
    """Expose our Qwen callable through IRCoT's generator interface."""

    def __init__(self, generate: Callable[[str], str]) -> None:
        self.generate = generate
        self.last_prompt = ""
        self.last_generation = ""

    def generate_text_sequence(self, prompt: str) -> list[tuple[str, float]]:
        self.last_prompt = prompt
        self.last_generation = self.generate(prompt)
        return [(self.last_generation, 0.0)]


def _cot_participant(
    generator: _GeneratorAdapter,
    *,
    max_num_sentences: int,
    segmenter: Callable[[str], Any] | None,
) -> StepByStepCOTGenParticipant:
    # Bypass only upstream model construction; ``query`` below is the published
    # implementation. Every attribute matches ircot_qa_codex_hotpotqa.jsonnet.
    participant = object.__new__(StepByStepCOTGenParticipant)
    participant.num_calls = 0
    participant.next_model = "step_by_step_exit_controller"
    participant.end_state = "[EOQ]"
    participant.prompt = ""  # no dataset-specific demonstrations
    participant.max_para_num_words = 350
    participant.generator = generator
    participant.add_context = True
    participant.answer_extractor_regex = re.compile(r".* answer is (.*)")
    participant.answer_extractor_remove_last_fullstop = True
    participant.terminal_return_type = None
    participant.generation_type = "sentences"
    participant.reset_queries_as_sentences = False
    participant.max_num_sentences = max_num_sentences
    participant.terminal_state_next_model = None
    participant.shuffle_paras = False
    participant.disable_exit = True
    participant.question_prefix = ""
    participant.spacy_object = segmenter or _spacy_pipeline()
    return participant


def _exit_controller(max_num_sentences: int) -> StepByStepExitControllerParticipant:
    return StepByStepExitControllerParticipant(
        answer_extractor_regex=ANSWER_EXTRACTOR_PATTERN,
        answer_extractor_remove_last_fullstop=True,
        terminal_return_type="titles",
        max_num_sentences=max_num_sentences,
        terminal_state_next_model="[EOQ]",
        global_max_num_paras=15,
        generation_key="generated_sentences",
        next_model="step_by_step_retriever",
        end_state="[EOQ]",
    )


@dataclass(frozen=True)
class IRCoTResult:
    evidence: list[dict[str, Any]]
    generated_sentences: list[str]
    trace: list[dict[str, Any]]
    terminal_reason: str
    extracted_answer: str | None


def run_zero_shot_ircot(
    *,
    question: str,
    generate: Callable[[str], str],
    retrieve: Callable[[str, int], list[dict[str, Any]]],
    retrieval_count: int,
    max_num_sentences: int,
    max_num_evidence: int = 15,
    retain_evidence: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None = None,
    segmenter: Callable[[str], Any] | None = None,
) -> IRCoTResult:
    """Run BGE retrieval around the published IRCoT participants."""

    evidence: list[dict[str, Any]] = []
    trace: list[dict[str, Any]] = []
    seen_chunks: set[str] = set()
    terminal_reason = "max_num_sentences"
    answer: str | None = None

    data = StructuredDataInstance({
        "question": question,
        "titles": [],
        "paras": [],
        "metadata": {},
        "generated_sentences": [],
        "inference_seq": [],
    })
    state = SearchState(data, "step_by_step_retriever")
    generator = _GeneratorAdapter(generate)
    cot = _cot_participant(
        generator,
        max_num_sentences=max_num_sentences,
        segmenter=segmenter,
    )
    exit_controller = _exit_controller(max_num_sentences)

    for round_index in range(max_num_sentences):
        generated = list(state.data["generated_sentences"])
        query = question_or_last_generated_sentence(question, generated)
        retrieved = retrieve(query, retrieval_count)
        novel: list[dict[str, Any]] = []
        for row in retrieved:
            chunk_id = str(row.get("chunk_id", ""))
            if chunk_id and chunk_id in seen_chunks:
                continue
            title = str(row.get("record_id") or chunk_id or "source")
            paragraph = str(row.get("text", ""))
            compared = evidence + novel
            if is_para_closely_matching(
                [
                    str(item.get("record_id") or item.get("chunk_id") or "source")
                    for item in compared
                ],
                [str(item.get("text", "")) for item in compared],
                title,
                paragraph,
            ):
                continue
            if chunk_id:
                seen_chunks.add(chunk_id)
            novel.append(dict(row))
        evidence.extend(novel)
        evidence = evidence[:max_num_evidence]
        if retain_evidence is not None:
            evidence = retain_evidence(evidence)

        state.data["titles"] = [
            str(row.get("record_id") or row.get("chunk_id") or "source")
            for row in evidence
        ]
        state.data["paras"] = [str(row.get("text", "")) for row in evidence]
        state.next = "step_by_step_cot_reasoning_gen"
        previous_count = len(state.data["generated_sentences"])
        state = cot.query(state)
        current_sentences = list(state.data["generated_sentences"])
        sentence = current_sentences[-1].strip() if len(current_sentences) > previous_count else ""

        trace.append({
            "round": round_index,
            "action": {"action": "SEMANTIC_RETRIEVE", "query": query},
            "retrieval": {
                "returned": len(retrieved),
                "new_chunks": len(novel),
                "retained_chunks": len(evidence),
            },
            "cot_prompt": generator.last_prompt,
            "cot_raw_generation": generator.last_generation,
            "cot_sentence": sentence,
        })

        state = exit_controller.query(state)
        answer = extracted_answer(sentence) if sentence else None
        if state.next == "[EOQ]":
            if not sentence:
                terminal_reason = "empty_generation"
            elif answer is not None:
                terminal_reason = "answer_regex"
            else:
                terminal_reason = "max_num_sentences"
            break

    return IRCoTResult(
        evidence=evidence,
        generated_sentences=list(state.data["generated_sentences"]),
        trace=trace,
        terminal_reason=terminal_reason,
        extracted_answer=answer,
    )
