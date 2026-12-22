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

"""Generate SFT conversations for all six benchmarks using local endpoints.

This is a new collection run, not recovery of the original saved conversations.
The default processes one missing slot; pass --limit 0 for all missing slots.
"""

import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

from prepare_data import ROOT, RECIPES, digest, read_jsonl

sys.path.insert(0, str(ROOT))
from frameworks import recast
from runner.hotpotqa_accuracy_judge import (
    DEFAULT_LLM_MODEL, DEFAULT_LLM_BASE_URL, DEFAULT_LLM_API_KEY,
    judge_answer_with_evidence,
)
from runner.run_experiment import make_embedding

RUNTIME = ("Python 3.11 with pandas, NumPy, SciPy, scikit-learn, statsmodels, "
           "XGBoost, matplotlib, seaborn, Plotly, DuckDB, OpenPyXL, PyYAML, "
           "PyArrow, tabulate, and the standard library")


def model_settings(role):
    return {
        "model": os.getenv(f"{role}_MODEL", os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL)),
        "base_url": os.getenv(f"{role}_BASE_URL", os.getenv("LLM_BASE_URL", DEFAULT_LLM_BASE_URL)),
        "api_key": os.getenv(f"{role}_API_KEY", os.getenv("LLM_API_KEY", DEFAULT_LLM_API_KEY)),
    }


class SampledRouter:
    def __init__(self, model, temperature):
        self.model, self.temperature = model, temperature

    def complete(self, **kwargs):
        kwargs["temperature"] = self.temperature
        return self.model.complete(**kwargs)


def convert(example, trace, judgment, attempt, fingerprint):
    if not judgment.get("correct") or not judgment.get("evidence_sufficient"):
        raise ValueError("Candidate failed correctness/evidence judgment")
    if not trace or any(item.get("automatic_budget_termination") for item in trace):
        raise ValueError("Router did not explicitly accept context")
    actions = [item["action"]["action"] for item in trace]
    if actions.count("ACCEPT_CONTEXT") != 1 or actions[-1] != "ACCEPT_CONTEXT":
        raise ValueError("Invalid terminal action")
    conversations = []
    for item in trace:
        for result in item.get("results", []):
            if result.get("content", {}).get("status") != "SUCCESS":
                raise ValueError("Candidate contains an unsuccessful tool call")
        for role, value in (("human", item["router_input"]), ("gpt", item["action"])):
            conversations.append({"from": role, "value": json.dumps(value, ensure_ascii=False, indent=2)})
    return {
        "conversations": conversations, "system": recast.ROUTER_PROMPT.strip(),
        "metadata": {
            "schema_version": "1", "uid": example["uid"], "benchmark": example["benchmark"],
            "question_type": example["question_type"], "framework": "direct-code-minimal",
            "compact_router_state": True, "router_turns": len(trace), "candidate_index": attempt,
            "preparation": "regenerated", "generation_fingerprint": fingerprint,
            "judgment": judgment,
        },
    }


def generate(example, models, embedding, args, fingerprint):
    local = copy.deepcopy(example)
    for record in local["records"]:
        metadata = record.get("metadata", {})
        if metadata.get("absolute_path", "").startswith("data/sources/"):
            metadata["absolute_path"] = str(ROOT / metadata["absolute_path"])
            if not Path(metadata["absolute_path"]).is_file():
                raise FileNotFoundError(metadata["absolute_path"])
    retriever = recast.Retriever(
        [recast.ContextRecord(id=r["record_id"], text=r["text"], metadata=r.get("metadata", {}))
         for r in local["records"]],
        source_description=local["source_description"], source_schema=local["source_schema"],
        embedding_model=embedding,
    )
    for attempt in range(args.attempts):
        router = recast.AdaptiveContextRouter(
            router_llm=SampledRouter(models["ROUTER"], args.temperature),
            compiler_llm=models["COMPILER"], answer_llm=models["EXECUTOR"], retriever=retriever,
            max_router_rounds=args.max_rounds, max_repairs=1, max_evidence_chars=4000,
            compact_router_state=True,
        )
        output = router.run(local["task"])
        judgment = judge_answer_with_evidence(
            models["JUDGE"], question=local["task"], reference_answer=local["golden_answer"],
            candidate_answer=output.answer, retained_evidence=router.evidence,
        )
        try:
            return convert(local, output.trace, judgment, attempt, fingerprint)
        except ValueError as exc:
            print(f"Rejected {local['uid']} attempt {attempt + 1}: {exc}", flush=True)
    raise RuntimeError(f"No acceptable candidate for {local['uid']} after {args.attempts} attempts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=Path, default=ROOT / "data/prepared/source_examples.jsonl")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/generated_sft")
    parser.add_argument("--limit", type=int, default=1, help="New slots to generate; 0 means all")
    parser.add_argument("--attempts", type=int, default=8)
    parser.add_argument("--max-rounds", type=int, default=6)
    parser.add_argument("--temperature", type=float, default=0.8)
    args = parser.parse_args()
    if args.limit < 0 or args.attempts < 1 or args.max_rounds < 1 or args.temperature < 0:
        parser.error("Invalid generation limit, attempt count, round count or temperature")
    os.environ.setdefault("SYNTHESIS_DOCKER_IMAGE", "recast-synthesis:latest")
    os.environ.setdefault("SYNTHESIS_RUNTIME_DESCRIPTION", RUNTIME)
    os.environ.setdefault("TRAJECTORY_COMPILER_MAX_TOKENS", "16384")
    os.environ.setdefault("TRAJECTORY_EXECUTOR_MAX_TOKENS", "8192")
    if not os.getenv("EMBEDDING_MODEL"):
        parser.error("Start scripts/serve_embeddings.sh and set EMBEDDING_MODEL, EMBEDDING_BASE_URL and EMBEDDING_API_KEY")
    subprocess.run(["docker", "image", "inspect", os.environ["SYNTHESIS_DOCKER_IMAGE"]],
                   check=True, stdout=subprocess.DEVNULL)
    settings = {role: model_settings(role) for role in ("ROUTER", "COMPILER", "EXECUTOR", "JUDGE")}
    config = {
        "models": {role: {k: v for k, v in value.items() if k != "api_key"} for role, value in settings.items()},
        "embedding_model": os.getenv("EMBEDDING_MODEL"),
        "embedding_base_url": os.getenv("EMBEDDING_BASE_URL"),
        "temperature": args.temperature, "max_rounds": args.max_rounds, "attempts": args.attempts,
        "framework_sha256": digest((ROOT / "frameworks/recast.py").read_text()),
        "generator_sha256": digest(Path(__file__).read_text()),
        "runtime": os.environ["SYNTHESIS_RUNTIME_DESCRIPTION"],
        "image": os.environ["SYNTHESIS_DOCKER_IMAGE"],
    }
    models = {role: recast.OpenAICompatibleChatModel(**value) for role, value in settings.items()}
    embedding = make_embedding(recast)
    examples = {example["uid"]: example for example in read_jsonl(args.examples)}
    made = 0
    for split in ("train", "internal_eval"):
        for index, entry in enumerate(read_jsonl(RECIPES / f"sft_{split}.jsonl")):
            example = examples[entry["source"]]
            fingerprint = digest({"config": config, "example": example, "slot": [split, index]})
            destination = args.output_dir / split / f"{index:05d}.json"
            if destination.exists():
                old = json.loads(destination.read_text())
                if old["metadata"].get("generation_fingerprint") != fingerprint:
                    raise ValueError(f"Generation settings changed for {destination}; use a new output directory")
                continue
            row = generate(example, models, embedding, args, fingerprint)
            row["metadata"]["generation_config"] = config
            destination.parent.mkdir(parents=True, exist_ok=True)
            partial = destination.with_suffix(".partial")
            partial.write_text(json.dumps(row, ensure_ascii=False) + "\n")
            partial.replace(destination)
            made += 1
            print(f"Saved {split}:{index} ({made} new slots)", flush=True)
            if args.limit and made >= args.limit:
                return
    print(f"All required slots are available; generated {made} new slots")


if __name__ == "__main__":
    main()
