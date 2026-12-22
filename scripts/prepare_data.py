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

"""Reconstruct selected inputs and assemble local training/evaluation files."""

import argparse
import ast
import base64
import copy
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from functools import lru_cache

import ijson
import pyarrow as pa
import pyarrow.parquet as pq

from download_data import download
from benchmark_sources import reconstruct_other_benchmarks

ROOT = Path(__file__).resolve().parents[1]
RECIPES = ROOT / "data/recipes"
SFT_STEM = "compact_direct_full_sixbench_code_only_"


def digest(value):
    serialized = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode()).hexdigest()


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_answer(value):
    if not isinstance(value, str):
        return value
    try:
        return ast.literal_eval(value.strip())
    except (ValueError, SyntaxError):
        return value.strip()


def lamp_example(question, answer, task_number):
    records = []
    for index, item in enumerate(question.get("profile", [])):
        item_id = str(item.get("id", index))
        records.append({
            "record_id": f"profile_{item_id}",
            "text": json.dumps({k: v for k, v in item.items() if k != "id"},
                               ensure_ascii=False, sort_keys=True),
            "metadata": {"profile_index": index, "profile_item_id": item_id},
        })
    return {
        "uid": f"lamp{task_number}:{question['id']}",
        "benchmark": f"lamp{task_number}",
        "question_type": f"personalization_lamp_{task_number}",
        "task": str(question["input"]).strip(),
        "golden_answer": str(answer),
        "source_description": "Independent historical user-profile items. Select useful preferences or demonstrations for the current request.",
        "source_schema": {}, "records": records, "metadata": {},
    }


@lru_cache(maxsize=80)
def databench_questions(path):
    return pq.read_table(path).to_pylist()


def databench_example(uid, cache):
    dataset_id, index = uid.removeprefix("databench_lite_").rsplit("_", 1)
    directory = cache / "databench/data" / dataset_id
    question = databench_questions(directory / "qa.parquet")[int(index)]
    table = directory / "sample.parquet"
    parquet = pq.ParquetFile(table)
    return {
        "uid": uid, "benchmark": "databench",
        "question_type": str(question.get("type", "unknown")),
        "task": ("Answer the question by analyzing every row of the complete supplied table file. "
                 "Return only the answer as a JSON scalar or JSON list, matching the requested cardinality."
                 "\n\nQuestion: " + str(question.get("question", ""))).strip(),
        "golden_answer": json.dumps(parse_answer(question.get("sample_answer", "")), ensure_ascii=False),
        "source_description": "One complete file-backed real-world DataBench table. The native table may contain noisy values and can require exact filtering, grouping, sorting, or aggregation.",
        "source_schema": {
            "representation": "file-backed tabular dataset",
            "description": "A complete native Parquet or CSV table available to code synthesis through metadata.runtime_path.",
        },
        "metadata": {
            "dataset": dataset_id, "variant": "lite", "question_index": int(index),
            "columns_used": parse_answer(question.get("columns_used", [])),
            "column_types": parse_answer(question.get("column_types", [])),
            "qa_file": f"data/sources/databench/data/{dataset_id}/qa.parquet",
            "official_evaluator": "databench_eval.Evaluator",
        },
        "records": [{"record_id": "table_file", "text": "", "metadata": {
            "absolute_path": f"data/sources/databench/data/{dataset_id}/sample.parquet",
            "relative_path": f"data/{dataset_id}/sample.parquet", "suffix": ".parquet",
            "size_bytes": table.stat().st_size, "load_text_from_path": False,
            "source_format": "parquet", "table_name": dataset_id, "dataset": dataset_id,
            "columns": parquet.schema_arrow.names, "row_count": parquet.metadata.num_rows,
        }}],
    }


def reconstruct(cache):
    references = read_jsonl(RECIPES / "sources.jsonl")
    selected = {row["uid"]: row for row in references}
    examples = reconstruct_other_benchmarks(cache, selected)
    for task_number in (1, 2, 3, 4, 5, 7):
        directory = cache / "lamp" / str(task_number)
        outputs = json.loads((directory / "train_outputs.json").read_text())
        golds = {str(row["id"]): row["output"] for row in outputs["golds"]}
        # LaMP-3 alone is several GB: parse one question at a time.
        with (directory / "train_questions.json").open("rb") as handle:
            for question in ijson.items(handle, "item", use_float=True):
                uid = f"lamp{task_number}:{question['id']}"
                if uid in selected:
                    examples[uid] = lamp_example(question, golds[str(question["id"])], task_number)
        print(f"Read LaMP-{task_number}", flush=True)
    for row in references:
        if row["benchmark"] == "databench":
            examples[row["uid"]] = databench_example(row["uid"], cache)
        if row["uid"] not in examples:
            raise ValueError(f"Selected ID is missing upstream: {row['uid']}")
        if digest(examples[row["uid"]]["task"]) != row["task_sha256"]:
            raise ValueError(f"Question changed upstream: {row['uid']}")
    return examples


def input_rows(recipe_name, examples):
    rows = []
    for entry in read_jsonl(RECIPES / f"{recipe_name}.jsonl"):
        example = copy.deepcopy(examples[entry["source"]])
        if recipe_name != "test":
            example.pop("metadata", None)
        if digest(example) != entry["example_sha256"]:
            raise ValueError(f"Reconstructed content differs from the original: {entry['source']}")
        if recipe_name == "test":
            rows.append(example)
        else:
            row = copy.deepcopy(entry["template"])
            row["reward_model"]["ground_truth"] = example["golden_answer"]
            row["extra_info"]["trajectory_example"] = json.dumps(example, ensure_ascii=False)
            rows.append(row)
    return rows


def sft_rows(split, original_sft=None, generated_sft=None):
    recipe = read_jsonl(RECIPES / f"sft_{split}.jsonl")
    references = {row["uid"]: row for row in read_jsonl(RECIPES / "sources.jsonl")}
    originals = None
    if original_sft:
        originals = read_jsonl(original_sft / f"{SFT_STEM}{split}.jsonl")
        if len(originals) != len(recipe):
            raise ValueError(f"Original SFT row count differs for {split}")
    rows = []
    for index, entry in enumerate(recipe):
        if originals is not None:
            row = originals[index]
            first = row["conversations"][0]
            first["value"] = first["value"].replace(
                "PyArrow, BigQuery/db-dtypes, Snowflake connector, tabulate", "PyArrow, tabulate")
            if digest(row) != entry["original_sha256"]:
                raise ValueError(f"Original SFT content differs at {split}:{index}")
        else:
            path = generated_sft / split / f"{index:05d}.json"
            row = json.loads(path.read_text())
            if row["metadata"].get("preparation") != "regenerated":
                raise ValueError(f"Missing regeneration provenance: {path}")
            judgment = row["metadata"].get("judgment", {})
            if judgment.get("correct") is not True or judgment.get("evidence_sufficient") is not True:
                raise ValueError(f"Missing successful correctness/evidence judgment: {path}")
            conversations = row.get("conversations", [])
            if not conversations or len(conversations) % 2:
                raise ValueError(f"Invalid conversation length: {path}")
            actions = []
            for turn, message in enumerate(conversations):
                if message.get("from") != ("human" if turn % 2 == 0 else "gpt"):
                    raise ValueError(f"Invalid conversation roles: {path}")
                decoded = json.loads(message["value"])
                if turn == 0 and digest(decoded["task"]) != references[entry["source"]]["task_sha256"]:
                    raise ValueError(f"Generated conversation uses a different question: {path}")
                if turn % 2:
                    actions.append(decoded["action"])
            if actions.count("ACCEPT_CONTEXT") != 1 or actions[-1] != "ACCEPT_CONTEXT":
                raise ValueError(f"Invalid terminal action: {path}")
        if row["metadata"]["uid"] != entry["source"]:
            raise ValueError(f"SFT UID mismatch at {split}:{index}")
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "data/cache")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--original-sft", type=Path, help="Local original SFT directory; never downloaded or published")
    mode.add_argument("--generated-sft", type=Path, help="Output of regenerate_sft.py")
    parser.add_argument("--force", action="store_true", help="Replace existing prepared output files")
    args = parser.parse_args()
    relative_paths = [Path(f"grpo/{split}.parquet") for split in ("train", "validation")]
    relative_paths += [Path("test/test_600.questions.jsonl"), Path("prepared/source_examples.jsonl"),
                       Path("prepared/preparation.json")]
    if args.original_sft or args.generated_sft:
        relative_paths += [Path(f"sft/{SFT_STEM}{split}.jsonl") for split in ("train", "internal_eval")]
    if not args.force:
        existing = [str(args.output_dir / p) for p in relative_paths if (args.output_dir / p).exists()]
        if existing:
            parser.error("Outputs already exist; use --force to replace: " + ", ".join(existing))
    assets = json.loads((RECIPES / "downloads.json").read_text())
    for asset in assets:
        download(asset, args.cache, offline=True)
    examples = reconstruct(args.cache)
    # Validate all content before replacing outputs. Failed reconstruction leaves
    # the user's previous prepared files untouched.
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=args.output_dir) as directory:
        stage = Path(directory)
        schema = pa.ipc.read_schema(pa.BufferReader(base64.b64decode((RECIPES / "grpo_schema.b64").read_text())))
        (stage / "grpo").mkdir()
        for split in ("train", "validation"):
            rows = input_rows(f"grpo_{split}", examples)
            pq.write_table(pa.Table.from_pylist(rows, schema=schema), stage / f"grpo/{split}.parquet")
        write_jsonl(stage / "test/test_600.questions.jsonl", input_rows("test", examples))
        write_jsonl(stage / "prepared/source_examples.jsonl", examples.values())
        mode_name = "inputs_only"
        if args.original_sft or args.generated_sft:
            for split in ("train", "internal_eval"):
                write_jsonl(stage / f"sft/{SFT_STEM}{split}.jsonl",
                            sft_rows(split, args.original_sft, args.generated_sft))
            mode_name = "original_local_sft" if args.original_sft else "regenerated_sft"
        (stage / "prepared/preparation.json").write_text(json.dumps({
            "mode": mode_name,
            "source_manifest_sha256": digest(read_jsonl(RECIPES / "sources.jsonl")),
            "grpo_train": 608, "grpo_validation": 300, "test": 600,
            "sft_train": 3368 if mode_name != "inputs_only" else None,
            "sft_internal_eval": 306 if mode_name != "inputs_only" else None,
        }, indent=2) + "\n")
        for asset in assets:
            if asset["path"].startswith("databench/"):
                relative = Path("sources") / asset["path"]
                (stage / relative).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(args.cache / asset["path"], stage / relative)
                relative_paths.append(relative)
        for relative in relative_paths:
            target = args.output_dir / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            (stage / relative).replace(target)
        (args.output_dir / "sft").mkdir(exist_ok=True)
        if args.output_dir.resolve() != (ROOT / "data").resolve():
            shutil.copyfile(ROOT / "data/sft/dataset_info.json", args.output_dir / "sft/dataset_info.json")
    print(f"Prepared {mode_name} in {args.output_dir}. Run setup_data_paths.py after preparing data in this checkout.")


if __name__ == "__main__":
    main()
