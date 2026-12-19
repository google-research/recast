# Preparing the RECAST data

All six benchmarks use the same workflow: download upstream inputs, reconstruct
the selected examples, then import locally held SFT conversations or generate
new ones. The repository contains scripts, source-reference recipes, dataset
registration, and attribution notices. It does not distribute benchmark
questions, answers, tables, profiles, passages, or saved SFT conversations.

## Layout and counts

- `recipes/sources.jsonl`: selected IDs and question checksums for all six benchmarks.
- `recipes/downloads.json`: pinned upstream URLs and checksums for all downloaded files.
- `recipes/grpo_*.jsonl` and `recipes/test.jsonl`: source references, format metadata,
  and original split positions; no embedded examples.
- `recipes/sft_*.jsonl`: source references and original-conversation checksums for
  3,368 training slots and 306 evaluation slots.
- `sft/dataset_info.json`: LLaMA-Factory dataset registration.
- `licenses/`: source license notices for reference when using the downloaded data.

Preparation writes the same paths expected by the training scripts: 608 GRPO
training rows, 300 validation rows, 600 test rows, and (after SFT assembly) 3,368
SFT training and 306 evaluation rows. The test set has 100 rows per benchmark
family. The downloader obtains 80 DataBench sample tables and their QA files:
75 tables are referenced by GRPO/test, and five more are needed for SFT inputs.

GRPO uses verl's Parquet format with the normalized benchmark example in
`extra_info.trajectory_example`. Test examples use JSONL. SFT conversations use
LLaMA-Factory's ShareGPT format. Prepared data, download caches, and generated
conversations are ignored by Git; only the recipes, registration, notices, and
documentation belong in this contribution.

## Download and prepare inputs

Use Python 3.10 or later and `curl`. Run these commands from the repository root:

```bash
pip install -r scripts/requirements-data.txt
python scripts/download_data.py
python scripts/prepare_data.py
python scripts/setup_data_paths.py
```

Allow approximately 7 GB for the upstream download cache, plus space for the
prepared files. LaMP-3's question file alone is about 3 GB. Downloads can resume
after interruption. Preparation streams the large LaMP files instead of loading
an entire file into memory. Checksums detect changed downloads; content hashes
also verify that reconstructed GRPO/test examples match the selected originals.
A mismatch stops preparation instead of silently changing the dataset.

For an existing download cache, use `--cache /path/to/cache` with both scripts.
`python scripts/download_data.py --offline --cache /path/to/cache` verifies the
cache without network access. `prepare_data.py` itself never downloads anything.
It refuses to replace existing prepared output files unless `--force` is given.

The initial preparation produces GRPO/test data and
`data/prepared/source_examples.jsonl`. It does not produce complete SFT files.
Use one of the following SFT workflows.

## SFT with locally held original conversations

If you already have the two original SFT JSONL files, provide their directory:

```bash
python scripts/prepare_data.py --force --original-sft /path/to/original/data/sft
python scripts/setup_data_paths.py
```

This imports all six benchmarks' original conversations at their original
positions and verifies their hashes. It accepts the original runtime description
and applies the approved replacement of the removed sandbox-package names.
It preserves the original conversations apart from that wording change. The
files stay local and ignored by Git. This option does not obtain the saved
conversations for someone who does not already have them.

## SFT with newly generated conversations

The supplied collection script uses the released RECAST runtime to generate new
conversations for all 3,674 SFT slots. It is a replacement collection
workflow, not an exact rerun of the historical collection/selection pipeline.
The selected IDs and split positions stay fixed. Model outputs, accepted
trajectories, and resulting training outcomes can
differ from the original experiment.

Build the sandbox and start the model and BGE-M3 endpoints as described in the
main README. Configure the endpoints, then start with one missing SFT slot:

```bash
bash scripts/build_sandbox_image.sh
# Run scripts/serve_embeddings.sh in another terminal.
export LLM_BASE_URL=http://127.0.0.1:8000/v1
export LLM_MODEL=Qwen/Qwen3.5-9B
export LLM_API_KEY=local
export EMBEDDING_BASE_URL=http://127.0.0.1:8090/v1
export EMBEDDING_MODEL=bge-m3
export EMBEDDING_API_KEY=local
python scripts/regenerate_sft.py --limit 1
```

`LLM_*` settings are the defaults for every role. Set `ROUTER_*`, `COMPILER_*`,
`EXECUTOR_*`, or `JUDGE_*` to override a role's `MODEL`, `BASE_URL`, or `API_KEY`.
The script makes model requests only when run explicitly. By default it tries up
to eight candidates per slot, with router temperature 0.8 and six router rounds.
It requires explicit context acceptance, successful tool calls, and a positive
answer/evidence judgment. It stops if a slot has no acceptable candidate; it
never silently drops that slot from the dataset. Judge acceptance is not a
guarantee of the original experiment's quality or results.

Generate the remaining slots and assemble the final files:

```bash
python scripts/regenerate_sft.py --limit 0
python scripts/prepare_data.py --force --generated-sft data/generated_sft
python scripts/setup_data_paths.py
```

Successful slots are cached so an interrupted run can resume. Changing model or
collection settings requires a new `--output-dir`; pass that directory to
`--generated-sft` during assembly. Generated rows carry regeneration provenance,
and `data/prepared/preparation.json` records which preparation mode was used.
No generated conversations are included in the repository.

`setup_data_paths.py` converts the generated repository-relative DataBench source
paths to absolute paths for this checkout. Run it after each preparation pass.
After moving the checkout, prepare again with `--force`, then run the path setup.
The source recipes remain repository-relative.

## Tests

```bash
python -m unittest discover -s scripts/tests -v
```

The tests use synthetic records and do not call model endpoints.

## Benchmark sources

| Benchmark | Content used in RECAST | Original source and license information |
|---|---|---|
| DataBench | Tabular question-answering examples and the referenced `sample.parquet` tables | [Official dataset](https://huggingface.co/datasets/cardiffnlp/databench). Its dataset card declares MIT and provides links to the original table sources. |
| FinQA | Numerical reasoning questions over financial-report text and tables | [Original repository](https://github.com/czyssrs/FinQA). The repository provides an [MIT license notice](https://github.com/czyssrs/FinQA/blob/main/LICENSE), copyright 2021 Zhiyu Chen. A copy is included in [licenses/FinQA-LICENSE.txt](licenses/FinQA-LICENSE.txt). |
| HiTab | Questions and source records derived from hierarchical tables | [Original repository](https://github.com/microsoft/HiTab). The dataset is distributed under the [Computational Use of Data Agreement, version 1.0](https://github.com/microsoft/HiTab/blob/main/LICENSE). A copy is included in [licenses/HiTab-LICENSE.txt](licenses/HiTab-LICENSE.txt). |
| HotpotQA | Multi-hop questions and supporting text | [Official dataset website](https://hotpotqa.github.io/). The dataset is distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). A copy is included in [licenses/HotpotQA-CC-BY-SA-4.0.txt](licenses/HotpotQA-CC-BY-SA-4.0.txt). |
| LaMP | Personalized citation identification, movie tagging, product rating, news headline generation, scholarly title generation, and tweet paraphrasing | [Official benchmark](https://lamp-benchmark.github.io/) and [download page](https://lamp-benchmark.github.io/download). The project instructs users to follow the licenses of the underlying datasets. |
| MultiHiertt | Numerical reasoning questions over financial-report tables and text | [Original repository](https://github.com/psunlpgroup/MultiHiertt). The repository provides an [MIT license notice](https://github.com/psunlpgroup/MultiHiertt/blob/main/LICENSE), copyright 2022 Penn State NLP Group. A copy is included in [licenses/MultiHiertt-LICENSE.txt](licenses/MultiHiertt-LICENSE.txt). |

## Download sources and versions

The exact revisions, download URLs, and SHA-256 checksums are recorded in
`recipes/downloads.json`:

- DataBench: `cardiffnlp/databench` on Hugging Face; all 80 sample tables and QA files.
- FinQA: the original GitHub repository; train, dev, and test JSON files.
- HiTab: the original GitHub repository; train, dev, and test samples plus the
  table archive. Preparation reads the raw table representation from the archive.
- HotpotQA: the [HotpotQA Hugging Face distribution](https://huggingface.co/datasets/hotpotqa/hotpot_qa),
  distractor train and validation splits.
- LaMP: the official user-based training questions and outputs for tasks 1–5 and
  7; task 2 uses the updated `LaMP_2/new` distribution.
- MultiHiertt: the [Hugging Face mirror used by the original collection](https://huggingface.co/datasets/bevaya/MultiHiertt),
  train and validation splits. Original benchmark attribution is listed above.

The preparation adapters preserve each benchmark's original RECAST representation:
FinQA table cells and prose, HiTab hierarchy and expanded table rows, HotpotQA
paragraphs, LaMP profile records, MultiHiertt HTML tables and paragraphs, and
DataBench file references. Upstream source splits are distinct from RECAST's
selected training, validation, and test assignments, which the recipes preserve.

## Data terms

The repository's Apache-2.0 code license does not replace third-party benchmark
terms. Downloading content directly does not remove those terms: follow the
original sources' conditions when using or subsequently sharing downloaded or
generated data.

FinQA and MultiHiertt provide the linked MIT notices.
HiTab-derived content remains subject to C-UDA v1.0, including its
computational-use restriction and downstream notice requirements. HotpotQA-derived
content remains subject to CC BY-SA 4.0, including attribution, modification
notices, and share-alike requirements. Selection, formatting, and SFT conversation
construction are the adaptations made for RECAST.

For LaMP, consult the [task-specific licensing discussion in the paper](https://arxiv.org/html/2304.11406v4#A6)
and the original dataset terms linked by the project. Tasks 1, 3, 4, 5, and 7 are
listed under CC BY-NC-SA; task 2 includes MovieLens-derived content with separate
redistribution conditions. DataBench's MIT dataset card also identifies original
component sources whose own terms can apply. This contribution downloads all six benchmarks from upstream distributions
and generates or imports SFT conversations locally.

Please acknowledge and cite all six original benchmark projects using the
citation information at the linked sources. Keep the applicable notices when
sharing benchmark-derived content.
