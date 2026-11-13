# Data and trajectory collection

This is step 2 of the reproduction guide. Complete the installation in the README first.

## 1. Download the six public benchmarks

```bash
bash scripts/prepare_data.sh download
```

The script downloads FinQA and HiTab from their official GitHub repositories, LaMP tasks 1/2/3/4/5/7 from the official UMass URLs, DataBench from `cardiffnlp/databench`, and caches HotpotQA plus MultiHiertT through Hugging Face. It also writes normalized HiTab and DataBench Lite JSONL manifests to `data/manifests/`.

Set `DATASET_DIR`, `MANIFEST_DIR`, or `HF_HOME` to place large files outside the repository. Set `DOWNLOAD_HF_DATASETS=0` only when the two Hugging Face datasets are already cached or will be downloaded lazily.

## 2. Install the exact paper-manifest release

Raw benchmark downloads are not enough to recreate the exact paper split: the release archive supplies the deterministic four-benchmark base selection that was made before HiTab and DataBench were added.

Place these files from the separate data/results archive at:

```text
data/prepared/fourbench_train.jsonl
data/prepared/fourbench_validation200.jsonl
```

They contain HotpotQA, FinQA, LaMP, and MultiHiertT rows. The collection builder deterministically adds HiTab and DataBench, reserves held-out rows, and creates the final six-family manifests. No CRAG, Oolong, DA-Code, or historical pilot data is required.

Until the data archive is finalized, these two files are the only external paper artifacts that prevent an exact-from-raw split reconstruction. All later filtering and transformations are implemented in this repository.

## 3. Build the six-benchmark collection manifests

```bash
bash scripts/prepare_data.sh collection
```

Defaults:

```text
data/collection/sixbench/full.jsonl
data/collection/sixbench/pilot720.jsonl
data/collection/sixbench/validation.extended250.jsonl
data/collection/sixbench/manifests/{pilot,full}/
```

The pilot contains 120 questions per family. DataBench validation is held out by table, not merely by question, to prevent table leakage. Override `COLLECTION_NUM_MACHINES` when collection will be distributed across a different number of machines.

## 4. Collect trajectories

Trajectory collection uses the raw Qwen3.5-9B router and the `direct-compose-minimal` teacher runtime to generate candidates. The learned policy is later converted to compact direct-code-only actions; compose trajectories are excluded from SFT.

On each machine, run its one-based shard ID:

```bash
bash scripts/collect.sh pilot 1
bash scripts/collect.sh full 1
```

Repeat for every shard, then merge on a machine containing all outputs:

```bash
bash scripts/prepare_data.sh merge-collection pilot
bash scripts/prepare_data.sh merge-collection full
```

The collection launcher requires Docker, BGE-M3, a local OpenAI-compatible Qwen endpoint, and the external compiler/executor/judge credentials configured in `.env`. It tries two candidates first, then spends additional attempts only on unresolved questions.

## 5. Prepare the sealed zero-shot suite

Run this only after the SFT/GRPO data and policy choices are frozen:

```bash
export ZERO_SHOT_REFERENCE_MANIFESTS=/path/to/sft-source-a.jsonl:/path/to/sft-source-b.jsonl
bash scripts/prepare_data.sh generalization
```

The command downloads WikiTableQuestions, the labeled 2WikiMultiHopQA development split, and TAT-QA test-gold when absent, then selects 100 examples from each. It rejects missing labels and audits overlap against the supplied SFT source manifests. The output is schema v2 under `zero_shot_generalization_3bench100_v2_dev_seed20260821`. The earlier schema-v1 suite used unlabeled 2Wiki test rows and must never be evaluated or resumed.

This suite is evaluation-only: do not use it for training, prompt revision, reward design, or checkpoint selection.

## Artifact contract

Keep the following generated files for exact training reproduction:

- the complete six-benchmark manifests and private labels;
- merged pilot and full trajectory JSONL plus their summaries;
- `validation.extended250.jsonl` and the later sealed test/development manifests;
- prepared SFT and GRPO summaries and Parquet files;
- evaluation JSONL and summary JSON.

Model checkpoints are intentionally handled as a separate archive. Do not commit raw datasets, private labels, API keys, caches, or model weights.
