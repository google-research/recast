# Training and screening

This is step 3 of the reproduction guide. It assumes the merged trajectories from [DATASETS.md](DATASETS.md) and the SFT/RL environments from the README.

All paper-facing policies use Qwen3.5-9B, LoRA, disabled thinking, `direct-code-minimal`, and compact router state. Paths under `/mnt/mem_router_checkpoints` can be overridden with the environment variables shown in each launcher.

## 1. Prepare compact SFT data

```bash
bash scripts/prepare_data.sh sft
bash scripts/prepare_data.sh compact-sft
```

The first command filters failed/low-quality candidates, excludes compose actions, balances benchmark families, and exports LlamaFactory train/internal-validation data. The second rewrites router state into the compact prompt representation used by the final policy.

## 2. Train and select the SFT checkpoint

```bash
bash scripts/train_sft.sh run
bash scripts/train_sft.sh select
```

The training launcher derives steps from the prepared summary and defaults to two epochs. Screening evaluates checkpoints near quarter-, half-, one-, and two-epoch landmarks on the external 250-example development set, then writes `selected_external_checkpoint.json`. Do not choose a checkpoint on the sealed test set.

A command-only preflight is available after the data exists:

```bash
SFT_DRY_RUN=1 bash scripts/train_sft.sh run
```

## 3. Collect pass@4 candidates and apply zero-variance filtering

```bash
bash scripts/train_grpo.sh screen
bash scripts/train_grpo.sh screen-shard 1
# Repeat the previous line for each configured machine.
bash scripts/train_grpo.sh merge-screen
```

The screen samples four trajectories per question from the selected compact SFT policy. The merge step drops questions whose sampled rewards have zero variance, prevents overlap with development/test data, and creates the balanced GRPO candidate pool. This is the zero-variance filtering stage referred to in the paper.

## 4. Build GRPO reward variants

```bash
bash scripts/train_grpo.sh prepare
```

This creates matched accuracy, light-shaped, and evidence-aware variants, plus filtered/unfiltered controls and raw-initialized no-SFT variants. Filtered reward comparisons share byte-identical training data; the unfiltered SFT/no-SFT pair also shares byte-identical training data. Every variant shares the same validation Parquet.

## 5. Train the main model

```bash
bash scripts/train_grpo.sh run accuracy
```

Use `light-shaped` or `evidence-aware` to reproduce the reward ablations. The launcher validates the selected SFT adapter, compact-data metadata, and reward mode before invoking VERL. It retains recent checkpoints and protects the best validation checkpoints outside VERL's rolling retention pool.

Dry-run without launching Ray/GPUs:

```bash
GEMINI_API_KEY=preflight-only FINAL_CODE_ONLY_GRPO_DRY_RUN=1 \
  bash scripts/train_grpo.sh run accuracy
```

## 6. GRPO-only ablation

```bash
bash scripts/train_grpo.sh grpo-only clean
```

The recommended clean ablation initializes raw Qwen3.5-9B and trains on the complete 1,200-question unfiltered pool with the light-shaped reward. This avoids changing both initialization and filtering relative to a named unfiltered SFT-initialized control. Two earlier conditions remain explicit when needed:

```bash
bash scripts/train_grpo.sh grpo-only filtered-light-shaped
bash scripts/train_grpo.sh grpo-only legacy-binary
```

All GRPO-only checkpoints live under the `from-raw/lora` branch.

## 7. Export a selected GRPO checkpoint

A standalone vLLM evaluator needs a merged Hugging Face model rather than VERL FSDP actor shards:

```bash
bash scripts/train_grpo.sh export /path/to/global_step_N /path/to/exported_hf_model
```

The merge is idempotent and can require roughly 40 GB CPU RAM. Keep the original VERL checkpoint until the exported model has been verified.

## Reproducibility controls

- Collection, split, screening, and GRPO scripts expose explicit seeds and write summaries.
- Router evaluation uses temperature 0; stochastic collection/GRPO values are set by the launchers.
- Generated Python runs in the network-isolated synthesis Docker image.
- The VERL patch is required; `scripts/train_grpo.sh` refuses an unpatched checkout.
- Keep the selected SFT manifest, GRPO data summaries, validation summaries, and exact launch environment together with checkpoint archives.
