# Evaluation and baselines

This is step 4 of the reproduction guide. Evaluation uses the sealed 300-example six-benchmark test manifest from the data/results archive. Model selection must be complete before opening test results.

Set the manifest explicitly when it is not stored at the default `/mnt` path:

```bash
export FINAL_CODE_ONLY_TEST_MANIFEST=/path/to/fresh_test.questions.jsonl
export FINAL_BASELINE_MANIFEST="$FINAL_CODE_ONLY_TEST_MANIFEST"
```

## Main compact GRPO model

```bash
bash scripts/evaluate.sh main accuracy STEP
```

An explicit checkpoint directory may be supplied as the third argument. Replace `accuracy` with `light-shaped` or `evidence-aware` for the reward comparison.

## Raw and SFT-only ablations

```bash
bash scripts/evaluate.sh raw
bash scripts/evaluate.sh sft
```

Both use compact prompting and the no-compose `direct-code-minimal` framework. The raw condition loads the base Qwen3.5-9B weights; the SFT condition loads the checkpoint recorded in `selected_external_checkpoint.json`.

## GRPO-only ablation

```bash
bash scripts/evaluate.sh grpo-only clean STEP [/path/to/checkpoint]
```

`clean` is the unfiltered light-shaped raw-initialized condition. Use `filtered-light-shaped` or `legacy-binary` only when reproducing those earlier controls. For backward compatibility, `grpo-only STEP` means the clean condition.

## Inference baselines and no-synthesis ablation

```bash
bash scripts/evaluate.sh baseline direct
bash scripts/evaluate.sh baseline long_context
bash scripts/evaluate.sh baseline standard_rag
bash scripts/evaluate.sh baseline ir_cot
bash scripts/evaluate.sh baseline interact_rag
bash scripts/evaluate.sh baseline primitive_only
```

`standard_rag` is the retrieval-only baseline. `primitive_only` is the no-synthesis ablation. IRCoT uses the vendored official inference loop; run `scripts/setup.sh ircot` once before evaluating it. Retrieval-based modes require the BGE-M3 service, which the wrapper starts automatically when needed.

## Zero-shot generalization

After preparing the sealed schema-v2 suite, run any frozen condition through the same launcher:

```bash
bash scripts/evaluate.sh generalization direct
bash scripts/evaluate.sh generalization long_context
bash scripts/evaluate.sh generalization standard_rag
bash scripts/evaluate.sh generalization ir_cot
bash scripts/evaluate.sh generalization interact_rag
bash scripts/evaluate.sh generalization primitive_only
bash scripts/evaluate.sh generalization ours_raw
bash scripts/evaluate.sh generalization ours_sft
bash scripts/evaluate.sh generalization ours_grpo light-shaped STEP /path/to/checkpoint
```

All methods use the same 300 examples. The launcher refuses the obsolete unlabeled schema-v1 suite. Generalization results must not feed back into prompts, rewards, or checkpoint selection.

## Optional compiler-swap analysis

The low-level utilities keep this supporting analysis separate from the main experiment matrix. First freeze the code-used cohort from an existing reference result and its aligned test Parquet:

```bash
mem-router data prepare-compiler-cohort \
  --reference-results reference.jsonl --test-parquet test.parquet \
  --output code_used.questions.jsonl --summary-output cohort.summary.json
```

Evaluate that identical manifest with the frozen exported router while changing only the compiler endpoint/model. Set `TRAJECTORY_COMPILER_ENABLE_THINKING=0` and `TRAJECTORY_COMPILER_USE_SHARED_LIMITER=0` for a local Qwen compiler. Then compare UID-aligned results:

```bash
mem-router evaluate compare-compilers \
  --reference-results reference.jsonl --test-parquet test.parquet \
  --candidate flash_lite=flash_lite.jsonl \
  --candidate qwen3.5_9b=qwen.jsonl --output comparison.json
```

This is conditional accuracy on questions where the reference policy used code, not whole-test accuracy.

## Output and fairness controls

Each run writes per-example JSONL and a summary JSON with overall and family-macro accuracy. Preserve both. The wrappers use the same sealed manifest, deterministic router decoding, disabled thinking, and shared scoring functions. Golden answers are omitted from model inputs. DataBench is split by table, and all six families use family-specific native scoring where required.

The direct and long-context baselines do not start a router server. Controller baselines and learned-policy evaluations use the raw or adapted Qwen server selected by their wrapper. External compiler/executor/judge requests use the credentials and fixed model names in `.env`/the launch environment.
