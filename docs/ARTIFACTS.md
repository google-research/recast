# Final Dataset Construction Statistics

This document records the data funnel used for the selected six-family,
no-compose/code-only SFT checkpoint and the subsequent GRPO experiments. Counts
come from generated summary artifacts rather than intended quotas.

## Counting conventions

- A **question** or **unique UID** is one benchmark instance.
- A **trajectory** is one attempted end-to-end router execution.
- An **SFT row** is one selected trajectory. Balancing can repeat a UID.
- A **GRPO row** is one question/prompt. Four online rollouts are generated per
  group during training; the stored row count is not a trajectory count.
- LaMP-1/2/3/4/5/7 are one family for balancing and macro evaluation, while
  variant counts are preserved where useful.

## End-to-end funnel

| Pipeline point | Questions/UIDs | Rows or trajectories | Notes |
|---|---:|---:|---|
| Planned full collection, excluding CRAG | 8,600 | Not fully collected locally | Six retained families |
| Actual source used by selected SFT | 4,660 | 11,563 trajectories | Pilot plus machine-2 half-full collection |
| Questions with at least one structurally valid expert | 3,136 | — | Easy + Stage A + Stage B |
| Length-safe selected experts | 3,064 | 3,064 | One best expert per UID |
| Internal SFT validation | 306 | 306 | Stratified 10% UID holdout |
| Natural SFT training | 2,758 | 2,758 | Before repetitions |
| Final balanced SFT training | 2,758 | 3,368 | Stage-B and family repetitions |
| Post-SFT policy-screen candidates | 1,200 | 4,800 trajectories | Four rollouts/question |
| Mixed/nonzero-variance GRPO pool | 575 | 575 natural prompts | At least one success and failure |
| Final balanced GRPO pool | 575 | 624 prompt rows | Repeats only |
| GRPO development validation | 250 | 250 prompts | Disjoint from training |
| Sealed final test | 300 | 300 prompts | 50 per family |

## 1. Original collection universe

The original collection framework was **direct-compose-minimal**, with raw
Qwen3.5-9B as router, BGE-M3 semantic retrieval, and Gemini 3.5 Flash for
compiler/executor/judge. Qwen thinking was disabled. Attempts 0 and 1 were
always generated; attempt 2 was generated only when both initial attempts
failed, and attempt 3 only when attempts 0–2 all failed.

The planned full manifest contained 9,600 questions including 1,000 CRAG
questions. Excluding CRAG leaves 8,600:

| Family | Planned questions, no CRAG |
|---|---:|
| DataBench | 1,650 |
| FinQA | 700 |
| HiTab | 1,750 |
| HotpotQA | 1,450 |
| LaMP combined | 1,350 |
| MultiHiertT | 1,700 |
| **Total** | **8,600** |

LaMP contained 225 questions from each of LaMP-1, 2, 3, 4, 5, and 7.

### Actual collection used for selected SFT

The selected SFT did **not** use all 8,600 planned questions. Its inputs were
the 840-question pilot and the machine-2 half of the full/remainder manifest.
After removing CRAG, this produced 4,660 source questions and 11,563 collected
trajectories:

| Family | Source questions | Trajectories | Mean attempts/question |
|---|---:|---:|---:|
| DataBench | 885 | 2,080 | 2.35 |
| FinQA | 410 | 1,109 | 2.70 |
| HiTab | 935 | 2,381 | 2.55 |
| HotpotQA | 785 | 1,674 | 2.13 |
| LaMP combined | 735 | 1,814 | 2.47 |
| MultiHiertT | 910 | 2,505 | 2.75 |
| **Total** | **4,660** | **11,563** | **2.48** |

Source-question LaMP counts were: LaMP-1 120, LaMP-2 126, LaMP-3 121,
LaMP-4 121, LaMP-5 116, and LaMP-7 131.

## 2. How the code-only SFT data was formed

This is an important provenance limitation: raw trajectories were collected
with **direct-compose-minimal**. Code-only SFT was constructed later by:

1. excluding CRAG questions;
2. excluding every candidate trajectory that used synthesis-compose;
3. requiring Gemini-judge correctness, no pipeline/judge error, the expected
   source framework, and hard structural validity;
4. classifying difficulty using the remaining eligible attempts;
5. selecting at most one expert trajectory per UID;
6. rewriting the retained trajectory framework/prompt to
   **direct-code-minimal** for SFT export;
7. removing serialized examples longer than 15,500 Qwen tokens;
8. holding out 10% of selected UIDs for internal SFT validation;
9. repeating Stage-B rows once, then softly upsampling smaller families with a
   maximum repeat factor of two.

There was **no action balancing**. Selection was quality-only. When several
expert attempts existed, ranking preferred native/exact correctness, higher
answer F1, fewer zero-yield calls and repairs, fewer router turns, and lower
token use.

Thus this tests “filter and prompt-convert direct-compose-collected data into a
no-compose policy,” not “collect directly under a no-compose policy.” A fresh
no-compose recollection is a genuinely different experiment.

### Difficulty definition

- **SFT-easy:** both initial attempts 0 and 1 succeeded.
- **Stage A:** exactly one of attempts 0 and 1 succeeded.
- **Stage B:** neither initial attempt succeeded, but attempt 2 or 3 succeeded.
- **Hard reserve:** no eligible structurally valid expert success.

### Source-question expert-stage breakdown

| Family | Source questions | SFT-easy | Stage A | Stage B | Hard reserve |
|---|---:|---:|---:|---:|---:|
| DataBench | 885 | 425 | 240 | 37 | 183 |
| FinQA | 410 | 60 | 124 | 23 | 203 |
| HiTab | 935 | 147 | 331 | 52 | 405 |
| HotpotQA | 785 | 433 | 247 | 24 | 81 |
| LaMP combined | 735 | 145 | 257 | 27 | 306 |
| MultiHiertT | 910 | 291 | 213 | 60 | 346 |
| **Total** | **4,660** | **1,501** | **1,412** | **223** | **1,524** |

The 3,136 non-hard questions had at least one valid expert. After conversion
and length filtering, 3,064 UIDs retained a usable expert. There were 112
overlength candidate trajectories and 72 UIDs for which no length-safe expert
remained.

## 3. Final SFT training and validation

The natural training set had 2,758 unique UIDs. Stage-B repetition and soft
family balancing produced 3,368 rows while retaining those 2,758 UIDs.

### Final training rows by family and stage

| Family | Final rows | SFT-easy | Stage A | Stage B | Primitive | Code |
|---|---:|---:|---:|---:|---:|---:|
| DataBench | 665 | 383 | 216 | 66 | 0 | 665 |
| FinQA | 349 | 100 | 187 | 62 | 176 | 173 |
| HiTab | 567 | 150 | 329 | 88 | 445 | 122 |
| HotpotQA | 660 | 394 | 224 | 42 | 641 | 19 |
| LaMP combined | 519 | 163 | 280 | 76 | 297 | 222 |
| MultiHiertT | 608 | 291 | 201 | 116 | 294 | 314 |
| **Total** | **3,368** | **1,481** | **1,437** | **450** | **1,853** | **1,515** |

Final repeated-row benchmark counts:

| Benchmark | SFT rows |
|---|---:|
| DataBench | 665 |
| FinQA | 349 |
| HiTab | 567 |
| HotpotQA | 660 |
| LaMP-1 | 77 |
| LaMP-2 | 87 |
| LaMP-3 | 109 |
| LaMP-4 | 54 |
| LaMP-5 | 89 |
| LaMP-7 | 103 |
| MultiHiertT | 608 |
| **Total** | **3,368** |

### Internal SFT validation

| Family | Rows | SFT-easy | Stage A | Stage B |
|---|---:|---:|---:|---:|
| DataBench | 70 | 42 | 24 | 4 |
| FinQA | 19 | 6 | 11 | 2 |
| HiTab | 49 | 14 | 30 | 5 |
| HotpotQA | 70 | 43 | 24 | 3 |
| LaMP combined | 43 | 15 | 25 | 3 |
| MultiHiertT | 55 | 29 | 20 | 6 |
| **Total** | **306** | **149** | **134** | **23** |

The external development set had 250 unseen UIDs: DataBench 25, FinQA 50,
HiTab 25, HotpotQA 50, LaMP 50, and MultiHiertT 50.

### SFT schedule and selected checkpoint

- Global batch: 16.
- Steps per epoch: 211.
- Planned training: two epochs, or 422 optimizer steps.
- Base learning rate: 5e-5 with cosine scheduling.
- Selected adapter: checkpoint 212, approximately one epoch, chosen using
  external development performance rather than internal loss.

## 4. Checkpoint-212-generated policy-screen data

The GRPO screen was generated after SFT under **direct-code-minimal**:

1. Start from 1,560 eligible Stage-A/B questions.
2. Deterministically select 1,200 candidates with soft family coverage.
3. Split them across two machines: 601 and 599 questions.
4. Generate four rollouts/question, yielding 4,800 trajectories.
5. Use Qwen no-thinking with temperature 0.8 and top-p 0.95.
6. Use BGE-M3 retrieval and Gemini 3.5 Flash at temperature 0 for
   compiler/executor/judge.
7. Bucket each question by successful rollout count.

Candidate distribution:

| Family | Candidates |
|---|---:|
| DataBench | 203 |
| FinQA | 166 |
| HiTab | 213 |
| HotpotQA | 201 |
| LaMP combined | 205 |
| MultiHiertT | 212 |
| **Total** | **1,200** |

Candidates contained 968 original Stage-A and 232 Stage-B questions.

### Four-rollout success buckets

| Family | 0/4 | Mixed 1–3/4 | 4/4 | Total |
|---|---:|---:|---:|---:|
| DataBench | 19 | 99 | 85 | 203 |
| FinQA | 25 | 93 | 48 | 166 |
| HiTab | 13 | 111 | 89 | 213 |
| HotpotQA | 12 | 85 | 104 | 201 |
| LaMP combined | 31 | 63 | 111 | 205 |
| MultiHiertT | 49 | 124 | 39 | 212 |
| **Total** | **149** | **575** | **476** | **1,200** |

Exact histogram: 0 successes 149, 1 success 149, 2 successes 197,
3 successes 229, and 4 successes 476. No screen question was classified as an
infrastructure/collection retry.

| Original stage | 0/4 | Mixed | 4/4 | Total |
|---|---:|---:|---:|---:|
| Stage A | 86 | 446 | 436 | 968 |
| Stage B | 63 | 129 | 40 | 232 |

## 5. GRPO datasets

The main pool retained mixed questions because 0/4 and 4/4 groups have zero
within-group reward variance.

| Family | Natural mixed UIDs | Balanced rows | Stage A | Stage B |
|---|---:|---:|---:|---:|
| DataBench | 99 | 99 | 76 | 23 |
| FinQA | 93 | 97 | 70 | 23 |
| HiTab | 111 | 111 | 85 | 26 |
| HotpotQA | 85 | 97 | 69 | 16 |
| LaMP combined | 63 | 96 | 52 | 11 |
| MultiHiertT | 124 | 124 | 94 | 30 |
| **Total** | **575** | **624** | **446** | **129** |

Balancing repeated FinQA four times, HotpotQA 12 times, and LaMP 33 times. It
did not remove unique mixed questions or explicitly balance actions. At batch
size 8, this is 78 optimizer steps/epoch. A 150-step run is about 1.92 epochs;
234 steps is three epochs.

### GRPO variants

| Variant | Initialization | Unique UIDs | Rows | Reward |
|---|---|---:|---:|---|
| filtered_binary | SFT checkpoint 212 | 575 | 624 | Binary terminal judge correctness |
| filtered_shaped | SFT checkpoint 212 | 575 | 624 | 0.90 correctness + 0.08 F1 + 0.02 validity |
| filtered_evidence_aware | SFT checkpoint 212 | 575 | 624 | Evidence-aware shaped reward |
| unfiltered_shaped | SFT checkpoint 212 | 1,200 | 1,200 | Light-shaped reward |
| no_sft_filtered_shaped | Raw Qwen3.5-9B | 575 | 624 | Light-shaped reward |
| no_sft_unfiltered_shaped | Raw Qwen3.5-9B | 1,200 | 1,200 | Light-shaped reward; clean GRPO-only control |
| no_sft_binary | Raw Qwen3.5-9B | 575 | 624 | Binary terminal judge correctness; legacy control |
| unfiltered_binary | SFT checkpoint 212 | 1,200 | 1,200 | Binary terminal judge correctness; legacy control |

The unfiltered pool uses the 1,200 family counts above and has 150 steps/epoch
at batch size 8. The compact reward-screen variants use the same disjoint 300-question development validation set. Earlier binary-matrix artifacts used the 250-question development set recorded in their own summaries.

For binary GRPO, correct complete trajectories receive 1 and incorrect
trajectories receive 0. Invalid router JSON after repair, execution/compiler
failure, or another pipeline exception also receives 0. Gemini roles are forced
to temperature 0; Qwen training rollouts use temperature 0.8/top-p 0.95, while
validation is deterministic and no-thinking.

## 6. Main artifact paths

~~~text
Raw collection summary:
data/collection/sixbench/summary.json

Selected code-only SFT data:
/mnt/mem_router_checkpoints/prepared_data/neutral_direct_v1_full_sixbench_code_only_sft_seed42

Selected SFT adapter:
/mnt/mem_router_checkpoints/sft_direct_compose_final/neutral_direct_v1_full_sixbench_code_only_seed42/checkpoint-212

Checkpoint-212 pass@4 screen:
/mnt/mem_router_checkpoints/prepared_data/final_code_only_ckpt212_pass4_screen1200_seed42

Nonzero-variance screen output:
/mnt/mem_router_checkpoints/prepared_data/final_code_only_ckpt212_nonzero_variance_screen1200_seed42

Final GRPO matrix:
/mnt/mem_router_checkpoints/prepared_data/final_code_only_grpo_matrix_seed42

Sealed 300-question test:
/mnt/mem_router_checkpoints/prepared_data/final_code_only_fresh_test300_seed20260816
~~~

## 7. Implication for fresh no-compose recollection

Fresh **direct-code-minimal** recollection should begin from the 8,600-question
non-CRAG universe—not the 3,368 repeated SFT rows or 1,200 screen questions.
Then rerun quality filtering, difficulty classification, one-expert-per-UID
selection, SFT holdout/balancing, SFT, and the post-SFT pass@4 screen.

Because compose would be absent during collection itself, action selection and
success stages may change substantially. Current counts are useful compute
targets, but should not be imposed as quotas on the new collection.
