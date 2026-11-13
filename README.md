# RECAST: Routing Evidence through Computation, Access, and Synthesized Tools

RECAST (implemented in the `mem_router` Python package) learns a compact policy that routes long-context questions to three retrieval primitives and, only when needed, one-shot generated code. The paper-facing policy uses compact router-state updates and never exposes the historical compose action.

## What this repository reproduces

| Group | Retained condition |
|---|---|
| Main method | compact SFT followed by compact GRPO |
| Inference baselines | direct, long context, retrieval-only, IRCoT, Interact-RAG |
| No-synthesis ablation | primitive-only policy |
| Training ablations | raw Qwen3.5-9B, compact SFT only, GRPO without SFT |
| Reward comparison | accuracy, light-shaped, evidence-aware |
| Zero-shot transfer | WikiTableQuestions, 2WikiMultiHopQA, TAT-QA |

The training and held-out benchmark families are HotpotQA, FinQA, HiTab, MultiHiertT, LaMP (tasks 1, 2, 3, 4, 5, and 7), and DataBench Lite. The sealed zero-shot suite adds WikiTableQuestions, 2WikiMultiHopQA, and TAT-QA only after model selection. A compose-capable policy remains only as the collection teacher needed to regenerate training trajectories; it is not a trainable or evaluated paper condition.

## Start here

Read these in order:

1. [Data and collection](docs/DATASETS.md)
2. [SFT, screening, and GRPO](docs/TRAINING.md)
3. [Evaluation and baselines](docs/EVALUATION.md)

[Artifact statistics](docs/ARTIFACTS.md) is a reference appendix, not another procedure.

## Install

The tested training stack assumes Linux, Docker, eight CUDA GPUs, Python 3.11+, `git`, `curl`, `unzip`, and `jq`. The CUDA driver must support the CUDA 13.0 PyTorch wheels used by the pinned setup.

```bash
git clone https://github.com/google-research/recast.git
cd recast
bash scripts/setup.sh base
bash scripts/setup.sh training all
bash scripts/setup.sh synthesis
cp .env.example .env
```

Edit `.env` with the OpenAI-compatible endpoints and API keys used by the router, compiler, executor, and judge (any OpenAI-compatible server works without a Google account; if you use the Gemini API from the paper's default benchmark configuration, use is subject to the [Gemini API Terms of Service](https://ai.google.dev/gemini-api/terms)). Never commit this file.

IRCoT has one additional setup step:

```bash
bash scripts/setup.sh ircot
```

The training setup clones pinned LlamaFactory and VERL releases. The required VERL compatibility changes are applied idempotently from `patches/verl-v0.8.0-router-grpo-compat.patch`.

## Verify

```bash
bash scripts/verify.sh offline
bash scripts/verify.sh dataset
bash scripts/verify.sh sft
bash scripts/verify.sh grpo
bash scripts/verify.sh evaluation
```

Set `VERIFY_ARTIFACTS=1` to include SFT and GRPO command preflights against prepared local artifacts. Offline tests do not launch training or make paid model requests.

Installation also provides one low-level command for inspecting and running individual pipeline components:

```bash
mem-router --help
```

Most users should follow the documented shell workflows instead of invoking internal modules directly.

## Code walkthrough

When presenting the repository, explain the design before the workflow infrastructure. The following order follows one example from inference through SFT and GRPO.

### Main framework

1. [`policy/compact.py`](src/mem_router/policy/compact.py#L55) defines the paper-facing compact prompt, later-round state delta, and code-only action validation.
2. [`runtime/tools.py`](src/mem_router/runtime/tools.py#L914) contains the central router loop: construct state, retain evidence, execute actions, and terminate with an answer.
3. [`runtime/primitives.py`](src/mem_router/runtime/primitives.py#L783) implements the relational, lexical, and semantic primitive interface.
4. [`runtime/synthesis.py`](src/mem_router/runtime/synthesis.py#L733) implements one-shot generated-code synthesis and sandboxed execution.
5. [`runtime/run.py`](src/mem_router/runtime/run.py#L127) wires a manifest example, models, retriever, and policy together for ordinary inference.

```text
question + source records
        -> compact router policy
        -> relational / lexical / semantic / generated code
        -> retained evidence
        -> final executor answer
```

The two important variants are [`policy/primitive_only.py`](src/mem_router/policy/primitive_only.py), the no-synthesis ablation, and [`policy/collection_teacher.py`](src/mem_router/policy/collection_teacher.py), the compose-capable teacher used only to generate candidate trajectories. [`tests/runtime/test_offline.py`](tests/runtime/test_offline.py) is the shortest executable framework example.

### SFT

1. [`data/sft_dataset.py`](src/mem_router/data/sft_dataset.py#L404) performs trajectory-quality filtering, difficulty classification, holdout construction, and family balancing.
2. [`data/llamafactory.py`](src/mem_router/data/llamafactory.py#L54) converts a collected router trajectory into LlamaFactory messages.
3. [`data/compact_sft.py`](src/mem_router/data/compact_sft.py#L173) converts full router state into the compact representation used by the learned policy.
4. [`configs/sft.yaml`](configs/sft.yaml) records the Qwen3.5-9B LoRA and optimizer configuration.
5. [`scripts/train_sft.sh`](scripts/train_sft.sh) is the public launcher; its resolved schedule and LlamaFactory invocation are in [`scripts/lib/train.bash`](scripts/lib/train.bash#L5).

```text
collected trajectories
        -> quality and compose filtering
        -> family balancing and holdout
        -> LlamaFactory conversion
        -> compact-state conversion
        -> Qwen3.5-9B LoRA SFT
        -> external checkpoint selection
```

### GRPO

1. [`training/policy_screen.py`](src/mem_router/training/policy_screen.py#L49) builds and finalizes the pass@4 policy screen.
2. [`training/variance.py`](src/mem_router/training/variance.py#L53) removes zero-variance questions and balances the retained pool.
3. [`training/grpo_dataset.py`](src/mem_router/training/grpo_dataset.py#L51) defines the VERL Parquet row and deterministic train/validation split.
4. [`training/agent_loop.py`](src/mem_router/training/agent_loop.py#L276) implements the online closed-loop environment. Its rollout method starts at [line 363](src/mem_router/training/agent_loop.py#L363).
5. [`training/reward.py`](src/mem_router/training/reward.py#L248) defines action scoring and the VERL custom-reward entry point.
6. [`training/reward_screen.py`](src/mem_router/training/reward_screen.py) constructs matched filtered/unfiltered, reward, and no-SFT variants.
7. [`configs/grpo.yaml`](configs/grpo.yaml) registers the custom agent loop; [`scripts/train_grpo.sh`](scripts/train_grpo.sh) is the public launcher.

```text
selected SFT checkpoint
        -> four rollouts per question
        -> zero-variance filtering and balancing
        -> reward-variant construction
        -> online router/tool trajectories
        -> terminal answer judgment
        -> VERL LoRA policy update
```

### Evaluation and transfer

[`evaluation/policy.py`](src/mem_router/evaluation/policy.py) runs learned policies and reports both micro and family-macro accuracy. [`data/generalization.py`](src/mem_router/data/generalization.py) constructs the sealed labeled zero-shot suite. [`evaluation/compiler_swap.py`](src/mem_router/evaluation/compiler_swap.py) is an optional paired analysis for questions where the frozen reference policy invoked generated code.

For a 30-minute walkthrough, focus on `policy/compact.py`, `runtime/tools.py`, `data/sft_dataset.py`, `configs/sft.yaml`, `training/agent_loop.py`, and `training/reward.py`.

## Repository layout

```text
configs/                 Qwen SFT and VERL agent-loop configuration
src/mem_router/
  policy/                compact policy, collection teacher, primitive-only ablation
  runtime/               shared retrieval, synthesis, execution, and model clients
  data/                  download, collection, SFT, and sealed-suite preparation
  training/              screening, GRPO data/reward logic, checkpoint handling
  evaluation/            policy/baseline metrics, transfer, and paired analyses
  baselines/             direct, long-context, RAG, IRCoT, and Interact-RAG
scripts/                 documented workflow entry points plus private libraries
tests/                   runtime, data, training, and evaluation regression suites
third_party/ircot/       vendored official IRCoT/CommaQA package (commaqa/) and Apache-2.0 license
```

Generated datasets, outputs, caches, framework checkouts, and model weights are excluded from Git. The exact paper manifests/results and selected checkpoints are distributed separately; their expected locations are documented in the three reproduction guides.

## License

Licensed under the [Apache 2.0 License](LICENSE). Vendored IRCoT/CommaQA code under `third_party/ircot/` retains its upstream Apache-2.0 license.

## Disclaimer

This is not an officially supported Google product.

Eligibility for the [Google Open Source Software Vulnerability Rewards
Program](https://bughunters.google.com/open-source-security) is determined by the [Google Open Source Software Vulnerability Reward Program Rules](https://bughunters.google.com/about/rules/open-source/google-open-source-software-vulnerability-reward-program-rules).
