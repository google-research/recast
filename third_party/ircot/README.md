# IRCoT inference adaptation

`third_party/ircot/commaqa` vendors the official CommaQA inference package from the IRCoT
implementation at https://github.com/StonyBrookNLP/ircot, commit
`3c1820f698eea5eeddb4fba3c56b64c961e063e4`.
`src/mem_router/baselines/ircot.py` invokes the published `StepByStepCOTGenParticipant`
and `StepByStepExitControllerParticipant` classes directly.

Only the model and retrieval interfaces are changed for this repository:

- Qwen3.5-9B replaces the released GPT-3/Flan-T5 generators.
- BGE-M3 dense retrieval over each benchmark example's supplied source replaces
  Elasticsearch BM25 over dataset-specific Wikipedia indices.
- The released dataset-specific few-shot demonstrations are intentionally not
  loaded, so the prompt consists only of the current context, question, and
  accumulated reasoning, matching IRCoT's empty-prompt execution path.
- Generic source identifiers replace Wikipedia page titles.

The sentence-at-a-time generation, answer termination regex, maximum-sentence
exit, removal of purely reasoning sentences from retrieval queries, and
question-or-last-generated-factual-sentence query rule are retained.

The upstream project is licensed under Apache License 2.0; see `LICENSE`.
