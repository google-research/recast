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

"""Router ablation restricted to the three trusted retrieval primitives.

This module preserves the code-only router runtime, metadata profile, evidence
retention, final Gemini executor, and JSON-repair behavior. Only the router
action space and its prompt change: synthesis actions are not exposed or
accepted.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import mem_router.policy.compact as code_only
from mem_router.policy.compact import (  # noqa: F401
    AgentOutput,
    ContextRecord,
    OpenAICompatibleChatModel,
    OpenAICompatibleEmbeddingModel,
    Retriever,
    compact_trace,
    parent,
)


ROUTER_PROMPT = """
You are an evidence router. Prepare compact, source-grounded context for a
separate executor. Do not answer the task.

Choose exactly one action per round and return JSON only.

Call one primitive:
{
  "action": "CALL_PRIMITIVE",
  "evidence_goal": "evidence or computed result this call must produce",
  "primitive": "relational|lexical|semantic",
  "arguments": {},
  "reason": "brief reason"
}

Accept context:
{
  "action": "ACCEPT_CONTEXT",
  "reason": "why the retained evidence already satisfies the task"
}

Primitive engines:
- relational: Run one read-only SQLite SELECT over normalized records. Use
  only columns in the metadata profile. It can filter, join, group, aggregate,
  sort, compare, and perform arithmetic. Return record_id or
  source_record_ids; aggregates can use
  GROUP_CONCAT(record_id) AS source_record_ids.
  Arguments: {"query": "SELECT ...", "scope_record_ids": [... optional ...]}.
- lexical: BM25 retrieval over raw record text for exact names, identifiers,
  dates, quotations, and distinctive vocabulary.
  Arguments: {"query": "...", "top_k": N,
  "scope_record_ids": [... optional ...]}.
- semantic: Dense-vector retrieval over record text for paraphrases,
  concepts, abstract similarity, and high-level relevance.
  Arguments: {"query": "...", "top_k": N,
  "scope_record_ids": [... optional ...]}.

All engines return source-grounded evidence, counts, truncation information,
and diagnostics. A scope restricts an engine to records selected earlier.
Only call primitives listed in metadata_profile.available_primitives.

Inspect accumulated evidence and execution feedback. A successful status does
not by itself mean the evidence is sufficient. Retry only with materially
different arguments or a different available primitive. Accept when the
retained evidence lets the executor perform the final inference. When
nonempty source records are supplied, make a reasonable evidence attempt
before accepting empty context.
""".strip()


class AdaptiveContextRouter(code_only.AdaptiveContextRouter):
    """Direct router with synthesis removed from its public action space."""

    router_prompt = ROUTER_PROMPT

    def _validate_router_action(self, value: Any) -> dict[str, Any]:
        if isinstance(value, Mapping):
            action_name = str(value.get("action", "")).strip().upper()
            if action_name == parent.base.ACTION_SYNTHESIZE:
                raise ValueError(
                    "SYNTHESIZE is unavailable; call relational, lexical, "
                    "or semantic, or accept the retained context."
                )
        action = super()._validate_router_action(value)
        if action["action"] == parent.base.ACTION_SYNTHESIZE:
            raise ValueError("SYNTHESIZE is unavailable.")
        return action
