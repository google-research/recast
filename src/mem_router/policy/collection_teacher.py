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

"""Direct-compose router with a minimal delta from the adaptive prompt.

The runtime and validators are inherited unchanged from
``mem_router.runtime.direct_compose``. The prompt starts from the exact adaptive
v2 prompt and replaces only the synthesis response contract so that compose
programs are authored by the router rather than the compiler.
"""

from __future__ import annotations

import mem_router.runtime.direct_compose as direct
import mem_router.runtime.synthesis_v2 as adaptive
from mem_router.runtime.direct_compose import (  # noqa: F401
    AgentOutput,
    ContextRecord,
    OpenAICompatibleChatModel,
    OpenAICompatibleEmbeddingModel,
    Retriever,
    compact_trace,
    parent,
)


_ADAPTIVE_SYNTHESIS_CONTRACT = """Request one-shot compilation:
{
  "action": "SYNTHESIZE",
  "level": "compose|code",
  "evidence_goal": "the exact deterministic evidence operation",
  "required_output": "computed or selected evidence with source IDs",
  "reason": "why a single primitive is insufficient"
}"""

_DIRECT_SYNTHESIS_CONTRACT = """Request one-shot compilation:
{
  "action": "SYNTHESIZE",
  "level": "compose|code",
  "evidence_goal": "the exact deterministic evidence operation",
  "required_output": "computed or selected evidence with source IDs",
  "reason": "why a single primitive is insufficient"
}

For level "compose", also include the connected primitive program:
{
  "program": {
    "name": "short_program_name",
    "description": "evidence produced",
    "steps": [
      {
        "id": "step_name",
        "primitive": "relational|lexical|semantic",
        "input": "source",
        "arguments": {}
      }
    ],
    "emit": ["final_step_name"]
  }
}

Compose program input references are exactly:
- "source": the complete normalized source;
- "evidence": evidence retained by earlier router rounds;
- an earlier step ID.

Use singular "input" for one reference. A relational step may use plural
"inputs" only when joining two or more earlier step outputs; each reference is
then a SQL table named exactly after that step ID. Do not refer to a step before
defining it. Every step must call one available primitive. Emit only the step
outputs needed by the executor."""

if adaptive.ROUTER_PROMPT.count(_ADAPTIVE_SYNTHESIS_CONTRACT) != 1:
    raise RuntimeError("Adaptive synthesis contract changed unexpectedly.")

ROUTER_PROMPT = adaptive.ROUTER_PROMPT.replace(
    _ADAPTIVE_SYNTHESIS_CONTRACT,
    _DIRECT_SYNTHESIS_CONTRACT,
)


class AdaptiveContextRouter(direct.AdaptiveContextRouter):
    """Direct-compose runtime using the minimal adaptive prompt delta."""

    router_prompt = ROUTER_PROMPT
