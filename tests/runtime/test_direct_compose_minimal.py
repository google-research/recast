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

from __future__ import annotations

import sys
from pathlib import Path



import mem_router.runtime.synthesis_v2 as adaptive
from mem_router.data.llamafactory import router_system_prompt
from mem_router.runtime.run import FRAMEWORKS


def test_minimal_direct_prompt_preserves_adaptive_guidance() -> None:
    assert (
        FRAMEWORKS["direct-compose-minimal"]
        == "mem_router.policy.collection_teacher"
    )
    prompt = router_system_prompt("direct-compose-minimal")
    assert 'For level "compose"' in prompt
    assert "why a single primitive is insufficient" in prompt
    assert "Use relational directly when one SQL query" in prompt
    assert len(prompt) < len(adaptive.ROUTER_PROMPT) * 1.30
