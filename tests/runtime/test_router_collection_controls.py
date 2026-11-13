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

import json
import sys
from pathlib import Path
from urllib.error import HTTPError
from unittest import mock



from mem_router.evaluation.policy import StatefulOpenAIChatModel
from mem_router.data.llamafactory import convert_trajectory


class _Response:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps({
            "choices": [{"message": {"content": '{"action":"ok"}'}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4},
        }).encode()


def test_stateful_router_requests_json_object_mode() -> None:
    model = StatefulOpenAIChatModel(
        model="router",
        api_key="local",
        base_url="http://router/v1",
        json_object_mode=True,
    )
    with mock.patch(
        "mem_router.evaluation.policy.urllib.request.urlopen",
        return_value=_Response(),
    ) as urlopen:
        model.complete(system_prompt="system", user_prompt="input")

    request = urlopen.call_args.args[0]
    payload = json.loads(request.data)
    assert payload["response_format"] == {"type": "json_object"}


def test_stateful_router_retries_context_adjustment_after_retry_budget() -> None:
    model = StatefulOpenAIChatModel(
        model="router",
        api_key="local",
        base_url="http://router/v1",
        max_retries=1,
    )
    transient = HTTPError("http://router", 503, "unavailable", {}, None)
    transient.read = mock.Mock(return_value=b"temporarily unavailable")
    context = HTTPError("http://router", 400, "bad request", {}, None)
    context.read = mock.Mock(return_value=(
        b"maximum context length is 100 tokens; "
        b"prompt contains at least 80 input tokens"
    ))
    with mock.patch(
        "mem_router.evaluation.policy.urllib.request.urlopen",
        side_effect=[transient, context, _Response()],
    ) as urlopen, mock.patch("mem_router.evaluation.policy.time.sleep"):
        result = model.complete(
            system_prompt="system", user_prompt="input", max_tokens=64
        )
    assert result == '{"action":"ok"}'
    assert urlopen.call_count == 3
    assert json.loads(urlopen.call_args.args[0].data)["max_tokens"] == 12


def test_sft_export_strips_collection_intervention() -> None:
    row = {
        "uid": "demo",
        "benchmark": "hotpotqa",
        "question_type": "qa",
        "framework": "direct-compose-minimal",
        "selection": {
            "quality": {
                "expert": True,
                "answer_exact": True,
                "answer_f1": 1.0,
                "support_recall": 1.0,
            }
        },
        "collection_controls": {"forced_first_action_mode": "primitive"},
        "router_validation_events": [{"repair_count": 1}],
        "trace": [{
            "router_input": {
                "task": "Question",
                "metadata_profile": {},
                "controlled_action_intervention": {
                    "required_mode": "primitive"
                },
            },
            "action": {
                "action": "ACCEPT_CONTEXT",
                "reason": "Evidence is sufficient.",
            },
        }],
    }

    converted = convert_trajectory(row)
    router_input = json.loads(converted["conversations"][0]["value"])
    assert "controlled_action_intervention" not in router_input
    assert converted["metadata"]["counterfactual_first_action_mode"] == "primitive"
    assert converted["metadata"]["router_repairs"] == 1
