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

from mem_router.evaluation.judge import TrackedModel


class FakeClient:
    last_usage = None

    def __init__(self) -> None:
        self.kwargs = None

    def complete(self, **kwargs):
        self.kwargs = kwargs
        return "{}"


def test_tracked_model_forces_external_temperature_zero() -> None:
    client = FakeClient()
    model = TrackedModel(
        client,
        role="judge",
        forced_temperature=0.0,
    )
    model.complete(
        system_prompt="system",
        user_prompt="user",
        temperature=0.9,
    )
    assert client.kwargs["temperature"] == 0.0
