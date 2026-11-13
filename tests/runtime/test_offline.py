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

import importlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock




class ScriptedModel:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.calls = 0
        self.requests = []

    def complete(self, **kwargs):
        self.calls += 1
        self.requests.append(kwargs)
        return next(self.outputs)


class FrameworkSmokeTest(unittest.TestCase):
    def run_framework(
        self,
        module_name: str,
    ) -> tuple[ScriptedModel, ScriptedModel]:
        module = importlib.import_module(module_name)
        router = ScriptedModel([
            '{"action":"CALL_PRIMITIVE","evidence_goal":"author birthplace",'
            '"primitive":"lexical","arguments":{"query":"Tolkien Bloemfontein",'
            '"top_k":2},"reason":"retrieve exact evidence"}',
            '{"action":"ACCEPT_CONTEXT","reason":"evidence is sufficient"}',
        ])
        compiler = ScriptedModel([])
        executor = ScriptedModel(["Bloemfontein"])
        records = [
            module.ContextRecord(
                id="r1",
                text="J. R. R. Tolkien was born in Bloemfontein.",
                metadata={"title": "Tolkien"},
            )
        ]
        agent = module.AdaptiveContextRouter(
            router_llm=router,
            abstraction_llm=compiler,
            operator_llm=compiler,
            execution_llm=executor,
            retriever=module.Retriever(
                records,
                source_description="One encyclopedia paragraph.",
            ),
            max_router_rounds=3,
        )
        result = agent.run("Where was Tolkien born?")
        self.assertEqual(result.answer, "Bloemfontein")
        self.assertEqual(result.trace[0]["action"]["primitive"], "lexical")
        return router, executor

    def test_adaptive(self):
        self.run_framework("mem_router.runtime.synthesis_v2")

    def test_adaptive_honors_router_token_budget(self):
        with mock.patch.dict(
            os.environ, {"TRAJECTORY_ROUTER_MAX_TOKENS": "321"}
        ):
            router, _ = self.run_framework(
                "mem_router.runtime.synthesis_v2"
            )
        self.assertEqual(router.requests[0]["max_tokens"], 321)

    def test_adaptive_honors_executor_token_budget(self):
        with mock.patch.dict(
            os.environ, {"TRAJECTORY_EXECUTOR_MAX_TOKENS": "4096"}
        ):
            _, executor = self.run_framework(
                "mem_router.runtime.synthesis_v2"
            )
        self.assertEqual(executor.requests[0]["max_tokens"], 4096)

    def test_file_backed_runtime_payload_omits_duplicate_text(self):
        module = importlib.import_module(
            "mem_router.runtime.synthesis"
        )
        with tempfile.TemporaryDirectory() as temporary:
            source_path = Path(temporary) / "large.csv"
            source_path.write_text("column\nvalue\n")
            source_records = [
                {
                    "record_id": "file",
                    "text": "column\nvalue\n",
                    "content": {"duplicated": True},
                    "metadata": {
                        "absolute_path": str(source_path),
                        "suffix": ".csv",
                    },
                },
                {
                    "record_id": "inline",
                    "text": "keep me",
                    "content": {"kept": True},
                    "metadata": {},
                },
            ]
            runtime_rows = module._runtime_rows(source_records)
            payload_rows = module._runtime_payload_rows(
                source_records,
                runtime_rows,
            )
            router = object.__new__(module.AdaptiveContextRouter)
            router.tools = SimpleNamespace(rows=source_records)
            router._synthesis_samples = lambda: [dict(source_records[0])]
            compiler_samples = router._code_synthesis_samples()
            runtime_evidence = module._runtime_safe_value(
                [{"content": source_records[0]}], runtime_rows
            )

        self.assertEqual(payload_rows[0]["text"], "")
        self.assertNotIn("content", payload_rows[0])
        self.assertNotIn("absolute_path", payload_rows[0]["metadata"])
        self.assertTrue(
            payload_rows[0]["metadata"]["runtime_path"].endswith(
                "000000_file.csv"
            )
        )
        self.assertEqual(payload_rows[1]["text"], "keep me")
        self.assertEqual(payload_rows[1]["content"], {"kept": True})
        self.assertNotIn("absolute_path", compiler_samples[0]["metadata"])
        self.assertIn("runtime_path", compiler_samples[0]["metadata"])
        evidence_metadata = runtime_evidence[0]["content"]["metadata"]
        self.assertNotIn("absolute_path", evidence_metadata)
        self.assertIn("runtime_path", evidence_metadata)

    def test_explicit_abstention_detection_is_conservative(self):
        evaluator = importlib.import_module(
            "mem_router.evaluation.policy"
        )
        self.assertTrue(evaluator.obvious_abstention("I don't know."))
        self.assertTrue(
            evaluator.obvious_abstention("Insufficient information")
        )
        self.assertFalse(
            evaluator.obvious_abstention(
                "The answer is unknown in source A but resolved in source B."
            )
        )
        self.assertTrue(
            evaluator.obvious_abstention(
                "The evidence does not contain the answer, so it is unavailable.",
                "a concrete gold answer",
            )
        )
        self.assertFalse(
            evaluator.obvious_abstention(
                "An Inconvenient Truth (the source note was unavailable)",
                "An Inconvenient Truth",
            )
        )
        self.assertFalse(
            evaluator.obvious_abstention("unavailable", "invalid question")
        )

    def test_openai_client_sends_reasoning_effort_when_configured(self):
        module = importlib.import_module("mem_router.runtime.foundation")
        response = mock.MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps(
            {
                "choices": [{"message": {"content": "ok"}}],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            }
        ).encode()
        client = module.OpenAICompatibleChatModel(
            model="gemini-3.5-flash",
            api_key="test",
            base_url="https://example.invalid",
            include_temperature=False,
            reasoning_effort="low",
        )
        with mock.patch(
            "urllib.request.urlopen", return_value=response
        ) as urlopen:
            self.assertEqual(
                client.complete(
                    system_prompt="system",
                    user_prompt="user",
                    max_tokens=16384,
                ),
                "ok",
            )
        request = urlopen.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(payload["reasoning_effort"], "low")
        self.assertEqual(payload["max_tokens"], 16384)
        self.assertNotIn("temperature", payload)


    def test_openai_client_can_disable_qwen_thinking(self):
        module = importlib.import_module("mem_router.runtime.foundation")
        response = mock.MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps(
            {"choices": [{"message": {"content": "ok"}}]}
        ).encode()
        client = module.OpenAICompatibleChatModel(
            model="qwen3.5-9b-compiler",
            api_key="local",
            base_url="http://localhost:8201/v1",
            enable_thinking=False,
        )
        with mock.patch(
            "urllib.request.urlopen", return_value=response
        ) as urlopen:
            self.assertEqual(
                client.complete(system_prompt="system", user_prompt="user"),
                "ok",
            )
        payload = json.loads(urlopen.call_args.args[0].data)
        self.assertEqual(
            payload["chat_template_kwargs"], {"enable_thinking": False}
        )



if __name__ == "__main__":
    unittest.main()
