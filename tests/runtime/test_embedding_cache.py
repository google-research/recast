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

import tempfile
import unittest
from pathlib import Path

from mem_router.runtime.cache import SQLiteCachedEmbeddingModel


class FakeEmbeddingModel:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.last_usage = None

    def embed(self, texts):
        values = list(texts)
        self.calls.append(values)
        return [[float(len(text)), float(sum(map(ord, text)))] for text in values]


class EmbeddingCacheTest(unittest.TestCase):
    def test_cache_preserves_order_duplicates_and_persists(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "embeddings.sqlite3"
            first = FakeEmbeddingModel()
            cached = SQLiteCachedEmbeddingModel(
                first, path=path, namespace="model@revision"
            )
            expected = cached.embed(["alpha", "beta", "alpha"])
            self.assertEqual(first.calls, [["alpha", "beta"]])
            self.assertEqual(expected[0], expected[2])

            second = FakeEmbeddingModel()
            reopened = SQLiteCachedEmbeddingModel(
                second, path=path, namespace="model@revision"
            )
            self.assertEqual(
                reopened.embed(["beta", "alpha"]),
                [expected[1], expected[0]],
            )
            self.assertEqual(second.calls, [])

    def test_namespace_prevents_cross_model_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "embeddings.sqlite3"
            one = FakeEmbeddingModel()
            SQLiteCachedEmbeddingModel(
                one, path=path, namespace="one"
            ).embed(["same"])
            two = FakeEmbeddingModel()
            SQLiteCachedEmbeddingModel(
                two, path=path, namespace="two"
            ).embed(["same"])
            self.assertEqual(one.calls, [["same"]])
            self.assertEqual(two.calls, [["same"]])
