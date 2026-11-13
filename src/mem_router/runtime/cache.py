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

"""Persistent content-addressed cache for embedding API clients."""

from __future__ import annotations

import hashlib
import sqlite3
import threading
from array import array
from collections.abc import Sequence
from pathlib import Path
from typing import Any


_SCHEMA_LOCK = threading.Lock()
_INITIALIZED: set[Path] = set()


class SQLiteCachedEmbeddingModel:
    """Cache dense vectors by model namespace and exact UTF-8 text."""

    def __init__(
        self,
        backend: Any,
        *,
        path: str | Path,
        namespace: str,
    ) -> None:
        self.backend = backend
        self.path = Path(path).expanduser().resolve()
        self.namespace = str(namespace)
        self.last_usage: dict[str, int] | None = None
        self._ensure_schema()

    @staticmethod
    def _digest(text: str) -> bytes:
        return hashlib.sha256(text.encode("utf-8")).digest()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=120.0)
        connection.execute("PRAGMA busy_timeout=120000")
        return connection

    def _ensure_schema(self) -> None:
        if self.path in _INITIALIZED:
            return
        with _SCHEMA_LOCK:
            if self.path in _INITIALIZED:
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            connection = self._connect()
            try:
                connection.execute("PRAGMA journal_mode=WAL")
                connection.execute("PRAGMA synchronous=NORMAL")
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS embeddings (
                        namespace TEXT NOT NULL,
                        digest BLOB NOT NULL,
                        dimensions INTEGER NOT NULL,
                        vector BLOB NOT NULL,
                        PRIMARY KEY (namespace, digest)
                    ) WITHOUT ROWID
                    """
                )
                connection.commit()
            finally:
                connection.close()
            _INITIALIZED.add(self.path)

    @staticmethod
    def _encode(vector: Sequence[float]) -> tuple[int, bytes]:
        values = array("f", (float(value) for value in vector))
        return len(values), values.tobytes()

    @staticmethod
    def _decode(dimensions: int, payload: bytes) -> list[float]:
        values = array("f")
        values.frombytes(payload)
        if len(values) != dimensions:
            raise RuntimeError("Cached embedding has inconsistent dimensions.")
        return values.tolist()

    def _read(self, digests: Sequence[bytes]) -> dict[bytes, list[float]]:
        found: dict[bytes, list[float]] = {}
        unique = list(dict.fromkeys(digests))
        connection = self._connect()
        try:
            for start in range(0, len(unique), 400):
                batch = unique[start : start + 400]
                placeholders = ",".join("?" for _ in batch)
                rows = connection.execute(
                    "SELECT digest, dimensions, vector FROM embeddings "
                    f"WHERE namespace = ? AND digest IN ({placeholders})",
                    [self.namespace, *batch],
                )
                for digest, dimensions, payload in rows:
                    found[bytes(digest)] = self._decode(
                        int(dimensions), bytes(payload)
                    )
        finally:
            connection.close()
        return found

    def _write(
        self,
        rows: Sequence[tuple[bytes, Sequence[float]]],
    ) -> None:
        encoded = []
        for digest, vector in rows:
            dimensions, payload = self._encode(vector)
            encoded.append(
                (self.namespace, digest, dimensions, sqlite3.Binary(payload))
            )
        connection = self._connect()
        try:
            connection.executemany(
                "INSERT OR IGNORE INTO embeddings "
                "(namespace, digest, dimensions, vector) VALUES (?, ?, ?, ?)",
                encoded,
            )
            connection.commit()
        finally:
            connection.close()

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        normalized = [str(text) for text in texts]
        if not normalized:
            return []
        digests = [self._digest(text) for text in normalized]
        cached = self._read(digests)
        misses: dict[bytes, str] = {}
        for digest, text in zip(digests, normalized, strict=True):
            if digest not in cached:
                misses.setdefault(digest, text)
        if misses:
            missing_digests = list(misses)
            vectors = self.backend.embed(
                [misses[digest] for digest in missing_digests]
            )
            self.last_usage = getattr(self.backend, "last_usage", None)
            if len(vectors) != len(missing_digests):
                raise RuntimeError(
                    "Embedding backend returned an unexpected vector count."
                )
            new_rows = list(zip(missing_digests, vectors, strict=True))
            self._write(new_rows)
            cached.update(
                (digest, [float(value) for value in vector])
                for digest, vector in new_rows
            )
        else:
            self.last_usage = None
        return [cached[digest] for digest in digests]
