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

"""Adaptive evidence routing with two genuinely different synthesis levels.

Level 1 composes the three stable evidence primitives from
``mem_router.runtime.primitives``. Level 2 asks an LLM to write an unrestricted
Python program. The Python program has no AST allowlist and no import
allowlist. It receives the complete normalized source, accumulated evidence,
the task, the deterministic source profile, and callable primitive engines.

This is intentionally a research implementation. Level-2 programs execute in
the current Python process and therefore have the same authority as the
benchmark runner. Use it only with a trusted code-generating model and an
externally isolated benchmark environment.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Optional

import mem_router.runtime.primitives as base


SYNTHESIS_COMPOSE = "compose"
SYNTHESIS_CODE = "code"
SYNTHESIS_LEVELS = {SYNTHESIS_COMPOSE, SYNTHESIS_CODE}


ROUTER_PROMPT = f"""
You are a low-cost adaptive evidence router. Prepare compact, source-grounded
context for a separate large executor. Do not answer the task.

Choose exactly one action per round and return JSON only.

Call one primitive:
{{
  "action": "CALL_PRIMITIVE",
  "evidence_goal": "evidence this call should retrieve or compute",
  "primitive": "relational|lexical|semantic",
  "arguments": {{}},
  "reason": "brief reason"
}}

Request synthesis:
{{
  "action": "SYNTHESIZE",
  "level": "compose|code",
  "evidence_goal": "source-grounded evidence to produce",
  "input_scope": "relevant source or accumulated evidence",
  "required_output": "evidence the executor needs, including provenance",
  "reason": "why this synthesis level is appropriate"
}}

Accept the prepared evidence:
{{
  "action": "ACCEPT_CONTEXT",
  "reason": "why the evidence is sufficient or best available"
}}

{base.PRIMITIVE_DESCRIPTIONS}

There are two synthesis levels:
- compose: the compiler builds a declarative multi-step program from the three
  primitives. Use it when retrieval, scoping, joins, aggregation, or a simple
  transformation can be expressed by composing those engines.
- code: the compiler writes unrestricted Python. It may import any installed
  package, parse raw or irregular formats, implement any new algorithm, and
  call any of the three primitives any number of times. Use it when the needed
  operation is not naturally expressible as primitive composition, such as
  schema normalization, temporal windows, graph traversal, regex/checksum
  logic, or format detection.

Both synthesis levels are available in round zero. Do not require a primitive
to fail first. Prefer a single primitive for an ordinary lookup or relational
query, compose for an ordinary multi-operation evidence program, and code only
when genuinely new computation or parsing is needed.

Composition can execute and connect primitive operations, but it cannot infer
new semantic relationships inside raw record text. Do not choose compose just
to turn retrieved prose into an explanation or to intersect two searches
without a meaningful shared key. Choose code when the evidence operation must
parse record internals or construct a new representation such as a timeline,
graph, normalized schema, or pattern-validation result.

The compiler prepares evidence, not the final answer. Inspect feedback after
each call. Runtime failures are evidence-routing feedback: repair with a
materially different request or choose another level. Accept when the evidence
is sufficient for the executor's final inference.
""".strip()


CODE_COMPILER_PROMPT = f"""
Write a temporary Python evidence program for the requested operation. Do not
answer the task yourself.

Return JSON only:
{{
  "name": "short_program_name",
  "description": "evidence produced",
  "code": "complete Python statements that assign the final value to result"
}}

The code is unrestricted:
- Any valid Python statements are allowed.
- Any installed package may be imported. There is no import allowlist.
- You may define functions, classes, parsers, algorithms, or data structures.
- You may call any available primitive tool any number of times.
- Each source record has metadata.runtime_path pointing to its readable raw
  content inside the execution environment. You may open and process it.

Runtime variables:
- task: the original task string.
- source_records: every source record as a dictionary containing record_id,
  text, metadata, and parsed content when the text is a JSON object. For a
  file-backed record, text is empty at execution time; open
  metadata.runtime_path for its complete contents.
- accumulated_evidence: evidence retained from earlier router rounds.
- profile: the deterministic source profile.
- tools.available: names of callable primitive engines.
- tools.call(name, **arguments): call any primitive by name.
- tools.relational(query, scope_record_ids=None)
- tools.lexical(query, top_k, scope_record_ids=None)
- tools.semantic(query, top_k, scope_record_ids=None)

Each tool call returns the complete diagnostic result object; retrieved rows
are in its "content" list. Tool behavior:
{base.PRIMITIVE_DESCRIPTIONS}

Accumulated evidence can contain bounded or truncated retrieval previews. When
the requested operation depends on record internals, parse the complete
``source_records`` values or open their metadata.runtime_path files instead of
assuming accumulated previews are complete.

Assign the final evidence to ``result``. It may be a dictionary, a list of
dictionaries, or a scalar. Evidence should normally include
source_record_ids copied from records actually used. Computed aggregates may
cite all contributing source IDs. Keep only the evidence needed by the
executor. Do not hard-code an expected benchmark answer.
""".strip()


def validate_router_action(value: Any) -> dict[str, Any]:
    normalized = base.validate_router_action(value)
    if normalized["action"] != base.ACTION_SYNTHESIZE:
        return normalized
    raw_level = value.get("level") if isinstance(value, Mapping) else None
    level = str(raw_level or "").strip().lower()
    if level not in SYNTHESIS_LEVELS:
        raise ValueError("SYNTHESIZE requires level compose or code.")
    normalized["level"] = level
    return normalized


def validate_code_program(value: Any) -> dict[str, str]:
    """Validate only the compiler interface, never the generated Python."""
    if not isinstance(value, Mapping):
        raise ValueError("Code synthesis output must be an object.")
    name = value.get("name")
    description = value.get("description")
    code = value.get("code")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Code synthesis requires a name.")
    if not isinstance(description, str) or not description.strip():
        raise ValueError("Code synthesis requires a description.")
    if not isinstance(code, str) or not code.strip():
        raise ValueError("Code synthesis requires nonempty Python code.")
    return {
        "name": name.strip(),
        "description": description.strip(),
        "code": code,
    }


def _json_safe(value: Any) -> Any:
    """Convert common Python results to traceable JSON-compatible values."""
    try:
        json.dumps(value, ensure_ascii=False, allow_nan=False)
        return value
    except (TypeError, ValueError):
        pass
    if hasattr(value, "to_dict"):
        try:
            converted = value.to_dict(orient="records")
        except TypeError:
            converted = value.to_dict()
        return _json_safe(converted)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    ):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    return str(value)


def _evidence_list(value: Any) -> list[dict[str, Any]]:
    value = _json_safe(value)
    if isinstance(value, Mapping):
        return [dict(value)]
    if isinstance(value, list):
        return [
            dict(item) if isinstance(item, Mapping) else {"value": item}
            for item in value
        ]
    return [{"value": value}]


def _has_substantive_evidence(items: Sequence[Mapping[str, Any]]) -> bool:
    ignored = {"record_id", "source_record_ids", "provenance"}

    def contains_value(value: Any) -> bool:
        if value is None:
            return False
        if isinstance(value, str):
            return bool(value.strip())
        if isinstance(value, Mapping):
            return any(
                contains_value(item)
                for key, item in value.items()
                if str(key) not in ignored
            )
        if isinstance(value, Sequence) and not isinstance(
            value, (str, bytes, bytearray)
        ):
            return any(contains_value(item) for item in value)
        return True

    return any(contains_value(item) for item in items)


class PrimitiveToolbox:
    """Small Python-facing API over all registered primitive engines."""

    def __init__(self, suite: base.PrimitiveEngineSuite) -> None:
        self._suite = suite
        self.available = tuple(sorted(base.PRIMITIVES))

    def call(self, name: str, **arguments: Any) -> dict[str, Any]:
        return self._suite.execute(str(name).strip().lower(), arguments)

    def relational(
        self,
        query: str,
        scope_record_ids: Optional[Sequence[str]] = None,
    ) -> dict[str, Any]:
        arguments: dict[str, Any] = {"query": query}
        if scope_record_ids is not None:
            arguments["scope_record_ids"] = list(scope_record_ids)
        return self.call(base.PRIMITIVE_RELATIONAL, **arguments)

    def lexical(
        self,
        query: str,
        top_k: int,
        scope_record_ids: Optional[Sequence[str]] = None,
    ) -> dict[str, Any]:
        arguments: dict[str, Any] = {"query": query, "top_k": top_k}
        if scope_record_ids is not None:
            arguments["scope_record_ids"] = list(scope_record_ids)
        return self.call(base.PRIMITIVE_LEXICAL, **arguments)

    def semantic(
        self,
        query: str,
        top_k: int,
        scope_record_ids: Optional[Sequence[str]] = None,
    ) -> dict[str, Any]:
        arguments: dict[str, Any] = {"query": query, "top_k": top_k}
        if scope_record_ids is not None:
            arguments["scope_record_ids"] = list(scope_record_ids)
        return self.call(base.PRIMITIVE_SEMANTIC, **arguments)


def execute_unrestricted_program(
    *,
    code: str,
    task: str,
    source_records: Sequence[Mapping[str, Any]],
    accumulated_evidence: Sequence[Mapping[str, Any]],
    profile: Mapping[str, Any],
    tools: PrimitiveToolbox,
    backend: str = "docker",
) -> list[dict[str, Any]]:
    """Execute unrestricted Python without AST or import filtering.

    Docker is the research default: it places an authority boundary around
    arbitrary code without changing which Python syntax or imports are
    accepted. ``inprocess`` exists only for deterministic unit tests.
    """
    if backend == "docker":
        return _execute_unrestricted_program_docker(
            code=code,
            task=task,
            source_records=source_records,
            accumulated_evidence=accumulated_evidence,
            profile=profile,
            tools=tools,
        )
    if backend != "inprocess":
        raise ValueError(f"Unknown code execution backend: {backend}")
    namespace: dict[str, Any] = {
        "__name__": "__adaptive_evidence_program__",
        "task": task,
        "source_records": list(source_records),
        "accumulated_evidence": list(accumulated_evidence),
        "profile": dict(profile),
        "tools": tools,
    }
    exec(compile(code, "<adaptive-evidence-program>", "exec"), namespace)
    if "result" not in namespace:
        raise ValueError("Generated Python must assign its output to result.")
    return _evidence_list(namespace["result"])


_DOCKER_WORKER = r"""
import json
import os
import time
import traceback
import uuid

WORK = "/work"

class PrimitiveTools:
    available = ("lexical", "relational", "semantic")

    def call(self, name, **arguments):
        request_id = uuid.uuid4().hex
        pending = os.path.join(WORK, "calls", request_id + ".pending")
        request = os.path.join(WORK, "calls", request_id + ".request.json")
        response = os.path.join(WORK, "calls", request_id + ".response.json")
        with open(pending, "w", encoding="utf-8") as handle:
            json.dump({"name": name, "arguments": arguments}, handle)
        os.replace(pending, request)
        deadline = time.monotonic() + 60
        while not os.path.exists(response):
            if time.monotonic() > deadline:
                raise RuntimeError("Primitive tool broker timed out.")
            time.sleep(0.02)
        with open(response, encoding="utf-8") as handle:
            return json.load(handle)

    def relational(self, query, scope_record_ids=None):
        arguments = {"query": query}
        if scope_record_ids is not None:
            arguments["scope_record_ids"] = list(scope_record_ids)
        return self.call("relational", **arguments)

    def lexical(self, query, top_k, scope_record_ids=None):
        arguments = {"query": query, "top_k": top_k}
        if scope_record_ids is not None:
            arguments["scope_record_ids"] = list(scope_record_ids)
        return self.call("lexical", **arguments)

    def semantic(self, query, top_k, scope_record_ids=None):
        arguments = {"query": query, "top_k": top_k}
        if scope_record_ids is not None:
            arguments["scope_record_ids"] = list(scope_record_ids)
        return self.call("semantic", **arguments)

def json_safe(value):
    try:
        json.dumps(value, ensure_ascii=False, allow_nan=False)
        return value
    except (TypeError, ValueError):
        pass
    if hasattr(value, "to_dict"):
        try:
            return json_safe(value.to_dict(orient="records"))
        except TypeError:
            return json_safe(value.to_dict())
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return str(value)

with open(os.path.join(WORK, "payload.json"), encoding="utf-8") as handle:
    payload = json.load(handle)

namespace = {
    "__name__": "__adaptive_evidence_program__",
    "task": payload["task"],
    "source_records": payload["source_records"],
    "accumulated_evidence": payload["accumulated_evidence"],
    "profile": payload["profile"],
    "tools": PrimitiveTools(),
}
try:
    exec(
        compile(payload["code"], "<adaptive-evidence-program>", "exec"),
        namespace,
    )
    if "result" not in namespace:
        raise ValueError("Generated Python must assign its output to result.")
    envelope = {"status": "SUCCESS", "result": json_safe(namespace["result"])}
except BaseException as exc:
    envelope = {
        "status": "FAILURE",
        "error_type": type(exc).__name__,
        "error_msg": str(exc),
        "traceback": traceback.format_exc(),
    }
with open(os.path.join(WORK, "output.json"), "w", encoding="utf-8") as handle:
    json.dump(envelope, handle, ensure_ascii=False, allow_nan=False)
"""


def _runtime_rows(
    source_records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for index, original in enumerate(source_records):
        row = dict(original)
        metadata = dict(row.get("metadata") or {})
        suffix = str(metadata.get("suffix", "")).casefold()
        if not re.fullmatch(r"\.[a-z0-9]{1,12}", suffix):
            suffix = ".txt"
        record_name = re.sub(
            r"[^a-zA-Z0-9_.-]+",
            "_",
            str(row.get("record_id", "record")),
        )
        metadata["runtime_path"] = (
            f"/work/sources/{index:06d}_{record_name}{suffix}"
        )
        row["metadata"] = metadata
        rows.append(row)
    return rows


def _runtime_payload_rows(
    source_records: Sequence[Mapping[str, Any]],
    runtime_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Avoid embedding file-backed contents twice in the worker payload."""
    rows = []
    for original, runtime in zip(source_records, runtime_rows):
        row = dict(runtime)
        metadata = dict(original.get("metadata") or {})
        source_path = Path(str(metadata.get("absolute_path", "")))
        runtime_metadata = dict(row.get("metadata") or {})
        runtime_metadata.pop("absolute_path", None)
        row["metadata"] = runtime_metadata
        if source_path.is_file():
            row["text"] = ""
            row.pop("content", None)
        rows.append(row)
    return rows


def _runtime_safe_value(
    value: Any,
    runtime_rows: Sequence[Mapping[str, Any]],
) -> Any:
    """Remove unreadable host paths and attach container runtime paths."""
    runtime_by_id = {
        str(row.get("record_id")): str(
            (row.get("metadata") or {}).get("runtime_path", "")
        )
        for row in runtime_rows
    }

    def sanitize(item: Any) -> Any:
        if isinstance(item, Mapping):
            result = {
                str(key): sanitize(nested)
                for key, nested in item.items()
                if str(key) != "absolute_path"
            }
            record_id = str(item.get("record_id", ""))
            runtime_path = runtime_by_id.get(record_id, "")
            if runtime_path:
                metadata = result.get("metadata", {})
                metadata = dict(metadata) if isinstance(metadata, Mapping) else {}
                metadata["runtime_path"] = runtime_path
                metadata.pop("absolute_path", None)
                result["metadata"] = metadata
            return result
        if isinstance(item, (list, tuple)):
            return [sanitize(nested) for nested in item]
        return item

    return sanitize(value)


def _execute_unrestricted_program_docker(
    *,
    code: str,
    task: str,
    source_records: Sequence[Mapping[str, Any]],
    accumulated_evidence: Sequence[Mapping[str, Any]],
    profile: Mapping[str, Any],
    tools: PrimitiveToolbox,
    timeout_seconds: int = 90,
) -> list[dict[str, Any]]:
    """Run unrestricted code in a disposable container with tool RPC."""
    configured_timeout = os.getenv("SYNTHESIS_DOCKER_TIMEOUT_SECONDS", "").strip()
    if configured_timeout:
        try:
            timeout_seconds = int(configured_timeout)
        except ValueError as exc:
            raise ValueError(
                "SYNTHESIS_DOCKER_TIMEOUT_SECONDS must be a positive integer."
            ) from exc
    if timeout_seconds <= 0:
        raise ValueError(
            "SYNTHESIS_DOCKER_TIMEOUT_SECONDS must be a positive integer."
        )
    docker_cpus = os.getenv("SYNTHESIS_DOCKER_CPUS", "1").strip()
    docker_memory = os.getenv("SYNTHESIS_DOCKER_MEMORY", "768m").strip()
    docker_pids_limit = os.getenv("SYNTHESIS_DOCKER_PIDS_LIMIT", "128").strip()
    docker_tmpfs = os.getenv("SYNTHESIS_DOCKER_TMPFS", "64m").strip()
    if not all(
        (docker_cpus, docker_memory, docker_pids_limit, docker_tmpfs)
    ):
        raise ValueError("Synthesis Docker resource limits cannot be empty.")
    runtime_rows = _runtime_rows(source_records)
    runtime_evidence = _runtime_safe_value(accumulated_evidence, runtime_rows)
    runtime_profile = _runtime_safe_value(profile, runtime_rows)
    # Snap-packaged Docker cannot reliably bind-mount arbitrary directories
    # below /tmp: the daemon can see the mount point but not the worker files.
    # Keep ephemeral synthesis work below the project by default, while still
    # allowing callers to choose another daemon-visible directory explicitly.
    configured_root = os.getenv("SYNTHESIS_WORK_ROOT", "").strip()
    work_root = (
        Path(configured_root).expanduser()
        if configured_root
        else Path.cwd() / "outputs" / "synthesis_runtime"
    ).resolve()
    work_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="adaptive-code-synthesis-", dir=work_root
    ) as temporary:
        work = Path(temporary)
        calls = work / "calls"
        sources = work / "sources"
        calls.mkdir()
        sources.mkdir()
        for original, row in zip(source_records, runtime_rows):
            path = work / str(row["metadata"]["runtime_path"]).removeprefix(
                "/work/"
            )
            original_metadata = dict(original.get("metadata") or {})
            source_path = Path(
                str(original_metadata.get("absolute_path", ""))
            )
            if source_path.is_file():
                shutil.copy2(source_path, path)
            else:
                path.write_text(
                    str(row.get("text", "")),
                    encoding="utf-8",
                )
        (work / "payload.json").write_text(
            json.dumps(
                {
                    "code": code,
                    "task": task,
                    "source_records": _runtime_payload_rows(
                        source_records,
                        runtime_rows,
                    ),
                    "accumulated_evidence": runtime_evidence,
                    "profile": runtime_profile,
                },
                ensure_ascii=False,
                allow_nan=False,
            ),
            encoding="utf-8",
        )
        (work / "worker.py").write_text(
            _DOCKER_WORKER,
            encoding="utf-8",
        )
        container_name = "adaptive-synthesis-" + uuid.uuid4().hex[:12]
        docker_command = ["docker"]
        if os.getenv("SYNTHESIS_DOCKER_USE_SUDO", "0") == "1":
            docker_command = ["sudo", "-n", "docker"]
        command = [
            *docker_command,
            "run",
            "--rm",
            "--name",
            container_name,
            "--network",
            "none",
            "--read-only",
            "--cpus",
            docker_cpus,
            "--memory",
            docker_memory,
            "--pids-limit",
            docker_pids_limit,
            "--tmpfs",
            f"/tmp:rw,nosuid,size={docker_tmpfs}",
            "-e",
            "HOME=/tmp",
            "-e",
            "XDG_CACHE_HOME=/tmp/.cache",
            "-v",
            f"{work}:/work:rw",
            "-w",
            "/work",
            os.getenv("SYNTHESIS_DOCKER_IMAGE", "python:3.11-slim"),
            "python",
            "worker.py",
        ]
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        processed: set[Path] = set()
        deadline = time.monotonic() + timeout_seconds
        while process.poll() is None:
            if time.monotonic() > deadline:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                raise RuntimeError(
                    "Generated Python exceeded its execution timeout."
                )
            for request_path in calls.glob("*.request.json"):
                if request_path in processed:
                    continue
                processed.add(request_path)
                try:
                    request = json.loads(
                        request_path.read_text(encoding="utf-8")
                    )
                    response = tools.call(
                        request["name"],
                        **request["arguments"],
                    )
                except BaseException as exc:
                    response = {
                        "status": "FAILURE",
                        "error_type": type(exc).__name__,
                        "error_msg": str(exc),
                        "content": [],
                    }
                response_path = request_path.with_name(
                    request_path.name.replace(
                        ".request.json", ".response.json"
                    )
                )
                response_path.write_text(
                    json.dumps(
                        _json_safe(response),
                        ensure_ascii=False,
                        allow_nan=False,
                    ),
                    encoding="utf-8",
                )
            time.sleep(0.02)
        stdout, stderr = process.communicate()
        output_path = work / "output.json"
        if process.returncode != 0 or not output_path.exists():
            raise RuntimeError(
                "Generated Python container failed: "
                + (stderr.strip()[-3000:] or stdout.strip()[-3000:])
            )
        envelope = json.loads(output_path.read_text(encoding="utf-8"))
        if envelope.get("status") != "SUCCESS":
            raise RuntimeError(
                f"{envelope.get('error_type')}: "
                f"{envelope.get('error_msg')}\n"
                f"{str(envelope.get('traceback', ''))[-2500:]}"
            )
        return _evidence_list(envelope.get("result"))


class AdaptiveContextRouter(base.AdaptiveContextRouter):
    """Three primitive engines plus composition and unrestricted code."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.synthesis_level_counts = Counter({
            SYNTHESIS_COMPOSE: 0,
            SYNTHESIS_CODE: 0,
        })

    def reset_task_state(self) -> None:
        super().reset_task_state()
        self.synthesis_level_counts = Counter({
            SYNTHESIS_COMPOSE: 0,
            SYNTHESIS_CODE: 0,
        })

    def _code_synthesis_samples(self) -> list[dict[str, Any]]:
        runtime_by_id = {
            str(row.get("record_id")): row
            for row in _runtime_rows(self.tools.rows)
        }
        samples = []
        for sample in self._synthesis_samples():
            value = dict(sample)
            runtime = runtime_by_id.get(str(value.get("record_id")))
            if runtime is not None:
                metadata = dict(value.get("metadata") or {})
                metadata.pop("absolute_path", None)
                metadata["runtime_path"] = runtime["metadata"][
                    "runtime_path"
                ]
                value["metadata"] = metadata
            samples.append(value)
        return samples

    def _synthesize_code(
        self,
        task: str,
        action: Mapping[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        self.synthesizer_requests += 1
        calls_before = getattr(self.synthesizer_llm, "calls", None)
        started = time.monotonic()
        program: Optional[dict[str, Any]] = None
        raw: Optional[str] = None
        try:
            program, raw = self._call_json(
                self.synthesizer_llm,
                system_prompt=CODE_COMPILER_PROMPT,
                user_prompt=json.dumps(
                    {
                        "tool_specification": action,
                        "task": task,
                        "metadata_profile": _runtime_safe_value(
                            self.profile, _runtime_rows(self.tools.rows)
                        ),
                        "bounded_source_samples": (
                            self._code_synthesis_samples()
                        ),
                        "accumulated_evidence": _runtime_safe_value(
                            self._bounded_evidence(),
                            _runtime_rows(self.tools.rows),
                        ),
                        "recent_execution_feedback": self.feedback_history[-2:],
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                validator=validate_code_program,
                max_tokens=int(
                    os.getenv("TRAJECTORY_COMPILER_MAX_TOKENS", "5000")
                ),
            )
            emitted = execute_unrestricted_program(
                code=program["code"],
                task=task,
                source_records=self.tools.rows,
                accumulated_evidence=self._bounded_evidence(),
                profile=self.profile,
                tools=PrimitiveToolbox(self.tools),
            )
            status = (
                "SUCCESS"
                if _has_substantive_evidence(emitted)
                else "EMPTY"
            )
            feedback = {
                "status": status,
                "tool": "synthesized_code",
                "tool_name": program["name"],
                "synthesis_level": SYNTHESIS_CODE,
                "content": emitted,
                "results": emitted,
                "record_count": len(emitted),
                "returned_count": len(emitted),
                "total_matches": len(emitted),
                "truncated": False,
                "source_record_ids": base._source_ids(emitted),
                "fields_returned": sorted({
                    str(key)
                    for item in emitted
                    for key in item
                }),
                "diagnostics": {"description": program["description"]},
                "error_msg": (
                    None
                    if status == "SUCCESS"
                    else (
                        "The generated program emitted provenance but no "
                        "substantive evidence. Parse the complete source or "
                        "revise the computation."
                    )
                ),
                "raw_synthesizer_output": raw,
            }
        except BaseException as exc:
            failed_program = program or {
                "name": "code_synthesis_failed",
                "description": action.get("required_output", ""),
                "code": "",
            }
            feedback = {
                "status": "FAILURE",
                "tool": "synthesized_code",
                "tool_name": failed_program["name"],
                "synthesis_level": SYNTHESIS_CODE,
                "content": [],
                "results": [],
                "record_count": 0,
                "returned_count": 0,
                "total_matches": 0,
                "truncated": False,
                "source_record_ids": [],
                "fields_returned": [],
                "error_type": type(exc).__name__,
                "error_msg": str(exc)[:4000],
                "diagnostics": {
                    "stage": "generation_or_execution",
                    "failed_program": failed_program,
                },
                "raw_synthesizer_output": raw,
            }
            program = failed_program
        calls_after = getattr(self.synthesizer_llm, "calls", None)
        if isinstance(calls_before, int) and isinstance(calls_after, int):
            self.synthesizer_model_calls += calls_after - calls_before
        else:
            self.synthesizer_model_calls += 1
        feedback["elapsed_ms"] = round(
            (time.monotonic() - started) * 1000,
            3,
        )
        return program, feedback

    def _synthesize(
        self,
        task: str,
        action: Mapping[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        level = str(action["level"])
        self.synthesis_level_counts[level] += 1
        if level == SYNTHESIS_COMPOSE:
            program, feedback = super()._synthesize(task, action)
            feedback["synthesis_level"] = SYNTHESIS_COMPOSE
            if (
                feedback.get("status") == "SUCCESS"
                and not feedback.get("content")
            ):
                feedback["status"] = "EMPTY"
                feedback["error_msg"] = (
                    "The composition executed but emitted no evidence. "
                    "Refine the primitive plan or use code if parsing or a "
                    "new computation is required."
                )
            return program, feedback
        return self._synthesize_code(task, action)

    def _working_memory(self, termination: str) -> dict[str, Any]:
        memory = super()._working_memory(termination)
        memory["synthesis_level_calls"] = {
            level: int(self.synthesis_level_counts[level])
            for level in sorted(SYNTHESIS_LEVELS)
        }
        return memory

    def run(self, task: str) -> base.previous.fixed.base.AgentOutput:
        self.reset_task_state()

        for round_index in range(self.max_router_rounds):
            router_input = self._router_input(task, round_index)
            action, raw_action = self._call_json(
                self.router_llm,
                system_prompt=ROUTER_PROMPT,
                user_prompt=router_input,
                validator=validate_router_action,
                max_tokens=1400,
            )
            trace_item: dict[str, Any] = {
                "round": round_index,
                "router_input": json.loads(router_input),
                "router_output": raw_action,
                "action": action,
                "program": {
                    "operations": [{
                        "op": action["action"].lower(),
                        **{
                            key: value
                            for key, value in action.items()
                            if key != "action"
                        },
                    }]
                },
                "results": [],
            }

            if action["action"] == base.ACTION_ACCEPT:
                trace_item["accepted_evidence_count"] = len(self.evidence)
                self.trace.append(trace_item)
                return base.previous.fixed.base.AgentOutput(
                    answer=self._answer(task),
                    working_memory=self._working_memory("router_accept"),
                    trace=self.trace,
                )

            synthesized_program = None
            if action["action"] == base.ACTION_CALL_PRIMITIVE:
                feedback = self.tools.execute(
                    action["primitive"],
                    action["arguments"],
                )
                result_kind = "primitive"
                origin = action["primitive"]
            else:
                synthesized_program, feedback = self._synthesize(task, action)
                trace_item["synthesized_program"] = synthesized_program
                result_kind = "synthesize"
                origin = str(
                    (synthesized_program or {}).get(
                        "name", "synthesized_program"
                    )
                )

            added = 0
            if feedback["status"] == "SUCCESS":
                added = self._retain(
                    feedback.get("content", []),
                    origin=origin,
                )
            feedback["new_evidence_count"] = added
            temporary = base.previous.fixed.base.TemporaryResult(
                id=base.previous.fixed.base.new_id("result"),
                kind=result_kind,
                content=feedback,
            )
            trace_item["results"].append(dataclasses.asdict(temporary))
            self.feedback_history.append({
                "round": round_index,
                "action": action,
                "result": self._feedback_summary(feedback),
            })
            self.trace.append(trace_item)

        self.trace.append({
            "round": self.max_router_rounds,
            "action": {
                "action": base.ACTION_ACCEPT,
                "reason": "router round budget exhausted",
            },
            "program": {
                "operations": [{
                    "op": base.ACTION_ACCEPT.lower(),
                    "reason": "router round budget exhausted",
                }]
            },
            "results": [],
            "accepted_evidence_count": len(self.evidence),
            "automatic_budget_termination": True,
        })
        return base.previous.fixed.base.AgentOutput(
            answer=self._answer(task),
            working_memory=self._working_memory("max_router_rounds"),
            trace=self.trace,
        )


compact_trace = base.compact_trace
AgentOutput = base.AgentOutput
ContextRecord = base.ContextRecord
Retriever = base.Retriever
OpenAICompatibleChatModel = base.OpenAICompatibleChatModel
OpenAICompatibleEmbeddingModel = base.OpenAICompatibleEmbeddingModel
