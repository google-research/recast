#!/usr/bin/env python3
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

"""Download upstream inputs for all six benchmarks into a local cache."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def download(asset, cache, offline=False):
    destination = (cache / asset["path"]).resolve()
    destination.relative_to(cache.resolve())
    expected = asset.get("sha256")
    if destination.is_file():
        if not expected or sha256(destination) == expected:
            return destination
        raise ValueError(f"Checksum mismatch: {destination}; remove it to download again.")
    if offline:
        raise FileNotFoundError(f"Offline cache is missing {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".partial")
    # curl supports resuming the multi-GB LaMP question files after interruption.
    subprocess.run([
        "curl", "--fail", "--location", "--silent", "--show-error",
        "--retry", "3", "--connect-timeout", "30", "--continue-at", "-",
        "--output", str(partial), asset["url"],
    ], check=True)
    if expected and sha256(partial) != expected:
        raise ValueError(f"Checksum mismatch for {asset['path']}; remove {partial} and retry.")
    partial.replace(destination)
    print(f"Downloaded {asset['path']}", flush=True)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "data/cache")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    assets = json.loads((ROOT / "data/recipes/downloads.json").read_text())
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(lambda asset: download(asset, args.cache, args.offline), assets))
    print(f"Verified {len(assets)} files in {args.cache}")


if __name__ == "__main__":
    main()
