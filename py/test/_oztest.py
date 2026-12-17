# SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
# SPDX-License-Identifier: MIT
"""The oztest conformance cases (https://github.com/German-BioImaging/oztest),
pinned to a commit. oztest carries no license, so the cases come from GitHub
rather than the Hugging Face test-data dataset. The TypeScript tests read the
same extracted copy.

Standard library only: `pixi run download-test-data` runs this file in the
small `data` environment.
"""

import hashlib
import http.client
import io
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

OZTEST_COMMIT = "5be22402915d82e77f95fb4677362a1c77fb34fb"
OZTEST_SHA256 = "a88822edf567f001020418b590a467b9c2b83d2b3344bb2a5180356cf67ff107"

_ATTEMPTS = 4
_oztest_dir = Path(__file__).resolve().parent / "data" / "oztest"


def _download(url: str) -> bytes:
    """Fetch url, retrying the transient network failures CI runners hit."""
    for attempt in range(1, _ATTEMPTS):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return response.read()
        except (OSError, http.client.HTTPException) as exc:
            wait = 3 * 2 ** (attempt - 1)
            sys.stderr.write(f"Download of {url} failed: {exc}. Retry in {wait}s\n")
            time.sleep(wait)
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


def oztest_cases_dir() -> Path:
    """Download the oztest cases once and return their ``cases`` directory."""
    root = _oztest_dir / f"oztest-{OZTEST_COMMIT}"
    if root.is_dir():
        return root / "cases"

    url = f"https://github.com/German-BioImaging/oztest/archive/{OZTEST_COMMIT}.tar.gz"
    archive = _download(url)
    digest = hashlib.sha256(archive).hexdigest()
    if digest != OZTEST_SHA256:
        raise RuntimeError(f"{url} has sha256 {digest}, expected {OZTEST_SHA256}")

    # Extract beside the target and rename it into place, so an interrupted run
    # leaves no partial tree for the is_dir() check above to accept.
    _oztest_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=_oztest_dir) as tmp:
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(tmp, filter="data")
        try:
            (Path(tmp) / root.name).rename(root)
        except OSError:
            if not root.is_dir():  # Not a concurrent run that got there first.
                raise
    return root / "cases"


if __name__ == "__main__":
    print(oztest_cases_dir())
