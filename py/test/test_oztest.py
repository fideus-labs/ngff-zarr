# SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
# SPDX-License-Identifier: MIT
"""The oztest parse_attributes and validate_zarr cases, answered by the oztest
dingus and scored the way the oztest runner scores them. The cases not passed
yet are listed in oztest_known_failures.txt; any other result fails, including
a listed case that passes."""

import hashlib
import io
import json
import shutil
import tarfile
from pathlib import Path

import pytest
from ngff_zarr.oztest_dingus import parse_attributes, validate_zarr

from . import _oztest
from ._oztest import oztest_cases_dir


def _status(case: Path, validity: str) -> str:
    try:
        answer = parse_attributes(case) if case.is_file() else validate_zarr(case)
    except Exception:
        return "error"
    if answer["validity"] == validity:
        return "pass"
    return "xfail" if answer.get("xfail") else "fail"


def test_oztest_cases():
    known = {}
    for line in (
        Path(__file__).with_name("oztest_known_failures.txt").read_text().splitlines()
    ):
        if entry := line.partition("#")[0].split():
            known[entry[1]] = entry[0]
    cases = oztest_cases_dir()
    got = {}
    found = [*(cases / "parse_attributes").rglob("*.json")]
    found += (cases / "validate_zarr").rglob("*.zarr")
    for case in found:
        rel = case.relative_to(cases)
        slug = (rel.parent / rel.name.split(".")[0]).as_posix()
        got[slug] = _status(case, slug.split("/")[3])
    unexpected = [
        f"{slug}: expected {known.get(slug, 'pass')}, got {status}"
        for slug, status in sorted(got.items())
        if status != known.get(slug, "pass")
    ]
    unexpected += [
        f"{slug}: listed, but not a case" for slug in known.keys() - got.keys()
    ]
    assert not unexpected, "\n".join(unexpected)


def test_a_label_image_without_multiscales_is_refused(tmp_path):
    source = oztest_cases_dir() / "validate_zarr/v0.6/core/valid/label/minimal.ome.zarr"
    store = tmp_path / "missing_multiscales.ome.zarr"
    shutil.copytree(source, store)
    document = store / "labels" / "lbl" / "zarr.json"
    node = json.loads(document.read_text())
    del node["attributes"]["ome"]["multiscales"]
    document.write_text(json.dumps(node))

    answer = validate_zarr(store)
    assert answer["validity"] == "invalid"
    assert "labels/lbl" in answer["message"]


def test_oztest_download_is_verified_before_it_is_extracted(tmp_path, monkeypatch):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        info = tarfile.TarInfo(f"oztest-{_oztest.OZTEST_COMMIT}/cases/case.json")
        info.size = 2
        tar.addfile(info, io.BytesIO(b"{}"))
    archive = buffer.getvalue()
    oztest_dir = tmp_path / "oztest"
    monkeypatch.setattr(_oztest, "_oztest_dir", oztest_dir)
    monkeypatch.setattr(_oztest, "_download", lambda _url: archive)

    with pytest.raises(RuntimeError, match="sha256"):
        _oztest.oztest_cases_dir()
    assert not oztest_dir.exists()

    monkeypatch.setattr(_oztest, "OZTEST_SHA256", hashlib.sha256(archive).hexdigest())
    cases = _oztest.oztest_cases_dir()
    assert (cases / "case.json").read_text() == "{}"
    # The temporary extraction directory is gone: only the renamed tree is left.
    assert [p.name for p in oztest_dir.iterdir()] == [cases.parent.name]
