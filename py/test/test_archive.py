# SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
# SPDX-License-Identifier: MIT
import os
import shutil
import zipfile

from ._archive import ARCHIVE, pack, unpack


def test_pack_is_reproducible_and_unpack_keeps_local_edits(tmp_path):
    src = tmp_path / "src"
    (src / "input" / "image.zarr").mkdir(parents=True)
    (src / "input" / "image.zarr" / "0").write_bytes(b"chunk")
    (src / "baseline").mkdir()
    (src / "baseline" / "expected.json").write_text("{}")

    first = pack(src).read_bytes()
    os.utime(src / "input" / "image.zarr" / "0", (1, 1))
    assert pack(src).read_bytes() == first

    dst = tmp_path / "dst"
    dst.mkdir()
    shutil.copy(src / ARCHIVE, dst / ARCHIVE)
    unpack(dst)
    assert (dst / "input" / "image.zarr" / "0").read_bytes() == b"chunk"
    # Tests zip the extracted data, which needs a timestamp of 1980 or later.
    zipfile.ZipInfo.from_file(dst / "input" / "image.zarr" / "0")

    (dst / "baseline" / "expected.json").write_text("regenerated")
    unpack(dst)
    assert (dst / "baseline" / "expected.json").read_text() == "regenerated"

    shutil.rmtree(dst / "input")
    unpack(dst)
    assert (dst / "input" / "image.zarr" / "0").read_bytes() == b"chunk"
