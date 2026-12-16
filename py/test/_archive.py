# SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
# SPDX-License-Identifier: MIT
"""Pack and unpack ngff-zarr-test-data.tar, the archive of the test data.

The Hugging Face dataset fideus-labs/ngff-zarr-test-data holds the test data
twice: as a tree of files, which its pull requests review, and as this
archive of the tree, which `pixi run download-test-data` fetches. One file is
one request, where the ~8,600 files of the tree exceed the anonymous rate
limit. A dataset pull request that changes the tree updates the archive with
`pixi run pack-test-data`.

Standard library only: the small `data` environment runs this file.
"""

import sys
import tarfile
from pathlib import Path

ARCHIVE = "ngff-zarr-test-data.tar"
DIRS = ("input", "baseline")

data_dir = Path(__file__).resolve().parent / "data"


def _normalize(info: tarfile.TarInfo) -> tarfile.TarInfo:
    # The same tree packs to the same bytes on any machine, so the Hub's Xet
    # storage dedups a new archive against the previous one.
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    # Extraction restores it, and tests zip the data: ZIP needs 1980 or later.
    info.mtime = 946684800  # 2000-01-01
    info.mode = 0o755 if info.isdir() else 0o644
    return info


def pack(root: Path = data_dir) -> Path:
    """Write root/ARCHIVE from the input and baseline directories of root."""
    archive = root / ARCHIVE
    partial = root / f"{ARCHIVE}.partial"
    with tarfile.open(partial, "w", format=tarfile.PAX_FORMAT) as tar:
        for name in DIRS:
            tar.add(root / name, arcname=name, filter=_normalize)
    partial.replace(archive)
    return archive


def unpack(root: Path = data_dir) -> None:
    """Extract root/ARCHIVE into root, unless this archive is extracted already.

    The skip keeps local edits, such as regenerated baselines, until the
    archive changes. Deleting input or baseline restores the whole archive.
    Extraction deletes nothing: a file that the archive lacks may be a
    contributor's new data, not uploaded yet. CI starts from an empty
    directory, so files left over from an older archive never reach it.
    """
    stat = (root / ARCHIVE).stat()
    key = f"{stat.st_size} {stat.st_mtime_ns}"
    stamp = root / f".{ARCHIVE}.unpacked"
    if (
        stamp.is_file()
        and stamp.read_text() == key
        and all((root / name).is_dir() for name in DIRS)
    ):
        return
    # An interrupted extraction must not leave a matching stamp behind.
    stamp.unlink(missing_ok=True)
    with tarfile.open(root / ARCHIVE) as tar:
        tar.extractall(root, filter="data")
    stamp.write_text(key)


if __name__ == "__main__":
    command, *root = sys.argv[1:]
    {"pack": pack, "unpack": unpack}[command](*map(Path, root))
