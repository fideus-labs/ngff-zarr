# SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
# SPDX-License-Identifier: MIT
import itk
import pytest
from ngff_zarr import itk_image_to_ngff_image

from ._data import test_data_dir, input_images

# Runs inside Pyodide through test/pyodide/run.mjs, not under pytest.
collect_ignore = ["pyodide"]
