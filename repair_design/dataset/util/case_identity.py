"""Stable hashes for benchmark metadata and numeric arrays."""

from __future__ import annotations

import hashlib
import json

import numpy as np


def identity(metadata, *arrays) -> str:
    digest = hashlib.sha256(
        json.dumps(metadata, sort_keys=True, allow_nan=False).encode("utf-8")
    )
    for array in arrays:
        value = np.ascontiguousarray(array)
        digest.update(str((value.shape, value.dtype.str)).encode("utf-8"))
        digest.update(value.tobytes())
    return digest.hexdigest()
