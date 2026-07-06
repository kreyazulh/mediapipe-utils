"""Edit landmarks in place, by name or index; write back via to_mediapipe."""
from __future__ import annotations

from typing import Optional

import numpy as np

from .core import Landmarks

__all__ = ["get", "set", "nudge", "replace"]


def get(lms: Landmarks, key) -> np.ndarray:
    """Coordinates of the selected point(s). Single key -> shape (3,)
    (or (T, 3) for sequences); multiple keys -> (N, 3) / (T, N, 3)."""
    return lms[key]


def set(lms: Landmarks, key, value) -> Landmarks:  # noqa: A001 - deliberate
    """Set point(s) to the given (x, y, z). Broadcasts over selection and
    frames. Returns lms for chaining; mutation is in place."""
    lms[key] = value
    return lms


def nudge(lms: Landmarks, key, delta) -> Landmarks:
    """Add an (dx, dy, dz) offset to the selected point(s), in place."""
    idx = lms.resolve(key)
    lms.data[..., idx, :] += np.asarray(delta, dtype=np.float32)
    return lms


def replace(
    lms: Landmarks,
    keys,
    source: Landmarks,
    source_keys=None,
) -> Landmarks:
    """Copy points from another Landmarks into this one.

    ``replace(pose, ["left_wrist", 17, 19, 21], hand,
              ["wrist", "pinky_mcp", "index_finger_mcp", "middle_finger_mcp"])``
    performs the classic graft of hand landmarks onto pose wrist points in
    one call. ``source_keys`` defaults to ``keys`` (same-model copy).
    """
    dst = lms.resolve(keys)
    src = source.resolve(source_keys if source_keys is not None else keys)
    if len(dst) != len(src):
        raise ValueError(f"selection sizes differ: {len(dst)} destination vs {len(src)} source")
    lms.data[..., dst, :] = source.data[..., src, :]
    return lms
