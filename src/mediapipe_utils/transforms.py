"""Spatial transforms. v0.1 ships the two everyone hand-rolls and gets
subtly wrong: mirror (with left/right identity handling) and translate."""
from __future__ import annotations

import warnings

import numpy as np

from .core import Landmarks, Model, Space
from . import names as _names

__all__ = ["mirror", "translate"]


def mirror(lms: Landmarks, inplace: bool = False) -> Landmarks:
    """Horizontal mirror that keeps semantics intact.

    Three coupled operations, because a bare ``x -> 1 - x`` silently corrupts
    data:

    1. geometry: ``x -> 1 - x`` (IMAGE) or ``x -> -x`` (WORLD);
    2. identity: left/right point pairs are re-indexed via the model's swap
       table (pose: all 16 pairs; face: iris blocks; hands need no intra-hand
       remap);
    3. metadata: the handedness label in ``extras`` is flipped.

    ``mirror(mirror(lms))`` equals ``lms`` exactly.

    Note: MediaPipe assigns handedness assuming a selfie-flipped input; if
    your frames were not flipped, labels are already reversed at the source.
    For FACE, per-vertex left/right re-indexing of the full 468-point mesh is
    not yet applied (planned; requires canonical mesh geometry) — a warning
    is emitted once.
    """
    out = lms if inplace else lms.copy()

    # 1. geometry
    if out.space == Space.IMAGE:
        out.data[..., 0] = 1.0 - out.data[..., 0]
    else:
        out.data[..., 0] = -out.data[..., 0]

    # 2. identity swap
    swap = _names.mirror_swap(out.model)
    if swap:
        perm = np.arange(out.n_points)
        for a, b in swap.items():
            perm[a] = b
        out.data = np.ascontiguousarray(out.data[..., perm, :])
        for key in ("visibility", "presence"):
            if key in out.extras:
                out.extras[key] = np.ascontiguousarray(out.extras[key][..., perm])
    if out.model == Model.FACE and out.n_points >= 468:
        warnings.warn(
            "mirror(): face mesh left/right vertex identities are not "
            "re-indexed in v0.1 (iris blocks are); treat per-vertex semantics "
            "of mirrored faces as approximate",
            stacklevel=2,
        )

    # 3. metadata
    hd = out.extras.get("handedness")
    if hd and hd.get("label") in ("Left", "Right"):
        hd["label"] = "Right" if hd["label"] == "Left" else "Left"

    # mirrored world twin rides along
    if isinstance(out.extras.get("world"), Landmarks):
        out.extras["world"] = mirror(out.extras["world"])

    return out


def translate(lms: Landmarks, delta, inplace: bool = False) -> Landmarks:
    """Offset every point by ``(dx, dy, dz)``. Vectorized one-liner replacing
    the hand-rolled homogeneous-matrix versions of this operation."""
    out = lms if inplace else lms.copy()
    out.data += np.asarray(delta, dtype=np.float32)
    return out
