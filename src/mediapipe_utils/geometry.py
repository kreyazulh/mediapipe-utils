"""Geometry that is correct about coordinate spaces.

Rules enforced everywhere:

* WORLD-space Landmarks: computed directly, results in meters.
* IMAGE-space Landmarks: normalized x and y sit on different scales
  (divided by width vs height), so every function first rescales to pixel
  units using image dimensions (``lms.image_size`` or ``image_size=``).
  Computing naively from normalized values skews every distance and angle
  by the aspect ratio; that is the bug this module exists to prevent.
* Requesting meters from IMAGE space raises :class:`SpaceError` instead of
  returning a plausible-but-wrong number. Use world landmarks
  (``lms.extras['world']``) for metric sizes.

z handling in IMAGE space follows MediaPipe's convention (z scaled like x).
All functions broadcast over a leading time axis.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .core import Landmarks, Model, Space, SpaceError

__all__ = [
    "distance",
    "angle",
    "bbox",
    "centroid",
    "span",
    "hand_size",
    "palm_width",
    "finger_lengths",
    "interocular_distance",
]


def _coords(lms: Landmarks, image_size: Optional[Tuple[int, int]]) -> np.ndarray:
    """Data in a metrically consistent unit: meters (WORLD) or pixels (IMAGE)."""
    if lms.space == Space.WORLD:
        return lms.data
    size = image_size or lms.image_size
    if size is None:
        raise SpaceError(
            "image-space geometry needs image dimensions to correct for the "
            "aspect ratio (normalized x and y use different denominators). "
            "Pass image_size=(width, height) or set lms.image_size. "
            "For metric sizes use world landmarks (lms.extras.get('world'))."
        )
    w, h = size
    return lms.data * np.array([w, h, w], dtype=np.float32)


def _unit_guard(lms: Landmarks, unit: Optional[str]) -> None:
    if unit in ("m", "meters", "metric") and lms.space != Space.WORLD:
        raise SpaceError(
            "metric size cannot be computed from normalized image coordinates; "
            "use the world-landmark twin (lms.extras.get('world')) instead"
        )


# ----------------------------------------------------------------- primitives
def distance(lms, a, b, image_size=None, unit=None) -> np.ndarray:
    """Euclidean distance between two points (names or indices).
    Pixels for IMAGE space, meters for WORLD space. Shape () or (T,)."""
    _unit_guard(lms, unit)
    c = _coords(lms, image_size)
    pa = c[..., lms.resolve(a)[0], :]
    pb = c[..., lms.resolve(b)[0], :]
    return np.linalg.norm(pa - pb, axis=-1)


def angle(lms, a, b, c, image_size=None, degrees=True) -> np.ndarray:
    """Angle at vertex ``b`` formed by points ``a-b-c``."""
    x = _coords(lms, image_size)
    pa = x[..., lms.resolve(a)[0], :]
    pb = x[..., lms.resolve(b)[0], :]
    pc = x[..., lms.resolve(c)[0], :]
    v1, v2 = pa - pb, pc - pb
    cos = np.sum(v1 * v2, axis=-1) / (
        np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-9
    )
    ang = np.arccos(np.clip(cos, -1.0, 1.0))
    return np.degrees(ang) if degrees else ang


def bbox(lms, keys=None, image_size=None) -> np.ndarray:
    """Axis-aligned bounding box ``[x_min, y_min, x_max, y_max]`` (last axis),
    over the selection (default: all points)."""
    c = _coords(lms, image_size)
    if keys is not None:
        c = c[..., lms.resolve(keys), :]
    lo = c[..., :2].min(axis=-2)
    hi = c[..., :2].max(axis=-2)
    return np.concatenate([lo, hi], axis=-1)


def centroid(lms, keys=None, image_size=None) -> np.ndarray:
    """Mean point of the selection (default: all points)."""
    c = _coords(lms, image_size)
    if keys is not None:
        c = c[..., lms.resolve(keys), :]
    return c.mean(axis=-2)


def span(lms, axis="x", keys=None, image_size=None) -> np.ndarray:
    """Extent of the selection along ``'x'``, ``'y'`` or ``'z'``."""
    c = _coords(lms, image_size)
    if keys is not None:
        c = c[..., lms.resolve(keys), :]
    ax = "xyz".index(axis)
    return c[..., ax].max(axis=-1) - c[..., ax].min(axis=-1)


# -------------------------------------------------------------- named measures
def _require(lms: Landmarks, model: Model, fn: str) -> None:
    if lms.model != model:
        raise ValueError(f"{fn}() expects {model.value} landmarks, got {lms.model.value}")


def hand_size(lms, image_size=None, unit=None) -> np.ndarray:
    """Wrist to middle fingertip."""
    _require(lms, Model.HAND, "hand_size")
    return distance(lms, "wrist", "middle_finger_tip", image_size, unit)


def palm_width(lms, image_size=None, unit=None) -> np.ndarray:
    """Index MCP to pinky MCP."""
    _require(lms, Model.HAND, "palm_width")
    return distance(lms, "index_finger_mcp", "pinky_mcp", image_size, unit)


_FINGER_CHAINS = {
    "thumb": ("wrist", "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip"),
    "index_finger": ("index_finger_mcp", "index_finger_pip", "index_finger_dip", "index_finger_tip"),
    "middle_finger": ("middle_finger_mcp", "middle_finger_pip", "middle_finger_dip", "middle_finger_tip"),
    "ring_finger": ("ring_finger_mcp", "ring_finger_pip", "ring_finger_dip", "ring_finger_tip"),
    "pinky": ("pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip"),
}


def finger_lengths(lms, image_size=None, unit=None) -> dict:
    """Summed segment lengths per finger: ``{finger_name: length}``."""
    _require(lms, Model.HAND, "finger_lengths")
    _unit_guard(lms, unit)
    out = {}
    for finger, chain in _FINGER_CHAINS.items():
        segs = [distance(lms, a, b, image_size) for a, b in zip(chain, chain[1:])]
        out[finger] = np.sum(segs, axis=0)
    return out


def interocular_distance(lms, image_size=None, unit=None) -> np.ndarray:
    """Outer eye corner to outer eye corner (face landmarks)."""
    _require(lms, Model.FACE, "interocular_distance")
    return distance(lms, "left_eye_outer_corner", "right_eye_outer_corner", image_size, unit)
