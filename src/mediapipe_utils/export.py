"""Convert :class:`Landmarks` back to MediaPipe-compatible objects and to
numpy / dict / dataframe."""
from __future__ import annotations

from typing import Any, Optional

import numpy as np

from .core import Landmarks, Model, Source, Space
from . import names as _names

__all__ = ["to_mediapipe", "to_numpy", "to_dict", "to_dataframe"]


def _single(lms: Landmarks) -> np.ndarray:
    if lms.is_sequence:
        raise ValueError(
            "sequence Landmarks cannot round-trip to a single MediaPipe object; "
            "use lms.frame(t) to select one frame"
        )
    return lms.data


def _to_tasks(lms: Landmarks) -> list:
    """list[NormalizedLandmark] (or Landmark for world space), the exact type
    the Tasks drawing utilities accept. Falls back to a structurally
    compatible dataclass if mediapipe is not installed."""
    try:
        from mediapipe.tasks.python.components.containers.landmark import (
            Landmark,
            NormalizedLandmark,
        )
    except Exception:  # mediapipe absent: structural stand-in
        from dataclasses import dataclass

        @dataclass
        class NormalizedLandmark:  # type: ignore[no-redef]
            x: float = 0.0
            y: float = 0.0
            z: float = 0.0
            visibility: Optional[float] = None
            presence: Optional[float] = None

        Landmark = NormalizedLandmark  # type: ignore[assignment]

    cls = NormalizedLandmark if lms.space == Space.IMAGE else Landmark
    vis = lms.extras.get("visibility")
    pres = lms.extras.get("presence")
    data = _single(lms)
    out = []
    for i, (x, y, z) in enumerate(data):
        out.append(
            cls(
                x=float(x), y=float(y), z=float(z),
                visibility=float(vis[i]) if vis is not None else None,
                presence=float(pres[i]) if pres is not None else None,
            )
        )
    return out


def _to_legacy(lms: Landmarks) -> Any:
    """NormalizedLandmarkList / LandmarkList protobuf. Requires a mediapipe
    version that still ships the legacy protobufs (< 0.10.x removals)."""
    try:
        from mediapipe.framework.formats import landmark_pb2
    except Exception as e:
        raise ImportError(
            "legacy protobuf export needs a mediapipe version that ships "
            "mediapipe.framework.formats.landmark_pb2 (recent wheels removed "
            "the legacy API; e.g. pip install 'mediapipe==0.10.14'). "
            "Alternatively export with target='tasks'."
        ) from e

    msg_cls = (
        landmark_pb2.NormalizedLandmarkList
        if lms.space == Space.IMAGE
        else landmark_pb2.LandmarkList
    )
    msg = msg_cls()
    vis = lms.extras.get("visibility")
    pres = lms.extras.get("presence")
    for i, (x, y, z) in enumerate(_single(lms)):
        p = msg.landmark.add()
        p.x, p.y, p.z = float(x), float(y), float(z)
        if vis is not None:
            p.visibility = float(vis[i])
        if pres is not None:
            p.presence = float(pres[i])
    return msg


def to_mediapipe(lms: Landmarks, target: Optional[str] = None) -> Any:
    """Convert back to a MediaPipe-compatible object.

    ``target`` is ``'legacy'`` (protobuf ``NormalizedLandmarkList``) or
    ``'tasks'`` (``list[NormalizedLandmark]``). Defaults to the source the
    Landmarks were ingested from; array-born Landmarks default to tasks.
    The result is accepted unmodified by the corresponding MediaPipe drawing
    utilities.
    """
    if target is None:
        target = "legacy" if lms.source == Source.LEGACY else "tasks"
    if target == "legacy":
        return _to_legacy(lms)
    if target == "tasks":
        return _to_tasks(lms)
    raise ValueError(f"target must be 'legacy' or 'tasks', got {target!r}")


def to_numpy(lms: Landmarks) -> np.ndarray:
    """Copy of the underlying ``(K, 3)`` / ``(T, K, 3)`` float32 array."""
    return lms.data.copy()


def to_dict(lms: Landmarks, names: bool = True) -> dict:
    """``{name_or_index: (x, y, z)}`` for a single frame."""
    from .names import face as _face  # lazy to keep import light

    data = _single(lms)
    out = {}
    for i, row in enumerate(data):
        key = _names.name_of(lms.model, i) if names else i
        if names and lms.model == Model.FACE and i not in _face.NAMED_BY_INDEX:
            key = f"{key}_{i}"  # face regions repeat; disambiguate with index
        out[key] = tuple(float(v) for v in row)
    return out


def to_dataframe(lms: Landmarks) -> "pandas.DataFrame":
    """Long-format dataframe: frame, type, landmark_index, name, region?, x, y, z.

    Vectorized; matches the community (GISLR-style) layout so it can replace
    hand-rolled per-cell ``.loc`` builders.
    """
    import pandas as pd  # lazy

    data = lms.data if lms.is_sequence else lms.data[None]
    t, k, _ = data.shape
    flat = data.reshape(t * k, 3)
    idx = np.tile(np.arange(k), t)
    frames = np.repeat(np.arange(t), k)
    point_names = [_names.name_of(lms.model, i) for i in range(k)]
    df = pd.DataFrame(
        {
            "frame": frames,
            "type": lms.model.value,
            "landmark_index": idx,
            "name": np.tile(np.asarray(point_names, dtype=object), t),
            "x": flat[:, 0],
            "y": flat[:, 1],
            "z": flat[:, 2],
        }
    )
    if not lms.is_sequence:
        df = df.drop(columns=["frame"])
    return df
