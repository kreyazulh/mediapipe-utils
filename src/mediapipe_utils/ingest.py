"""Ingest MediaPipe output into :class:`~mediapipe_utils.core.Landmarks`.

All detection is structural (duck typing); this module never imports
mediapipe, so it works with any mediapipe version and with saved objects.
"""
from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from .core import Landmarks, Model, Source, Space, infer_model

__all__ = ["from_mediapipe", "from_array"]


# ---------------------------------------------------------------- primitives
def _is_point(obj: Any) -> bool:
    return hasattr(obj, "x") and hasattr(obj, "y")


def _point_source(pt: Any) -> Source:
    # Tasks containers are dataclasses; legacy points are protobuf messages.
    return Source.TASKS if hasattr(pt, "__dataclass_fields__") else Source.LEGACY


def _points_to_array(points: Sequence[Any]) -> Tuple[np.ndarray, dict]:
    n = len(points)
    data = np.empty((n, 3), dtype=np.float32)
    vis = np.zeros(n, dtype=np.float32)
    pres = np.zeros(n, dtype=np.float32)
    has_vis = has_pres = False
    for i, p in enumerate(points):
        data[i, 0] = p.x
        data[i, 1] = p.y
        data[i, 2] = getattr(p, "z", 0.0) or 0.0
        v = getattr(p, "visibility", None)
        if v is not None:
            vis[i] = v
            has_vis = True
        pr = getattr(p, "presence", None)
        if pr is not None:
            pres[i] = pr
            has_pres = True
    extras = {}
    if has_vis and vis.any():
        extras["visibility"] = vis
    if has_pres and pres.any():
        extras["presence"] = pres
    return data, extras


def _from_point_list(
    points: Sequence[Any],
    *,
    model: Optional[Model],
    space: Space,
    image_size: Optional[Tuple[int, int]],
    extras: Optional[dict] = None,
) -> Landmarks:
    data, ex = _points_to_array(points)
    if extras:
        ex.update(extras)
    return Landmarks(
        data=data,
        model=model or infer_model(len(points)),
        space=space,
        source=_point_source(points[0]),
        image_size=image_size,
        extras=ex,
    )


def _handedness_label(h: Any) -> Optional[dict]:
    """Normalize the various handedness containers to {'label', 'score'}."""
    if h is None:
        return None
    # tasks: list[Category]; legacy: ClassificationList protobuf
    if hasattr(h, "classification"):  # legacy protobuf
        c = h.classification[0]
        return {"label": c.label, "score": float(c.score)}
    if isinstance(h, (list, tuple)) and h:
        c = h[0]
        label = getattr(c, "category_name", None) or getattr(c, "display_name", None)
        return {"label": label, "score": float(getattr(c, "score", 0.0))}
    return None


# -------------------------------------------------------------------- public
def from_array(
    arr: np.ndarray,
    model: Optional[str] = None,
    space: str = "image",
    image_size: Optional[Tuple[int, int]] = None,
) -> Landmarks:
    """Build Landmarks from a raw ``(K, 3)`` or ``(T, K, 3)`` array
    (e.g. loaded from parquet/npy datasets)."""
    arr = np.asarray(arr, dtype=np.float32)
    m = Model(model) if model else infer_model(arr.shape[-2])
    return Landmarks(arr, m, Space(space), Source.ARRAY, image_size, {})


def from_mediapipe(
    obj: Any,
    image_size: Optional[Tuple[int, int]] = None,
    model: Optional[str] = None,
) -> List[Landmarks]:
    """Convert any MediaPipe landmark output into a list of Landmarks.

    Accepts, per detected instance in the input:

    * a legacy ``NormalizedLandmarkList`` / ``LandmarkList`` protobuf
    * a full legacy solution result (``multi_hand_landmarks`` /
      ``pose_landmarks`` / ``face_landmarks`` / Holistic-style attributes)
    * a Tasks result (``HandLandmarkerResult`` / ``PoseLandmarkerResult`` /
      ``FaceLandmarkerResult``)
    * a plain ``list`` of point objects (one instance)

    Returns one :class:`Landmarks` per detected instance, in result order.
    World-landmark twins ride along in ``extras['world']``.
    """
    m = Model(model) if model else None
    out: List[Landmarks] = []

    # --- bare protobuf NormalizedLandmarkList / LandmarkList
    if hasattr(obj, "landmark"):
        pts = list(obj.landmark)
        space = Space.IMAGE if type(obj).__name__.startswith("Normalized") else Space.WORLD
        return [_from_point_list(pts, model=m, space=space, image_size=image_size)]

    # --- plain list of points (single instance)
    if isinstance(obj, (list, tuple)) and obj and _is_point(obj[0]):
        return [_from_point_list(list(obj), model=m, space=Space.IMAGE, image_size=image_size)]

    # --- Tasks results ------------------------------------------------------
    def _tasks_lists(attr):  # list-of-lists of points, or None
        v = getattr(obj, attr, None)
        if isinstance(v, list) and (not v or isinstance(v[0], list)):
            return v
        return None

    hands = _tasks_lists("hand_landmarks")
    if hands is not None:
        worlds = _tasks_lists("hand_world_landmarks") or []
        handed = getattr(obj, "handedness", None) or []
        for i, pts in enumerate(hands):
            ex = {}
            hd = _handedness_label(handed[i]) if i < len(handed) else None
            if hd:
                ex["handedness"] = hd
            if i < len(worlds):
                ex["world"] = _from_point_list(
                    worlds[i], model=Model.HAND, space=Space.WORLD, image_size=None
                )
            out.append(
                _from_point_list(pts, model=Model.HAND, space=Space.IMAGE,
                                 image_size=image_size, extras=ex)
            )
        return out

    faces = _tasks_lists("face_landmarks")
    if faces is not None:
        shapes = getattr(obj, "face_blendshapes", None) or []
        mats = getattr(obj, "facial_transformation_matrixes", None) or []
        for i, pts in enumerate(faces):
            ex = {}
            if i < len(shapes):
                ex["blendshapes"] = shapes[i]
            if i < len(mats):
                ex["transformation_matrix"] = mats[i]
            out.append(
                _from_point_list(pts, model=Model.FACE, space=Space.IMAGE,
                                 image_size=image_size, extras=ex)
            )
        return out

    poses = _tasks_lists("pose_landmarks")
    if poses is not None:
        worlds = _tasks_lists("pose_world_landmarks") or []
        for i, pts in enumerate(poses):
            ex = {}
            if i < len(worlds):
                ex["world"] = _from_point_list(
                    worlds[i], model=Model.POSE, space=Space.WORLD, image_size=None
                )
            out.append(
                _from_point_list(pts, model=Model.POSE, space=Space.IMAGE,
                                 image_size=image_size, extras=ex)
            )
        return out

    # --- legacy full results ------------------------------------------------
    legacy_multi = getattr(obj, "multi_hand_landmarks", None)
    if legacy_multi is not None or hasattr(obj, "multi_handedness"):
        worlds = getattr(obj, "multi_hand_world_landmarks", None) or []
        handed = getattr(obj, "multi_handedness", None) or []
        for i, nll in enumerate(legacy_multi or []):
            ex = {}
            hd = _handedness_label(handed[i]) if i < len(handed) else None
            if hd:
                ex["handedness"] = hd
            if i < len(worlds) and worlds[i] is not None:
                ex["world"] = from_mediapipe(worlds[i], model="hand")[0]
            lm = _from_point_list(list(nll.landmark), model=Model.HAND,
                                  space=Space.IMAGE, image_size=image_size, extras=ex)
            out.append(lm)
        return out

    # legacy pose / face / holistic-style attributes (each a single protobuf)
    for attr, mdl in (
        ("pose_landmarks", Model.POSE),
        ("face_landmarks", Model.FACE),
        ("left_hand_landmarks", Model.HAND),
        ("right_hand_landmarks", Model.HAND),
        ("multi_face_landmarks", Model.FACE),
    ):
        v = getattr(obj, attr, None)
        if v is None:
            continue
        items = list(v) if attr.startswith("multi_") else [v]
        for nll in items:
            ex = {}
            if attr == "left_hand_landmarks":
                ex["handedness"] = {"label": "Left", "score": 1.0}
            elif attr == "right_hand_landmarks":
                ex["handedness"] = {"label": "Right", "score": 1.0}
            if attr == "pose_landmarks":
                w = getattr(obj, "pose_world_landmarks", None)
                if w is not None:
                    ex["world"] = from_mediapipe(w, model="pose")[0]
            lm = _from_point_list(list(nll.landmark), model=mdl,
                                  space=Space.IMAGE, image_size=image_size, extras=ex)
            out.append(lm)
    if out:
        return out

    raise TypeError(
        f"could not recognize {type(obj).__name__} as MediaPipe landmark output; "
        "pass a landmarker result, a NormalizedLandmarkList, or a list of points"
    )
