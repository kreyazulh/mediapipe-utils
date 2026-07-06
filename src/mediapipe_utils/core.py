"""Core container for landmark data.

The :class:`Landmarks` object is the numpy-backed middle layer that every
function in this package operates on. It is created by
:func:`mediapipe_utils.from_mediapipe` or :func:`mediapipe_utils.from_array`
and converted back with :func:`mediapipe_utils.to_mediapipe`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Optional, Sequence, Tuple, Union

import numpy as np


class Model(str, Enum):
    HAND = "hand"
    POSE = "pose"
    FACE = "face"


class Space(str, Enum):
    IMAGE = "image"   # normalized image coordinates (MediaPipe default)
    WORLD = "world"   # metric world coordinates (meters)


class Source(str, Enum):
    LEGACY = "legacy"  # NormalizedLandmarkList protobuf (mp.solutions.*)
    TASKS = "tasks"    # Tasks API result dataclasses (mp.tasks.python.vision.*)
    ARRAY = "array"    # constructed from a raw array


class SpaceError(ValueError):
    """Raised when a measure is requested in a unit the coordinate space
    cannot provide (e.g. meters from normalized image coordinates)."""


KeyLike = Union[int, str, Sequence[Union[int, str]], np.ndarray]

_MODEL_COUNTS = {21: Model.HAND, 33: Model.POSE, 468: Model.FACE, 478: Model.FACE}


@dataclass
class Landmarks:
    """Mutable, numpy-backed landmark container.

    Attributes
    ----------
    data:
        float32 array of shape ``(K, 3)`` for a single frame or ``(T, K, 3)``
        for a sequence. ``K`` is 21 (hand), 33 (pose), 468/478 (face).
    model:
        Which landmarker produced the points.
    space:
        ``Space.IMAGE`` (normalized) or ``Space.WORLD`` (meters).
    source:
        Original datatype, used to round-trip with :func:`to_mediapipe`.
    image_size:
        ``(width, height)`` of the source frame, if known. Required by
        image-space geometry (can also be passed per call).
    extras:
        Everything the converter must not lose: ``visibility`` and
        ``presence`` arrays, ``handedness`` label/score, ``blendshapes``,
        ``transformation_matrix`` and a paired ``world`` Landmarks object
        when the result carried both spaces.
    """

    data: np.ndarray
    model: Model
    space: Space = Space.IMAGE
    source: Source = Source.ARRAY
    image_size: Optional[Tuple[int, int]] = None
    extras: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ init
    def __post_init__(self) -> None:
        self.data = np.asarray(self.data, dtype=np.float32)
        if self.data.ndim not in (2, 3):
            raise ValueError(
                f"data must have shape (K, 3) or (T, K, 3); got {self.data.shape}"
            )
        if self.data.shape[-1] != 3:
            raise ValueError(f"last axis must be 3 (x, y, z); got {self.data.shape}")
        self.model = Model(self.model)
        self.space = Space(self.space)
        self.source = Source(self.source)
        k = self.data.shape[-2]
        expected = _MODEL_COUNTS.get(k)
        if expected is not None and expected != self.model:
            raise ValueError(
                f"{k} landmarks looks like {expected.value!r}, not {self.model.value!r}"
            )

    # ------------------------------------------------------------ properties
    @property
    def n_points(self) -> int:
        return self.data.shape[-2]

    @property
    def n_frames(self) -> Optional[int]:
        """Number of frames, or ``None`` for single-frame data."""
        return self.data.shape[0] if self.data.ndim == 3 else None

    @property
    def is_sequence(self) -> bool:
        return self.data.ndim == 3

    # -------------------------------------------------------- key resolution
    def resolve(self, key: KeyLike) -> np.ndarray:
        """Resolve a name / index / group / mixed sequence to an index array."""
        from . import names  # local import to avoid a cycle

        return names.resolve(self.model, key, n_points=self.n_points)

    # ------------------------------------------------------------ item sugar
    def __getitem__(self, key: KeyLike) -> np.ndarray:
        idx = self.resolve(key)
        out = self.data[..., idx, :]
        if np.isscalar(key) or isinstance(key, (int, str, np.integer)):
            out = out[..., 0, :]
        return out

    def __setitem__(self, key: KeyLike, value: Any) -> None:
        idx = self.resolve(key)
        value = np.asarray(value, dtype=np.float32)
        self.data[..., idx, :] = value.reshape((-1, 3)) if value.ndim <= 2 else value

    def __len__(self) -> int:
        return self.n_points

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        shape = "x".join(str(s) for s in self.data.shape)
        size = f", image_size={self.image_size}" if self.image_size else ""
        return (
            f"Landmarks(model={self.model.value}, space={self.space.value}, "
            f"source={self.source.value}, data={shape}{size})"
        )

    # ---------------------------------------------------------------- misc
    def copy(self) -> "Landmarks":
        import copy as _copy

        return Landmarks(
            data=self.data.copy(),
            model=self.model,
            space=self.space,
            source=self.source,
            image_size=self.image_size,
            extras=_copy.deepcopy(self.extras),
        )

    def frame(self, t: int) -> "Landmarks":
        """Return frame ``t`` of a sequence as a single-frame Landmarks view."""
        if not self.is_sequence:
            raise ValueError("frame() is only valid on sequence Landmarks")
        return Landmarks(
            data=self.data[t],
            model=self.model,
            space=self.space,
            source=self.source,
            image_size=self.image_size,
            extras=self.extras,
        )


def infer_model(n_points: int) -> Model:
    try:
        return _MODEL_COUNTS[n_points]
    except KeyError:
        raise ValueError(
            f"cannot infer model from {n_points} landmarks "
            "(expected 21, 33, 468 or 478); pass model= explicitly"
        ) from None
