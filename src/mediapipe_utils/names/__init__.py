"""Semantic names, regions and groups for landmark indices."""
from __future__ import annotations

from typing import Iterable, Optional, Sequence, Union

import numpy as np

from ..core import Model
from . import face as _face
from . import hand as _hand
from . import pose as _pose

_MODULES = {Model.HAND: _hand, Model.POSE: _pose, Model.FACE: _face}


def _norm(s: str) -> str:
    return s.strip().lower().replace(" ", "_").replace("-", "_")


def _module(model: Union[Model, str]):
    return _MODULES[Model(model)]


# --------------------------------------------------------------------- lookup
def name_of(model: Union[Model, str], index: int) -> str:
    """Human-readable identity of a landmark index.

    Returns the point's proper name where one exists (all hand and pose
    points, the named face feature points), otherwise the face region label
    for the index. This answers "what is landmark 67?".
    """
    m = _module(model)
    index = int(index)
    if m.NAMES is not None:
        return m.NAMES[index]
    if index in _face.NAMED_BY_INDEX:
        return _face.NAMED_BY_INDEX[index]
    return _face.region_of(index)


def index_of(model: Union[Model, str], name: str) -> int:
    """Index of a named point. Raises KeyError for unknown names."""
    m = _module(model)
    key = _norm(name)
    if m.NAMES is not None:
        try:
            return m.NAMES.index(key)
        except ValueError:
            raise KeyError(f"unknown {Model(model).value} landmark name: {name!r}") from None
    if key in _face.NAMED:
        return _face.NAMED[key]
    raise KeyError(f"unknown face landmark name: {name!r}")


def indices_of(model: Union[Model, str], key: str) -> tuple:
    """Indices of a named group or region (e.g. 'lips', 'thumb', 'left_arm')."""
    m = _module(model)
    k = _norm(key)
    if k in m.GROUPS:
        return tuple(m.GROUPS[k])
    raise KeyError(f"unknown {Model(model).value} group/region: {key!r}")


def groups(model: Union[Model, str]) -> tuple:
    """Available group/region names for a model."""
    return tuple(sorted(_module(model).GROUPS))


def mirror_swap(model: Union[Model, str]) -> dict:
    return dict(_module(model).MIRROR_SWAP)


# ------------------------------------------------------------------- resolver
def resolve(
    model: Union[Model, str],
    key,
    n_points: Optional[int] = None,
) -> np.ndarray:
    """Resolve a name / index / group / mixed sequence into an index array.

    Accepts: int, str (point name or group name), numpy integer arrays,
    slices, or any iterable mixing the above.
    """
    m = _module(model)

    if isinstance(key, slice):
        return np.arange(n_points or 0)[key]
    if isinstance(key, (int, np.integer)):
        return np.array([int(key)])
    if isinstance(key, str):
        k = _norm(key)
        if k in m.GROUPS:
            return np.asarray(m.GROUPS[k], dtype=int)
        return np.array([index_of(model, k)])
    if isinstance(key, np.ndarray) and key.dtype != object:
        return key.astype(int).ravel()
    if isinstance(key, Iterable):
        out = []
        for item in key:
            out.extend(resolve(model, item, n_points).tolist())
        return np.asarray(out, dtype=int)
    raise TypeError(f"cannot resolve landmark key of type {type(key).__name__}")


__all__ = [
    "name_of",
    "index_of",
    "indices_of",
    "groups",
    "mirror_swap",
    "resolve",
]
