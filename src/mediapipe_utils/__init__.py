"""mediapipe-utils: an ergonomic post-processing layer for MediaPipe
landmark output. Inspect, edit, measure, mirror, and convert landmarks
without touching inference.

Unofficial utility library. Not affiliated with Google. "MediaPipe" is a
trademark of Google LLC.

Typical use::

    import mediapipe_utils as mpu

    hands = mpu.from_mediapipe(result, image_size=(1920, 1080))
    hand = hands[0]
    mpu.name_of("hand", 8)                 # 'index_finger_tip'
    hand["index_finger_tip"] = (0.5, 0.4, 0.0)
    mpu.hand_size(hand)                    # pixels, aspect-ratio correct
    back = mpu.to_mediapipe(hand)          # accepted by MediaPipe drawing utils
"""
from .core import Landmarks, Model, Source, Space, SpaceError
from .edit import get, nudge, replace, set  # noqa: A004
from .export import to_dataframe, to_dict, to_mediapipe, to_numpy
from .geometry import (
    angle,
    bbox,
    centroid,
    distance,
    finger_lengths,
    hand_size,
    interocular_distance,
    palm_width,
    span,
)
from .ingest import from_array, from_mediapipe
from .names import groups, index_of, indices_of, name_of
from .transforms import mirror, translate
from .viz import annotate_indices, reference_chart

__version__ = "0.1.0"

__all__ = [
    "Landmarks", "Model", "Space", "Source", "SpaceError",
    "from_mediapipe", "from_array",
    "to_mediapipe", "to_numpy", "to_dict", "to_dataframe",
    "name_of", "index_of", "indices_of", "groups",
    "get", "set", "nudge", "replace",
    "distance", "angle", "bbox", "centroid", "span",
    "hand_size", "palm_width", "finger_lengths", "interocular_distance",
    "mirror", "translate",
    "annotate_indices", "reference_chart",
    "__version__",
]
