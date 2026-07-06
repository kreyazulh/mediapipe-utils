"""Visual debugging: label indices on a frame, generate reference charts."""
from __future__ import annotations

from typing import Optional

import numpy as np

from .core import Landmarks, Model
from . import names as _names

__all__ = ["annotate_indices", "reference_chart"]


def annotate_indices(
    image: np.ndarray,
    lms: Landmarks,
    keys=None,
    names: bool = False,
    color=(0, 255, 0),
    scale: float = 0.35,
) -> np.ndarray:
    """Draw each selected landmark's index (or name) onto a copy of the
    frame. Answers "which point is 67?" visually. Requires opencv."""
    import cv2  # lazy

    if lms.is_sequence:
        raise ValueError("annotate_indices takes single-frame Landmarks; use lms.frame(t)")
    h, w = image.shape[:2]
    idx = lms.resolve(keys) if keys is not None else np.arange(lms.n_points)
    out = image.copy()
    for i in idx:
        x = int(lms.data[i, 0] * w)
        y = int(lms.data[i, 1] * h)
        label = _names.name_of(lms.model, int(i)) if names else str(int(i))
        cv2.circle(out, (x, y), 1, color, -1)
        cv2.putText(out, label, (x + 2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1)
    return out


# canonical 2D layouts for charts (normalized, hand/pose only; face charts
# use real detection output or the mean of a dataset)
_HAND_LAYOUT = np.array([
    [0.50, 0.95], [0.35, 0.85], [0.24, 0.72], [0.16, 0.60], [0.10, 0.50],
    [0.38, 0.55], [0.36, 0.40], [0.35, 0.29], [0.34, 0.19],
    [0.50, 0.52], [0.50, 0.35], [0.50, 0.23], [0.50, 0.12],
    [0.62, 0.55], [0.64, 0.39], [0.65, 0.28], [0.66, 0.18],
    [0.74, 0.60], [0.78, 0.47], [0.81, 0.38], [0.84, 0.30],
])

_POSE_LAYOUT = np.array([
    [0.50, 0.08],
    [0.545, 0.06], [0.56, 0.06], [0.575, 0.06],
    [0.455, 0.06], [0.44, 0.06], [0.425, 0.06],
    [0.60, 0.08], [0.40, 0.08], [0.53, 0.11], [0.47, 0.11],
    [0.64, 0.22], [0.36, 0.22], [0.70, 0.36], [0.30, 0.36],
    [0.74, 0.50], [0.26, 0.50], [0.77, 0.55], [0.23, 0.55],
    [0.76, 0.57], [0.24, 0.57], [0.74, 0.56], [0.26, 0.56],
    [0.58, 0.52], [0.42, 0.52], [0.60, 0.70], [0.40, 0.70],
    [0.61, 0.86], [0.39, 0.86], [0.61, 0.92], [0.39, 0.92],
    [0.66, 0.95], [0.34, 0.95],
])


def reference_chart(model, path: str, face_landmarks: Optional[Landmarks] = None):
    """Render the index-layout reference chart for a model to ``path``.

    For FACE, pass real detection output (any face) as ``face_landmarks``;
    points are colored by region with named feature points labeled.
    Requires matplotlib.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model = Model(model)
    fig, ax = plt.subplots(figsize=(9, 10))

    if model in (Model.HAND, Model.POSE):
        pts = _HAND_LAYOUT if model == Model.HAND else _POSE_LAYOUT
        ax.scatter(pts[:, 0], 1 - pts[:, 1], s=60, color="#2a6f4e", zorder=3)
        for i, (x, y) in enumerate(pts):
            ax.annotate(
                f"{i}  {_names.name_of(model, i)}",
                (x, 1 - y), xytext=(5, 3), textcoords="offset points", fontsize=7,
            )
        ax.set_title(f"MediaPipe {model.value} landmarks — indices and names")
    else:
        if face_landmarks is None:
            raise ValueError("face chart needs real landmarks; pass face_landmarks=")
        from .names import face as face_names

        pts = face_landmarks.data[..., :2]
        if pts.ndim == 3:
            pts = pts[0]
        regions = sorted(set(face_names.REGIONS.values()))
        cmap = plt.get_cmap("tab10")
        for ri, region in enumerate(regions):
            idx = np.asarray(face_names.GROUPS[region])
            idx = idx[idx < face_landmarks.n_points]
            ax.scatter(pts[idx, 0], 1 - pts[idx, 1], s=6, color=cmap(ri % 10), label=region)
        for name, i in face_names.NAMED.items():
            if i < face_landmarks.n_points:
                ax.annotate(f"{name} ({i})", (pts[i, 0], 1 - pts[i, 1]), fontsize=6,
                            xytext=(4, 2), textcoords="offset points")
        ax.legend(fontsize=7, loc="upper right")
        ax.set_title("MediaPipe face landmarks — regions and named points")

    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path
