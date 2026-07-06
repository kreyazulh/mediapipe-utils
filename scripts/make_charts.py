"""Regenerate docs/charts/. Hand and pose use canonical 2D layouts; the face
chart prefers real detection output (pass a .npy of shape (478, 3)); without
one it falls back to a spectral layout of the mesh tessellation, which shows
topology and regions but is not anatomically proportioned.

Run:  python scripts/make_charts.py [face_landmarks.npy]
"""
import os
import sys

import numpy as np

import mediapipe_utils as mpu

OUT = os.path.join(os.path.dirname(__file__), "..", "docs", "charts")


def spectral_face_layout() -> np.ndarray:
    """2D layout of the 478 points from the tessellation graph Laplacian."""
    from mediapipe.tasks.python.vision import FaceLandmarksConnections as F

    n = 468
    A = np.zeros((n, n), dtype=np.float64)
    for c in F.FACE_LANDMARKS_TESSELATION:
        A[c.start, c.end] = A[c.end, c.start] = 1.0
    L = np.diag(A.sum(1)) - A
    vals, vecs = np.linalg.eigh(L)
    xy = vecs[:, 1:3]  # Fiedler pair
    xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0) + 1e-12) * 0.9 + 0.05
    # append iris points near their eye centroids
    from mediapipe_utils.names import face as fn
    full = np.zeros((478, 3), dtype=np.float32)
    full[:468, :2] = xy
    for center, rim, eye in ((468, range(469, 473), "right_eye"),
                             (473, range(474, 478), "left_eye")):
        c = xy[np.asarray([i for i in fn.GROUPS[eye] if i < 468])].mean(0)
        full[center, :2] = c
        for k, i in enumerate(rim):
            ang = k * np.pi / 2
            full[i, :2] = c + 0.012 * np.array([np.cos(ang), np.sin(ang)])
    return full


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    mpu.reference_chart("hand", os.path.join(OUT, "hand.png"))
    mpu.reference_chart("pose", os.path.join(OUT, "pose.png"))

    if len(sys.argv) > 1:
        face_arr = np.load(sys.argv[1])
        note = ""
    else:
        face_arr = spectral_face_layout()
        note = " (spectral topology layout; regenerate from a real detection for anatomy)"
    face = mpu.from_array(face_arr, model="face")
    mpu.reference_chart("face", os.path.join(OUT, "face.png"), face_landmarks=face)
    print(f"charts written to {os.path.abspath(OUT)}{note}")


if __name__ == "__main__":
    main()
