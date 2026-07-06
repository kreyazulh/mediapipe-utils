"""Pose landmark names (33 points), matching MediaPipe's PoseLandmark enum."""

NAMES = (
    "nose",
    "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear",
    "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_pinky", "right_pinky",
    "left_index", "right_index",
    "left_thumb", "right_thumb",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
    "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
)

GROUPS = {
    "face": tuple(range(0, 11)),
    "torso": (11, 12, 23, 24),
    "left_arm": (11, 13, 15, 17, 19, 21),
    "right_arm": (12, 14, 16, 18, 20, 22),
    "left_leg": (23, 25, 27, 29, 31),
    "right_leg": (24, 26, 28, 30, 32),
    "arms": (11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22),
    "legs": (23, 24, 25, 26, 27, 28, 29, 30, 31, 32),
}

# left/right pairs; nose (0) is unpaired.
_PAIRS = (
    (1, 4), (2, 5), (3, 6), (7, 8), (9, 10),
    (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22),
    (23, 24), (25, 26), (27, 28), (29, 30), (31, 32),
)
MIRROR_SWAP = {}
for a, b in _PAIRS:
    MIRROR_SWAP[a] = b
    MIRROR_SWAP[b] = a
