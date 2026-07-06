"""Hand landmark names (21 points), matching MediaPipe's HandLandmark enum."""

NAMES = (
    "wrist",
    "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_finger_mcp", "index_finger_pip", "index_finger_dip", "index_finger_tip",
    "middle_finger_mcp", "middle_finger_pip", "middle_finger_dip", "middle_finger_tip",
    "ring_finger_mcp", "ring_finger_pip", "ring_finger_dip", "ring_finger_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
)

GROUPS = {
    "thumb": (1, 2, 3, 4),
    "index_finger": (5, 6, 7, 8),
    "middle_finger": (9, 10, 11, 12),
    "ring_finger": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
    "fingertips": (4, 8, 12, 16, 20),
    "palm": (0, 1, 5, 9, 13, 17),
}

# The 21 hand points are side-agnostic: mirroring swaps the handedness
# label (in extras), not any point indices.
MIRROR_SWAP: dict = {}
