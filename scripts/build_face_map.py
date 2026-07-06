"""Generate src/mediapipe_utils/_data/face_map.json.

Region seeds come from MediaPipe's own FaceLandmarksConnections sets
(canonical). Every remaining index is assigned to the region of its nearest
seed by breadth-first search over the FACE_LANDMARKS_TESSELATION graph and
flagged derived=true so documentation can be honest about provenance.

Run:  python scripts/build_face_map.py
"""
import json
import os
from collections import deque

from mediapipe.tasks.python.vision import FaceLandmarksConnections as F

OUT = os.path.join(
    os.path.dirname(__file__), "..", "src", "mediapipe_utils", "_data", "face_map.json"
)

SEED_SETS = {
    "lips": F.FACE_LANDMARKS_LIPS,
    "left_eye": F.FACE_LANDMARKS_LEFT_EYE,
    "left_eyebrow": F.FACE_LANDMARKS_LEFT_EYEBROW,
    "left_iris": F.FACE_LANDMARKS_LEFT_IRIS,
    "right_eye": F.FACE_LANDMARKS_RIGHT_EYE,
    "right_eyebrow": F.FACE_LANDMARKS_RIGHT_EYEBROW,
    "right_iris": F.FACE_LANDMARKS_RIGHT_IRIS,
    "face_oval": F.FACE_LANDMARKS_FACE_OVAL,
    "nose": F.FACE_LANDMARKS_NOSE,
}

# Community-standard named points, verified visually against the rendered
# chart (docs/charts/face.png) before committing. Sources: MediaPipe's own
# examples and the tfjs-models keypoint tables.
NAMED = {
    "nose_tip": 1,
    "chin": 152,
    "forehead_top": 10,
    "midpoint_between_eyes": 168,
    "left_eye_outer_corner": 263,
    "left_eye_inner_corner": 362,
    "right_eye_outer_corner": 33,
    "right_eye_inner_corner": 133,
    "mouth_right_corner": 61,
    "mouth_left_corner": 291,
    "upper_lip_mid": 13,
    "lower_lip_mid": 14,
    "right_iris_center": 468,
    "left_iris_center": 473,
}


def main() -> None:
    indices = lambda conns: {c.start for c in conns} | {c.end for c in conns}

    region_of = {}
    for region, conns in SEED_SETS.items():
        for i in sorted(indices(conns)):
            # first assignment wins for overlapping sets (iris vs eye etc.)
            region_of.setdefault(i, region)

    # iris centers are not part of any connection set or the tessellation
    region_of.setdefault(468, "right_iris")
    region_of.setdefault(473, "left_iris")

    seeds = dict(region_of)

    # adjacency over the full tessellation (468 mesh points; irises are not
    # part of the tessellation and are already seeded above)
    adj = {}
    for c in F.FACE_LANDMARKS_TESSELATION:
        adj.setdefault(c.start, set()).add(c.end)
        adj.setdefault(c.end, set()).add(c.start)

    # multi-source BFS: unlabeled vertices take the region of the nearest seed
    q = deque(sorted(seeds))
    dist = {i: 0 for i in seeds}
    while q:
        u = q.popleft()
        for v in adj.get(u, ()):
            if v not in region_of:
                region_of[v] = region_of[u]
                dist[v] = dist[u] + 1
                q.append(v)

    n_total = 478
    missing = [i for i in range(n_total) if i not in region_of]
    assert not missing, f"unassigned indices: {missing}"

    payload = {
        "n_landmarks": n_total,
        "regions": {str(i): region_of[i] for i in range(n_total)},
        "derived": sorted(i for i in region_of if i not in seeds),
        "named": NAMED,
        "provenance": (
            "seeds from mediapipe.tasks FaceLandmarksConnections "
            "(version at build time); remainder assigned by BFS over "
            "FACE_LANDMARKS_TESSELATION; named points from community-standard "
            "tables, visually verified"
        ),
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(payload, f, indent=0, sort_keys=True)

    from collections import Counter

    print("region counts:", dict(Counter(region_of.values())))
    print("seeded:", len(seeds), "derived:", len(payload["derived"]))
    print("wrote", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
