# mediapipe-utils

Ergonomic post-processing for [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/guide) landmark output. Inspect, edit, measure, mirror, and convert Hand, Pose, and Face landmarks — without touching inference. You keep running `landmarker.detect(image)` exactly as before; this library makes the result pleasant to work with.

> Unofficial utility library. Not affiliated with Google. "MediaPipe" is a trademark of Google LLC.

## Why

MediaPipe's raw output is awkward: the legacy API returns protobufs that don't play well with Python tooling, the Tasks API returns largely immutable dataclasses, face landmarks have no human-readable names anywhere, and every project rewrites the same distance/mirror/cleanup code — usually with the same aspect-ratio bug.

```python
# before: editing one pose point (real code from a sign-language project)
setattr(results.pose_landmarks.landmark[15], 'x', new_pose_list[0])
setattr(results.pose_landmarks.landmark[15], 'y', new_pose_list[1])
setattr(results.pose_landmarks.landmark[15], 'z', new_pose_list[2])
setattr(results.pose_landmarks.landmark[17], 'x', results.left_hand_landmarks.landmark[17].x)
# ... 70 more lines of this

# after
import mediapipe_utils as mpu
mpu.replace(pose, ["left_wrist", 17, 19, 21], hand,
            ["wrist", "pinky_mcp", "index_finger_mcp", "middle_finger_mcp"])
```

## Install

```bash
pip install mediapipe-utils            # numpy is the only hard dependency
pip install "mediapipe-utils[all]"     # + pandas, opencv, matplotlib extras
```

## Five verbs in ten lines

```python
import mediapipe_utils as mpu

hands = mpu.from_mediapipe(result, image_size=(1920, 1080))  # any MediaPipe output
hand = hands[0]

mpu.name_of("face", 67)                    # "what is landmark 67?" -> its region
mpu.name_of("hand", 8)                     # 'index_finger_tip'

hand["index_finger_tip"] = (0.52, 0.40, 0) # edit by name, in place
size_px = mpu.hand_size(hand)              # aspect-ratio-correct pixels
back = mpu.to_mediapipe(hand)              # accepted by MediaPipe drawing utils
```

## Features

- **Named access** for all three models, including the missing piece: a region label for every one of the 478 face landmark indices (`lips`, `left_eye`, `face_oval`, ...) plus the community-standard named feature points (`nose_tip`, `chin`, `mouth_left_corner`, ...). Groups: `hand["thumb"]`, `mpu.indices_of("pose", "left_arm")`, `mpu.indices_of("face", "lips")`.
- **Edit with write-back.** The container is mutable numpy; `to_mediapipe()` returns real MediaPipe container objects that the official drawing utilities accept unmodified.
- **Geometry that refuses to be wrong.** Normalized x and y are divided by different image dimensions; naive math skews every measurement by the aspect ratio. All image-space functions require image dimensions and correct for it. Asking for meters from image space raises `SpaceError` and points you at world landmarks instead of returning a plausible number.
- **Mirror that doesn't corrupt data.** `mirror()` flips geometry, re-indexes left/right point pairs (pose swap table built in), and flips the handedness label together. `mirror(mirror(x)) == x` exactly.
- **Sequences from day one.** Every function broadcasts over a leading time axis `(T, K, 3)`; parquet/npy datasets enter via `from_array`.
- **Export**: `to_numpy`, `to_dict`, and a vectorized `to_dataframe` in the community long format (`frame, type, landmark_index, name, x, y, z`).
- **Debug viz**: `annotate_indices(image, lms)` labels indices on the frame; `reference_chart(model, path)` renders index-layout charts.

## Input support

| Input | Ingest | Export |
|---|---|---|
| Tasks results (`HandLandmarkerResult`, `PoseLandmarkerResult`, `FaceLandmarkerResult`) | yes | yes (`list[NormalizedLandmark]`) |
| Legacy protobufs (`NormalizedLandmarkList`, solution results) | yes (duck-typed, any version) | needs a mediapipe version that still ships `landmark_pb2` (≤ 0.10.14 era); otherwise export as `target="tasks"` |
| Raw arrays `(K, 3)` / `(T, K, 3)` | `from_array` | yes |

Handedness, visibility/presence, blendshapes, transformation matrices and world-landmark twins are preserved in `lms.extras` and survive the round trip.

## Correctness notes

- **Aspect ratio**: image-space sizes/distances are computed in pixels after rescaling by `(width, height)`; z follows MediaPipe's convention (scaled like x).
- **Image space cannot give physical size**: use the world twin, `lms.extras["world"]`, for meters.
- **Selfie flip**: MediaPipe assigns handedness assuming a mirrored input; if your frames were not flipped, labels are reversed at the source. Documented on `mirror()`.
- **Face regions**: seeds come from MediaPipe's own connection sets; the remaining mesh vertices are assigned to the nearest canonical region over the tessellation and flagged via `names.face.is_derived(i)`.
- **Face mirroring**: full per-vertex left/right re-indexing of the 468-point mesh ships in a later version; v0.1 swaps the iris blocks and warns.

## License

MIT. Not affiliated with Google; MediaPipe and the models remain entirely Google's work.
