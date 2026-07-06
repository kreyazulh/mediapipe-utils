# mediapipe-utils 0.1.0 — Full Guide

Everything in one place: what shipped, how to test each feature, how to run it locally from scratch, and how to publish to PyPI and verify from there.

Current state of the repo you received: all code complete, 19 unit tests + 2 live-mediapipe integration tests passing (1 auto-skipped, see §4), wheel and sdist built, wheel verified in a clean numpy-only venv.

---

## 1. What shipped in 0.1.0

| Area | Functions | Notes |
|---|---|---|
| Ingest | `from_mediapipe(obj, image_size=)`, `from_array(arr, model=)` | Duck-typed; accepts Tasks results, legacy protobufs/results, plain point lists, raw `(K,3)`/`(T,K,3)` arrays. Returns one `Landmarks` per detected instance. Handedness, visibility, presence, blendshapes, transformation matrices and world-landmark twins preserved in `extras`. |
| Export | `to_mediapipe(lms, target=)`, `to_numpy`, `to_dict`, `to_dataframe` | Round-trip contract: output accepted unmodified by MediaPipe's drawing utils. `target="tasks"` (default for Tasks/array sources) or `"legacy"`. Dataframe is vectorized, long format. |
| Naming | `name_of`, `index_of`, `indices_of`, `groups` | Hand 21 + Pose 33 full names; Face: region for **every** index 0–477 + named feature points (`nose_tip`, `chin`, eye corners, mouth corners, iris centers, ...). Case/space tolerant. |
| Editing | `set`, `get`, `nudge`, `replace`, plus `lms["name"]` sugar | In-place on the numpy container; broadcasts over a leading time axis. `replace()` is the one-call hand-onto-pose graft. |
| Geometry | `distance`, `angle`, `bbox`, `centroid`, `span`, `hand_size`, `palm_width`, `finger_lengths`, `interocular_distance` | Image space requires image dimensions and corrects the aspect ratio; `unit="m"` from image space raises `SpaceError`. World space computes meters directly. |
| Transforms | `mirror`, `translate` | Mirror = geometric flip + left/right re-indexing (pose table built in, iris blocks for face) + handedness flip; exact involution. Face full-mesh re-indexing deferred (warns). |
| Viz | `annotate_indices`, `reference_chart` | Index labels on frames; charts in `docs/charts/` (hand, pose, face-by-region). |

Environment discovery worth knowing: **mediapipe ≥ ~0.10.2x removed the legacy `mp.solutions` API entirely** (no `landmark_pb2`). Ingest of legacy objects still works on any version (duck typing); *export* to legacy protobuf requires an old wheel (`pip install "mediapipe==0.10.14"`) and otherwise raises a helpful error suggesting `target="tasks"`. Also: `HolisticLandmarker` now exists in the Tasks API (0.10.33), so the 0.2 merged-view plan has an official target to align with.

---

## 2. Local setup from scratch

```bash
git clone https://github.com/kreyazulh/mediapipe-utils   # or unzip the project
cd mediapipe-utils

python3 -m venv .venv
source .venv/bin/activate                # Windows: .venv\Scripts\activate

pip install -e ".[dev]"                  # package + pytest, pandas, matplotlib, build, twine
pip install mediapipe                    # optional: enables the integration tests
```

Regenerate the data and charts (only needed if you change them):

```bash
python scripts/build_face_map.py         # writes src/mediapipe_utils/_data/face_map.json
python scripts/make_charts.py            # writes docs/charts/{hand,pose,face}.png
python scripts/make_charts.py face.npy   # face chart from a real detection (478,3) array
```

The committed face chart uses a spectral layout of the mesh topology (regions are correct, proportions are not anatomical). Before announcing the package, run one real FaceLandmarker detection on any face photo, save `lms.data` as `face.npy`, and regenerate — that chart is the SEO asset.

---

## 3. Testing each feature quickly

Full suite:

```bash
pytest -q                    # everything
pytest tests/test_unit.py -q # numpy-only tier (no mediapipe needed)
pytest tests/test_integration_mediapipe.py -q   # real mediapipe round-trip
pytest -q -k aspect          # any single feature by keyword
```

Feature-by-feature REPL checks (each maps to a named test):

```python
import numpy as np, mediapipe_utils as mpu

# naming (tests: test_hand_pose_names..., test_face_map_complete...)
mpu.name_of("face", 67)                  # region label -> 'face_oval'
mpu.name_of("face", 1)                   # 'nose_tip'
mpu.index_of("hand", "Index Finger Tip") # 8, case/space tolerant
mpu.indices_of("face", "lips")           # all lip indices

# ingest/export (test_ingest_tasks_and_legacy..., test_tasks_roundtrip_and_draw)
hand = mpu.from_array(np.random.rand(21, 3), image_size=(1920, 1080))
back = mpu.to_mediapipe(hand)            # list[NormalizedLandmark]

# editing (test_get_set_nudge_replace_and_sugar)
hand["index_finger_tip"] = (0.5, 0.4, 0.0)
pose = mpu.from_array(np.zeros((33, 3)), model="pose")
mpu.replace(pose, ["left_wrist"], hand, ["wrist"])   # the EMPATH graft

# geometry correctness (test_aspect_ratio_correction_changes_the_answer)
lm = mpu.from_array(np.zeros((21, 3)), model="hand")
lm.data[0], lm.data[12] = (0.1, 0.1, 0), (0.1, 0.6, 0)
mpu.distance(lm, 0, 12, image_size=(1920, 1080))  # 540 px
mpu.distance(lm, 0, 12, image_size=(1000, 1000))  # 500 px — naive math says both 0.5
mpu.hand_size(hand, unit="m")            # raises SpaceError, as designed

# mirror (test_mirror_involution_and_handedness)
hand.extras["handedness"] = {"label": "Left", "score": 0.99}
m = mpu.mirror(hand)                     # label flips to Right
np.allclose(mpu.mirror(m).data, hand.data)  # True, exact involution
```

End-to-end with a real detection (needs a model file and a hand photo):

```bash
# one-time: download the model (any mirror of hand_landmarker.task)
python - <<'PY'
import mediapipe as mp, cv2, numpy as np, mediapipe_utils as mpu
from mediapipe.tasks.python import vision, BaseOptions
opts = vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path="hand_landmarker.task"))
det = vision.HandLandmarker.create_from_options(opts)
img = mp.Image.create_from_file("hand.jpg")
result = det.detect(img)

hands = mpu.from_mediapipe(result, image_size=(img.width, img.height))
h = hands[0]
print(h, h.extras["handedness"])
print("size:", float(mpu.hand_size(h)), "px |",
      float(mpu.hand_size(h.extras["world"], unit="m")), "m")
mpu.set(h, "index_finger_tip", (0.5, 0.4, 0.0))

from mediapipe.tasks.python.vision import drawing_utils, HandLandmarksConnections
frame = cv2.imread("hand.jpg")
drawing_utils.draw_landmarks(frame, mpu.to_mediapipe(h), HandLandmarksConnections.HAND_CONNECTIONS)
cv2.imwrite("edited.jpg", mpu.annotate_indices(frame, h))
PY
```

---

## 4. Known limitations (documented, tested)

- Legacy protobuf **export** needs an old mediapipe (`==0.10.14`); the test self-skips on new wheels. Ingest works everywhere.
- Face mirror re-indexes iris blocks only and warns; full 468-vertex swap table is a 0.2 item (needs canonical mesh geometry).
- Face regions for non-contour vertices are nearest-canonical-region assignments (`names.face.is_derived(i)` tells you which).
- `to_mediapipe` on a sequence raises; select a frame with `lms.frame(t)` first.

---

## 5. Publishing to PyPI

### One-time setup
1. Create accounts on https://test.pypi.org and https://pypi.org, enable 2FA on both.
2. Push the repo to GitHub as `kreyazulh/mediapipe-utils` (name matches PyPI).
3. Fill in your email in `pyproject.toml` authors if you want it public.

### Dry run against TestPyPI (recommended once)
```bash
python -m build                                    # dist/*.whl + *.tar.gz
twine check dist/*                                 # metadata sanity
# create a token at test.pypi.org -> Account settings -> API tokens
twine upload --repository testpypi dist/*          # username: __token__, password: the token

# verify from TestPyPI in a clean venv (deps come from real PyPI)
python3 -m venv /tmp/tp && source /tmp/tp/bin/activate
pip install --index-url https://test.pypi.org/simple/ \
            --extra-index-url https://pypi.org/simple/ mediapipe-utils
python -c "import mediapipe_utils as mpu; print(mpu.__version__, mpu.name_of('face', 67))"
deactivate
```

### Real release — two options

**Option A, manual (fastest first time):**
```bash
python -m build && twine check dist/*
twine upload dist/*        # token from pypi.org this time
```

**Option B, trusted publishing via the included CI (recommended long-term):**
1. On pypi.org: your project -> Publishing -> add a *trusted publisher*: owner `kreyazulh`, repo `mediapipe-utils`, workflow `ci.yml`, environment `pypi`. (For a brand-new name, use "pending publisher" before the first upload.)
2. On GitHub: repo Settings -> Environments -> create `pypi`.
3. Release:
```bash
git tag v0.1.0 && git push origin v0.1.0
```
CI runs both test tiers on the matrix, builds, and publishes with no tokens stored anywhere.

### Post-publish verification
```bash
python3 -m venv /tmp/rel && source /tmp/rel/bin/activate
pip install mediapipe-utils                        # numpy-only path
python -c "import mediapipe_utils as mpu, numpy as np; \
h=mpu.from_array(np.random.rand(21,3),image_size=(640,480)); \
print(mpu.__version__, mpu.name_of('hand',8), float(mpu.hand_size(h)))"
pip install mediapipe && pytest --pyargs -q --rootdir=. tests || true   # or clone and run pytest
```
Then check the PyPI page renders the README, badges/links work, and `pip install "mediapipe-utils[all]"` resolves.

### Version bumps
Edit `version` in `pyproject.toml` and `__version__` in `src/mediapipe_utils/__init__.py`, add a CHANGELOG entry, tag `vX.Y.Z`. Claim-the-name note: the name is unclaimed as of today; publish 0.1.0 (or a stub) soon.

---

## 6. Launch checklist (after publish)

1. Regenerate the face chart from a real detection and commit it.
2. Answer the standing "what do the 468 face landmarks mean" GitHub issue and the matching StackOverflow questions with a 3-line `mpu.name_of` snippet linking the chart.
3. Add the README's before/after (the 70-line `setattr` graft vs one `replace` call) to the repo's social preview.
4. 0.2 roadmap issue: `fill_gaps` linear interpolation over sequences, full face mirror table, merged Holistic-style view aligned with the new `HolisticLandmarker`, pose-format converter.
