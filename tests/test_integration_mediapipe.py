"""Integration tier: requires the real mediapipe package.

Validates the flagship contract: objects exported by to_mediapipe are the
real mediapipe container types and are accepted unmodified by mediapipe's
own drawing utilities.
"""
import numpy as np
import pytest

mp = pytest.importorskip("mediapipe")
import mediapipe_utils as mpu  # noqa: E402


def _tasks_available():
    try:
        from mediapipe.tasks.python.components.containers.landmark import (  # noqa: F401
            NormalizedLandmark,
        )
        return True
    except Exception:
        return False


def _legacy_available():
    try:
        from mediapipe.framework.formats import landmark_pb2  # noqa: F401
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _tasks_available(), reason="tasks containers unavailable")
def test_tasks_roundtrip_and_draw():
    from mediapipe.tasks.python.components.containers.landmark import NormalizedLandmark
    from mediapipe.tasks.python.vision import HandLandmarksConnections, drawing_utils

    rng = np.random.default_rng(7)
    pts = [NormalizedLandmark(x=float(x), y=float(y), z=float(z))
           for x, y, z in rng.random((21, 3)) * 0.8 + 0.1]

    lms = mpu.from_mediapipe(pts, image_size=(320, 240))[0]
    assert lms.source == mpu.Source.TASKS

    mpu.set(lms, "index_finger_tip", (0.5, 0.4, 0.0))
    back = mpu.to_mediapipe(lms)
    assert isinstance(back[0], NormalizedLandmark)  # real container type
    assert abs(back[8].x - 0.5) < 1e-6

    canvas = np.zeros((240, 320, 3), dtype=np.uint8)
    drawing_utils.draw_landmarks(canvas, back, HandLandmarksConnections.HAND_CONNECTIONS)
    assert canvas.any()  # something was drawn


@pytest.mark.skipif(not _tasks_available(), reason="tasks containers unavailable")
def test_real_result_object_roundtrip():
    """Build a genuine HandLandmarkerResult and run the full pipeline."""
    from mediapipe.tasks.python.components.containers.category import Category
    from mediapipe.tasks.python.components.containers.landmark import (
        Landmark,
        NormalizedLandmark,
    )
    from mediapipe.tasks.python.vision.hand_landmarker import HandLandmarkerResult

    rng = np.random.default_rng(11)
    img_pts = [NormalizedLandmark(x=float(x), y=float(y), z=float(z))
               for x, y, z in rng.random((21, 3))]
    world_pts = [Landmark(x=float(x), y=float(y), z=float(z))
                 for x, y, z in (rng.random((21, 3)) - 0.5) * 0.2]
    result = HandLandmarkerResult(
        handedness=[[Category(index=0, score=0.97, display_name="Left", category_name="Left")]],
        hand_landmarks=[img_pts],
        hand_world_landmarks=[world_pts],
    )

    hands = mpu.from_mediapipe(result, image_size=(1920, 1080))
    assert len(hands) == 1
    hand = hands[0]
    assert hand.extras["handedness"]["label"] == "Left"
    assert hand.extras["world"].space == mpu.Space.WORLD

    # metric size only from the world twin; image-space metric request raises
    with pytest.raises(mpu.SpaceError):
        mpu.hand_size(hand, unit="m")
    size_m = float(mpu.hand_size(hand.extras["world"], unit="m"))
    assert size_m > 0

    mirrored = mpu.mirror(hand)
    assert mirrored.extras["handedness"]["label"] == "Right"


@pytest.mark.skipif(not _legacy_available(),
                    reason="legacy protobuf API removed from this mediapipe version")
def test_legacy_roundtrip_and_draw():
    from mediapipe.framework.formats import landmark_pb2

    msg = landmark_pb2.NormalizedLandmarkList()
    rng = np.random.default_rng(3)
    for x, y, z in rng.random((21, 3)):
        p = msg.landmark.add()
        p.x, p.y, p.z = float(x), float(y), float(z)

    lms = mpu.from_mediapipe(msg)[0]
    assert lms.source == mpu.Source.LEGACY
    back = mpu.to_mediapipe(lms)  # defaults to legacy protobuf
    assert type(back).__name__ == "NormalizedLandmarkList"
    got = np.array([[p.x, p.y, p.z] for p in back.landmark], dtype=np.float32)
    np.testing.assert_allclose(got, lms.data, atol=1e-6)

    import mediapipe as mp
    mp.solutions.drawing_utils.draw_landmarks(
        np.zeros((240, 320, 3), np.uint8), back, mp.solutions.hands.HAND_CONNECTIONS
    )
