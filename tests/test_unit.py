"""Unit tier: runs without mediapipe installed. MediaPipe objects are
simulated with structurally identical stand-ins (duck typing is the ingest
contract, so this is a legitimate test of it)."""
import dataclasses

import numpy as np
import pytest

import mediapipe_utils as mpu
from mediapipe_utils.names import face as face_names


# ---------------------------------------------------------------- stand-ins
@dataclasses.dataclass
class TasksPoint:  # mirrors mediapipe.tasks NormalizedLandmark
    x: float
    y: float
    z: float = 0.0
    visibility: float = None
    presence: float = None


class LegacyPoint:  # mirrors a protobuf NormalizedLandmark (not a dataclass)
    def __init__(self, x, y, z=0.0, visibility=None):
        self.x, self.y, self.z = x, y, z
        if visibility is not None:
            self.visibility = visibility


class NormalizedLandmarkList:  # mirrors the legacy protobuf container
    def __init__(self, pts):
        self.landmark = pts


def rand_points(n, cls=TasksPoint, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.random((n, 3)).astype(np.float32)
    return [cls(float(x), float(y), float(z)) for x, y, z in a]


def hand_lms(seed=0, image_size=None):
    return mpu.from_mediapipe(rand_points(21, seed=seed), image_size=image_size)[0]


# --------------------------------------------------------------------- core
def test_shapes_and_model_inference():
    lm = mpu.from_array(np.zeros((21, 3)))
    assert lm.model == mpu.Model.HAND and not lm.is_sequence
    seq = mpu.from_array(np.zeros((7, 478, 3)))
    assert seq.model == mpu.Model.FACE and seq.n_frames == 7
    with pytest.raises(ValueError):
        mpu.from_array(np.zeros((10, 3)))  # ambiguous count
    with pytest.raises(ValueError):
        mpu.Landmarks(np.zeros((21, 3)), "pose")  # count/model mismatch


# ------------------------------------------------------------------- naming
def test_hand_pose_names_match_mediapipe_order():
    assert mpu.name_of("hand", 0) == "wrist"
    assert mpu.name_of("hand", 8) == "index_finger_tip"
    assert mpu.index_of("hand", "Index Finger Tip") == 8  # case/space tolerant
    assert mpu.name_of("pose", 15) == "left_wrist"
    assert mpu.index_of("pose", "right_shoulder") == 12


def test_face_map_complete_and_canonical():
    for i in range(478):
        assert isinstance(mpu.name_of("face", i), str)
    # named points sit inside their own region
    assert face_names.region_of(1) == "nose"
    assert face_names.region_of(61) == "lips"
    assert face_names.region_of(33) == "right_eye"
    assert face_names.region_of(473) == "left_iris"
    assert mpu.name_of("face", 1) == "nose_tip"
    assert mpu.index_of("face", "chin") == 152
    # canonical seeds are not flagged derived
    assert not face_names.is_derived(61)


def test_groups():
    assert mpu.indices_of("hand", "thumb") == (1, 2, 3, 4)
    assert set(mpu.indices_of("face", "lips")) >= {61, 291, 13, 14}
    assert "left_arm" in mpu.groups("pose")


# ----------------------------------------------------------- ingest / export
def test_ingest_tasks_and_legacy_and_roundtrip_values():
    for cls in (TasksPoint, LegacyPoint):
        pts = rand_points(21, cls)
        lm = mpu.from_mediapipe(pts if cls is TasksPoint else NormalizedLandmarkList(pts))[0]
        expected = mpu.Source.TASKS if cls is TasksPoint else mpu.Source.LEGACY
        assert lm.source == expected
        back = mpu.to_mediapipe(lm, target="tasks")
        orig = np.array([[p.x, p.y, p.z] for p in pts], dtype=np.float32)
        got = np.array([[p.x, p.y, p.z] for p in back], dtype=np.float32)
        np.testing.assert_allclose(got, orig, rtol=0, atol=1e-6)


def test_ingest_tasks_result_object_with_extras():
    class HandLandmarkerResult:
        pass

    @dataclasses.dataclass
    class Category:
        category_name: str
        score: float

    r = HandLandmarkerResult()
    r.hand_landmarks = [rand_points(21, seed=1), rand_points(21, seed=2)]
    r.hand_world_landmarks = [rand_points(21, seed=3), rand_points(21, seed=4)]
    r.handedness = [[Category("Left", 0.98)], [Category("Right", 0.91)]]
    out = mpu.from_mediapipe(r, image_size=(640, 480))
    assert len(out) == 2
    assert out[0].extras["handedness"]["label"] == "Left"
    assert out[0].extras["world"].space == mpu.Space.WORLD
    assert out[0].image_size == (640, 480)


def test_to_dataframe_long_format():
    lm = hand_lms()
    df = mpu.to_dataframe(lm)
    assert list(df.columns) == ["type", "landmark_index", "name", "x", "y", "z"]
    assert len(df) == 21 and df["name"].iloc[8] == "index_finger_tip"
    seq = mpu.from_array(np.random.rand(3, 33, 3), model="pose")
    df2 = mpu.to_dataframe(seq)
    assert df2["frame"].max() == 2 and len(df2) == 99


# --------------------------------------------------------------------- edit
def test_get_set_nudge_replace_and_sugar():
    lm = hand_lms()
    mpu.set(lm, "index_finger_tip", (0.5, 0.4, 0.1))
    np.testing.assert_allclose(lm["index_finger_tip"], [0.5, 0.4, 0.1], atol=1e-6)
    mpu.nudge(lm, 8, (0.1, 0.0, 0.0))
    assert abs(lm[8][0] - 0.6) < 1e-6

    # the EMPATH graft: hand points onto pose points, one call
    pose = mpu.from_array(np.zeros((33, 3)), model="pose")
    hand = hand_lms(seed=5)
    mpu.replace(pose, ["left_wrist", 17, 19, 21], hand,
                ["wrist", "pinky_mcp", "index_finger_mcp", "middle_finger_mcp"])
    np.testing.assert_allclose(pose["left_wrist"], hand["wrist"], atol=1e-6)
    np.testing.assert_allclose(pose[19], hand["index_finger_mcp"], atol=1e-6)


def test_edits_broadcast_over_time():
    seq = mpu.from_array(np.zeros((5, 21, 3)), model="hand")
    mpu.set(seq, "wrist", (0.5, 0.5, 0.0))
    assert (seq.data[:, 0, 0] == np.float32(0.5)).all()


# ----------------------------------------------------------------- geometry
def test_aspect_ratio_correction_changes_the_answer():
    lm = mpu.from_array(np.zeros((21, 3)), model="hand")
    lm.data[0] = (0.1, 0.1, 0.0)
    lm.data[12] = (0.1, 0.6, 0.0)  # purely vertical gap of 0.5 normalized
    d_wide = mpu.distance(lm, 0, 12, image_size=(1920, 1080))
    d_square = mpu.distance(lm, 0, 12, image_size=(1000, 1000))
    assert abs(d_wide - 0.5 * 1080) < 1e-3
    assert abs(d_square - 0.5 * 1000) < 1e-3
    # naive normalized math would call both 0.5; pixels differ, as they must
    assert d_wide != d_square


def test_space_guards():
    lm = hand_lms()  # no image_size anywhere
    with pytest.raises(mpu.SpaceError):
        mpu.distance(lm, 0, 12)
    with pytest.raises(mpu.SpaceError):
        mpu.hand_size(lm, image_size=(640, 480), unit="m")
    world = mpu.Landmarks(np.random.rand(21, 3), "hand", space="world")
    assert float(mpu.hand_size(world, unit="m")) > 0  # meters fine in WORLD


def test_angle_and_named_measures():
    lm = mpu.from_array(np.zeros((21, 3)), model="hand", image_size=(100, 100))
    lm.data[5] = (0.0, 0.0, 0.0)
    lm.data[6] = (0.1, 0.0, 0.0)
    lm.data[7] = (0.1, 0.1, 0.0)
    assert abs(float(mpu.angle(lm, 5, 6, 7)) - 90.0) < 1e-3
    fl = mpu.finger_lengths(hand_lms(image_size=(640, 480)))
    assert set(fl) == {"thumb", "index_finger", "middle_finger", "ring_finger", "pinky"}


def test_face_measure():
    face = mpu.from_array(np.random.rand(478, 3), model="face", image_size=(640, 480))
    assert float(mpu.interocular_distance(face)) > 0


# --------------------------------------------------------------- transforms
def test_mirror_involution_and_handedness():
    lm = hand_lms()
    lm.extras["handedness"] = {"label": "Left", "score": 0.99}
    m = mpu.mirror(lm)
    assert m.extras["handedness"]["label"] == "Right"
    assert lm.extras["handedness"]["label"] == "Left"  # original untouched
    mm = mpu.mirror(m)
    np.testing.assert_allclose(mm.data, lm.data, atol=1e-6)
    assert mm.extras["handedness"]["label"] == "Left"


def test_mirror_pose_swaps_identities():
    pose = mpu.from_array(np.random.rand(33, 3), model="pose")
    left_wrist = pose["left_wrist"].copy()
    m = mpu.mirror(pose)
    np.testing.assert_allclose(m["right_wrist"][1:], left_wrist[1:], atol=1e-6)
    assert abs(m["right_wrist"][0] - (1 - left_wrist[0])) < 1e-6


def test_mirror_face_warns():
    face = mpu.from_array(np.random.rand(478, 3), model="face")
    with pytest.warns(UserWarning):
        mpu.mirror(face)


def test_translate():
    lm = hand_lms()
    before = lm.data.copy()
    t = mpu.translate(lm, (0.1, -0.2, 0.0))
    np.testing.assert_allclose(t.data, before + np.array([0.1, -0.2, 0.0], np.float32), atol=1e-6)
