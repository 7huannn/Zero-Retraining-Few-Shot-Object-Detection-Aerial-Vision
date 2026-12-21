"""CPU-only tests of the decision logic on synthetic data (no weights needed)."""

import numpy as np
import pytest

from evaluate import score_video
from predict import to_segments
from src.pipeline.config import PipelineConfig
from src.pipeline.extract import VideoFeatures
from src.pipeline.motion import CameraMotion, warp_box
from src.pipeline.tracker import track_video, track_video_causal

CONFIG = PipelineConfig(device="cpu")
TARGET, OTHER = np.eye(8, dtype=np.float32)[0], np.eye(8, dtype=np.float32)[1]


def shift(dx: float, dy: float) -> np.ndarray:
    return np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1.0]])


def make(rows, frames=100, pan=2.0):
    """rows: (frame, box, confidence, similarity, embedding); the camera pans by `pan` px/frame."""
    motion = np.stack([shift(pan, 0)] * frames)
    rows = sorted(rows, key=lambda r: r[0])
    return VideoFeatures(
        (1024, 576), motion, np.arange(0, frames, 5), np.array([r[0] for r in rows], int),
        np.array([[*r[1], r[2], r[3]] for r in rows], float).reshape(-1, 6),
        np.array([r[4] for r in rows], np.float32).reshape(-1, 8),
    )


def target_box(frame):
    return np.array([100 + 2 * frame, 200, 130 + 2 * frame, 220], float)


def test_moving_camera_gives_one_box_per_frame_and_fills_gaps():
    rows = [(f, target_box(f), 0.6, 0.7, TARGET) for f in range(20, 80, 5) if f not in (40, 45)]
    result = track_video(make(rows), CONFIG)
    assert set(range(20, 76)) <= set(result)
    for frame in range(20, 76):
        np.testing.assert_allclose(result[frame][0], target_box(frame), atol=0.5)


def test_isolated_false_positive_is_rejected():
    assert track_video(make([(50, target_box(50), 0.9, 0.8, TARGET)]), CONFIG) == {}


def test_weaker_lookalike_does_not_steal_the_target():
    rows = [(f, target_box(f), 0.6, 0.7, TARGET) for f in range(0, 60, 5)]
    rows += [(f, target_box(f) + [300, 100, 300, 100], 0.05, 0.5, OTHER) for f in range(0, 100, 5)]
    result = track_video(make(rows), CONFIG)
    assert all(box[0] < 100 + 2 * frame + 5 for frame, (box, _) in result.items())
    assert max(result) <= 55 + CONFIG.extend


def test_realtime_mode_never_uses_future_frames():
    rows = [(f, target_box(f), 0.6, 0.8, TARGET) for f in range(20, 80, 5)]
    config = PipelineConfig.realtime(device="cpu")
    full, cut = track_video_causal(make(rows), config), track_video_causal(make(rows[:6], frames=46), config)
    assert min(full) == 25  # silent until min_hits detections agree
    assert {f: full[f][1] for f in full if f < 46} == {f: cut[f][1] for f in cut}


def test_realtime_mode_ignores_a_weaker_lookalike():
    rows = [(f, target_box(f), 0.6, 0.8, TARGET) for f in range(0, 40, 5)]
    rows += [(f, target_box(f) + [300, 100, 300, 100], 0.05, 0.6, OTHER) for f in range(0, 100, 5)]
    result = track_video_causal(make(rows), PipelineConfig.realtime(device="cpu"))
    assert result and all(box[0] < 100 + 2 * frame + 5 for frame, (box, _) in result.items())


def test_no_proposal_at_all():
    assert track_video(make([]), CONFIG) == {}


def test_scene_cut_ends_the_track():
    features = make([(f, target_box(f), 0.6, 0.7, TARGET) for f in range(0, 30, 5)])
    features.motion[27] = np.nan
    assert max(track_video(features, CONFIG)) < 27


def test_camera_motion_recovers_a_known_pan():
    texture = np.random.default_rng(0).integers(0, 255, (72, 128, 3), np.uint8)
    import cv2

    image = cv2.resize(texture, (1024, 576), interpolation=cv2.INTER_CUBIC)
    motion = CameraMotion()
    motion.update(image)
    matrix = motion.update(cv2.warpAffine(image, shift(8, -4)[:2], (1024, 576)))
    np.testing.assert_allclose(warp_box(matrix, np.array([500, 300, 520, 310.0])), [508, 296, 528, 306], atol=0.6)


def test_metric_and_segments():
    score = score_video({1: (0, 0, 10, 10), 2: (0, 0, 10, 10)}, {2: (0, 0, 10, 10), 3: (0, 0, 10, 10)}, 10)
    assert score["st_iou"] == pytest.approx(1 / 3) and score["precision"] == 0.5
    segments = to_segments({f: (np.array([0, 0, 5, 5.0]), 1.0) for f in (1, 2, 5)})
    assert [[b["frame"] for b in s["bboxes"]] for s in segments] == [[1, 2], [5]]
