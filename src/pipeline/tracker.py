"""Stage 2 (CPU): link proposals into tracks and accept or reject whole tracks.

The target is (nearly) static on the ground, so its image motion is the camera motion. Boxes are
carried from frame to frame with the estimated camera transform, which makes association and gap
filling reliable for objects of a few pixels, and a track is judged on all of its evidence instead
of one frame at a time.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .config import PipelineConfig
from .extract import VideoFeatures
from .motion import warp_box


@dataclass
class Track:
    frames: list[int] = field(default_factory=list)
    boxes: list[np.ndarray] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    embeddings: list[np.ndarray] = field(default_factory=list)
    box: np.ndarray | None = None  # current box, carried by camera motion
    score: float = 0.0
    summary: tuple[float, np.ndarray] | None = None  # causal (score, signature), reset by add()

    def add(self, frame: int, box: np.ndarray, score: float, embedding: np.ndarray) -> None:
        self.frames.append(frame)
        self.boxes.append(box)
        self.scores.append(score)
        self.embeddings.append(embedding)
        self.box = box
        self.summary = None


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix of [N, 4] and [M, 4] boxes."""
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(high - low, 0, None).prod(-1)
    area_a = np.clip(a[:, 2:] - a[:, :2], 0, None).prod(-1)
    area_b = np.clip(b[:, 2:] - b[:, :2], 0, None).prod(-1)
    return inter / np.maximum(area_a[:, None] + area_b[None] - inter, 1e-6)


def _affinity(tracks: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """IoU, with a centre-distance term so tiny jittery boxes still match."""
    centre = lambda b: (b[:, :2] + b[:, 2:]) / 2
    size = lambda b: np.sqrt(np.clip(b[:, 2:] - b[:, :2], 1, None).prod(-1))
    distance = np.linalg.norm(centre(tracks)[:, None] - centre(boxes)[None], axis=-1)
    scale = np.maximum(size(tracks)[:, None], size(boxes)[None])
    ratio = np.minimum(size(tracks)[:, None], size(boxes)[None]) / scale
    near = np.clip(1 - distance / np.maximum(scale, 12), 0, None) * ratio
    return np.maximum(box_iou(tracks, boxes), 0.6 * near)


def proposal_scores(det: np.ndarray, config: PipelineConfig) -> np.ndarray:
    """Detector log-odds plus weighted support similarity, for [N, 6] proposals."""
    conf = np.clip(det[:, 4], 1e-5, 1 - 1e-5)
    return np.log(conf / (1 - conf)) + config.match_weight * det[:, 5]


def track_score(track: Track, config: PipelineConfig) -> float:
    """Mean of the better half of the evidence, with a bonus for long tracks."""
    values = np.sort(track.scores)[::-1]
    top = values[: max(config.min_hits, len(values) // 2)].mean()
    return float(top + config.length_weight * np.log(min(len(values), 50)))


def signature(track: Track) -> np.ndarray:
    """Appearance of a track, dominated by its best detections."""
    mean = np.average(track.embeddings, axis=0, weights=np.exp(np.array(track.scores) - max(track.scores)))
    return mean / np.linalg.norm(mean)


class Linker:
    """Greedy online association in camera-compensated coordinates; shared by batch and stream."""

    def __init__(self, size: tuple[int, int], config: PipelineConfig) -> None:
        self.width, self.height = size
        self.config = config
        self.active: list[Track] = []
        self.finished: list[Track] = []
        self.latest: list[tuple[Track | None, float]] = []  # last detections, best first, with their track

    def move(self, frame: int, matrix: np.ndarray) -> None:
        """Carry every active track to `frame`; close the ones that left or went stale."""
        if np.isnan(matrix).any():  # scene cut
            self.finished += self.active
            self.active = []
        kept = []
        for track in self.active:
            track.box = warp_box(matrix, track.box)
            cx, cy = (track.box[:2] + track.box[2:]) / 2
            alive = 0 <= cx < self.width and 0 <= cy < self.height
            alive = alive and frame - track.frames[-1] <= self.config.max_gap
            (kept if alive else self.finished).append(track)
        self.active = kept

    def associate(self, frame: int, det: np.ndarray, embedding: np.ndarray) -> None:
        """Attach proposals to the closest tracks, strongest proposal first."""
        self.latest = []
        if not len(det):
            return
        scores = proposal_scores(det, self.config)
        order = np.argsort(-scores)
        free = set(range(len(self.active)))
        if free:
            affinity = _affinity(np.stack([t.box for t in self.active]), det[order, :4])
        for column, i in enumerate(order):
            best = max(free, key=lambda t: affinity[t, column], default=None)
            if best is not None and affinity[best, column] >= self.config.link_threshold:
                free.discard(best)
                track = self.active[best]
            elif scores[i] >= self.config.start_score:
                track = Track()
                self.active.append(track)
            else:
                self.latest.append((None, float(scores[i])))
                continue
            self.latest.append((track, float(scores[i])))
            track.add(frame, det[i, :4].astype(float), float(scores[i]), embedding[i])



class CausalSelector:
    """Pick the target among active tracks from past frames only.

    Remembers the strongest track seen so far: later tracks must score close to it and look like
    it, which is what rejects look-alikes once the real target has been seen. The acceptance score
    follows the background: a scene full of target-like clutter needs more evidence than plain grass.
    """

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.peak = -np.inf
        self.reference: np.ndarray | None = None
        self.chosen: Track | None = None  # track reported on the previous frame
        self.level = config.clutter_level
        self.clutter: deque[float] = deque([config.clutter_level] * 50, maxlen=1000)

    def _threshold(self, linker: Linker, frame: int) -> float:
        """Acceptance score, shifted by the typical best score of everything but the target."""
        config = self.config
        if frame % config.detect_every == 0:
            others = [score for track, score in linker.latest if track is None or track is not self.chosen]
            if others:
                self.clutter.append(max(others))
                self.level = float(np.median(self.clutter))
        shift = config.clutter_weight * (self.level - config.clutter_level)
        return max(config.accept_score + shift, self.peak - config.accept_margin)

    def __call__(self, linker: Linker, frame: int) -> tuple[np.ndarray, float] | None:
        config, best, threshold = self.config, None, self._threshold(linker, frame)
        for track in linker.active:
            if len(track.frames) < config.min_hits:
                continue
            if track.summary is None:  # evidence only changes when a detection is added
                track.summary = track_score(track, config), signature(track)
            score, look = track.summary
            if score > self.peak:
                self.peak, self.reference = score, look
            score += config.self_weight * (float(look @ self.reference) - 1.0)
            if best is None or score > best[1]:
                best = (track.box, score, track)
        self.chosen = best[2] if best is not None and best[1] >= threshold else None
        if self.chosen is None:
            return None
        width, height = linker.width, linker.height
        return np.clip(best[0], 0, [width - 1, height - 1, width - 1, height - 1]), best[1]


def track_video_causal(features: VideoFeatures, config: PipelineConfig) -> dict[int, tuple[np.ndarray, float]]:
    """What stream.py would report on these features: every frame decided from the past only."""
    linker, select, result = Linker(features.size, config), CausalSelector(config), {}
    starts = np.searchsorted(features.det_frame, np.arange(len(features.motion) + 1))
    for frame, matrix in enumerate(features.motion):
        linker.move(frame, matrix)
        rows = slice(starts[frame], starts[frame + 1])
        linker.associate(frame, features.det[rows], features.embedding[rows])
        target = select(linker, frame)
        if target is not None:
            result[frame] = target
    return result


def link(features: VideoFeatures, config: PipelineConfig) -> list[Track]:
    """Run the linker over a whole video."""
    linker = Linker(features.size, config)
    starts = np.searchsorted(features.det_frame, np.arange(len(features.motion) + 1))
    for frame, matrix in enumerate(features.motion):
        linker.move(frame, matrix)
        rows = slice(starts[frame], starts[frame + 1])
        linker.associate(frame, features.det[rows], features.embedding[rows])
    return linker.finished + linker.active


def rate(tracks: list[Track], config: PipelineConfig) -> list[Track]:
    """Score tracks, using the best one of the video as an extra in-domain reference."""
    tracks = [t for t in tracks if len(t.frames) >= config.min_hits]
    if not tracks:
        return []
    for track in tracks:
        track.score = track_score(track, config)
    best = max(tracks, key=lambda t: t.score)

    reference = signature(best)
    for track in tracks:
        track.score += config.self_weight * (float(signature(track) @ reference) - 1.0)
    return tracks


def render(track: Track, features: VideoFeatures, config: PipelineConfig) -> dict[int, np.ndarray]:
    """One box per frame: detections blended along the camera motion."""
    first, last = track.frames[0], track.frames[-1]
    end = min(len(features.motion) - 1, last + config.extend)
    start = max(0, first - config.extend)
    observed = dict(zip(track.frames, track.boxes))
    weight = dict(zip(track.frames, track.scores))

    def sweep(order: range, step: int) -> dict[int, tuple[np.ndarray, float]]:
        state, mass, output = None, 0.0, {}
        for frame in order:
            if state is not None:
                matrix = features.motion[frame] if step > 0 else features.motion[frame + 1]
                if np.isnan(matrix).any():
                    break
                state = warp_box(matrix if step > 0 else np.linalg.inv(matrix), state)
                mass *= config.smoothing
            if frame in observed:
                w = float(np.exp(np.clip(weight[frame] - track_best, -3, 0)))
                state = observed[frame] if state is None else (state * mass + observed[frame] * w) / (mass + w)
                mass += w
            if state is not None:
                output[frame] = (state.copy(), mass)
        return output

    track_best = max(track.scores)
    forward = sweep(range(first, end + 1), 1)
    backward = sweep(range(last, start - 1, -1), -1)
    width, height = features.size
    boxes = {}
    for frame in sorted(set(forward) | set(backward)):
        parts = [p[frame] for p in (forward, backward) if frame in p]
        box = sum(b * m for b, m in parts) / sum(m for _, m in parts)
        box = np.clip(box, 0, [width - 1, height - 1, width - 1, height - 1])
        if box[2] - box[0] >= 2 and box[3] - box[1] >= 2:
            boxes[frame] = box
    return boxes


def track_video(features: VideoFeatures, config: PipelineConfig) -> dict[int, tuple[np.ndarray, float]]:
    """Return {frame: (box, track score)}, at most one box per frame."""
    tracks = rate(link(features, config), config)
    if not tracks:
        return {}
    threshold = max(config.accept_score, max(t.score for t in tracks) - config.accept_margin)
    result: dict[int, tuple[np.ndarray, float]] = {}
    for track in sorted((t for t in tracks if t.score >= threshold), key=lambda t: t.score):
        for frame, box in render(track, features, config).items():
            result[frame] = (box, track.score)  # better tracks are written last and win
    return result
