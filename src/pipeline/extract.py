"""Stage 1 (GPU): per-video proposals, match scores, embeddings and camera motion."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import PipelineConfig
from .motion import CameraMotion


@dataclass
class VideoFeatures:
    """Everything the tracker needs; small enough to cache and re-track in seconds."""

    size: tuple[int, int]  # width, height
    motion: np.ndarray  # [T, 3, 3], previous frame -> frame
    detected_frames: np.ndarray  # frames on which the detector ran
    det_frame: np.ndarray  # [N] frame of each proposal
    det: np.ndarray  # [N, 6] x1, y1, x2, y2, detector confidence, support similarity
    embedding: np.ndarray  # [N, D]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial.npz")
        np.savez(
            partial, size=np.array(self.size), motion=self.motion, detected_frames=self.detected_frames,
            det_frame=self.det_frame, det=self.det, embedding=self.embedding.astype(np.float16),
        )
        partial.replace(path)  # an interrupted run never leaves a truncated cache file

    @classmethod
    def load(cls, path: Path) -> VideoFeatures:
        with np.load(path) as data:
            return cls(
                tuple(int(v) for v in data["size"]), data["motion"], data["detected_frames"],
                data["det_frame"], data["det"], data["embedding"].astype(np.float32),
            )


class FeatureExtractor:
    """Owns the models; call it once per sample directory."""

    def __init__(self, config: PipelineConfig) -> None:
        # Imported here so that tracking cached features needs neither torch nor weights.
        from .detector import YOLOEDetector
        from .matcher import MobileCLIP2Matcher
        from .support import SupportSegmenter

        self.config = config
        self.segmenter = SupportSegmenter(config.segmenter_weights)
        self.detector = YOLOEDetector(config)
        self.matcher = MobileCLIP2Matcher(config)

    def __call__(self, sample_dir: Path, max_frames: int = 0) -> VideoFeatures:
        cfg, started = self.config, time.time()
        video = str(sample_dir / "drone_video.mp4")
        cutouts = self.segmenter.load_dir(sample_dir / "object_images")
        backgrounds = self._backgrounds(video)
        self.detector.set_target(cutouts, backgrounds)
        self.matcher.set_target(cutouts, backgrounds)

        capture, motion = cv2.VideoCapture(video), CameraMotion()
        pending, matrices, frames, dets, embeddings, detected = [], [], [], [], [], []

        def flush() -> None:
            images = [image for _, image in pending]
            boxes = self.detector.detect(images)
            for (index, _), box, (score, embedding) in zip(pending, boxes, self.matcher.describe(images, boxes)):
                detected.append(index)
                frames.extend([index] * len(box))
                dets.append(np.column_stack([box, score]))
                embeddings.append(embedding)
            pending.clear()

        with ThreadPoolExecutor(1) as pool:  # camera motion runs next to the GPU work
            index = 0
            while not max_frames or index < max_frames:
                ok, image = capture.read()
                if not ok:
                    break
                matrices.append(pool.submit(motion.update, image))
                if index % cfg.detect_every == 0:
                    pending.append((index, image))
                    if len(pending) == cfg.batch_size:
                        flush()
                index += 1
                if index % 64 == 0:
                    matrices[-1].result()  # bounds the number of frames held in memory
            if pending:
                flush()
            matrices = [m.result() for m in matrices]
        capture.release()
        if not matrices:
            raise RuntimeError(f"Cannot read any frame from {video}")
        print(f"[extract] {sample_dir.name}: {len(matrices)} frames in {time.time() - started:.0f}s", flush=True)
        return VideoFeatures(
            (backgrounds[0].shape[1], backgrounds[0].shape[0]), np.stack(matrices), np.array(detected, int),
            np.array(frames, int), np.concatenate(dets), np.concatenate(embeddings),
        )

    def _backgrounds(self, video: str) -> list[np.ndarray]:
        capture = cv2.VideoCapture(video)
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        images = []
        for position in np.linspace(0.1, 0.85, self.config.num_backgrounds):
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(count * position))
            ok, image = capture.read()
            if ok:
                images.append(image)
        capture.release()
        if not images:
            raise RuntimeError(f"Cannot open video: {video}")
        return images
