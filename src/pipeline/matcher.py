"""MobileCLIP2 image matcher: how much does a proposal look like the support object?"""

from __future__ import annotations

import random

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .config import PipelineConfig
from .support import Cutout, paste


def square_crop(frame: np.ndarray, box: np.ndarray | tuple, size: int, pad: float = 0.15) -> np.ndarray:
    """Aspect-preserving square crop with context, resized to `size`."""
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    side = max(x2 - x1, y2 - y1, 8.0) * (1 + 2 * pad)
    scale = size / side
    matrix = np.float32(
        [[scale, 0, size / 2 - (x1 + x2) / 2 * scale], [0, scale, size / 2 - (y1 + y2) / 2 * scale]]
    )
    interpolation = cv2.INTER_AREA if side > size else cv2.INTER_LINEAR
    return cv2.warpAffine(frame, matrix, (size, size), flags=interpolation, borderValue=(114, 114, 114))


class MobileCLIP2Matcher:
    """Cosine similarity against support views rendered at drone scale."""

    INPUT_SIZE = 256

    def __init__(self, config: PipelineConfig, batch: int = 32) -> None:
        """`batch`: crops per GPU call; short calls are padded, so match it to the usual number of crops."""
        import open_clip
        from timm.utils.model import reparameterize_model

        self.config, self.batch = config, batch
        self.dtype = torch.float32 if config.device == "cpu" else torch.float16
        model = open_clip.create_model_and_transforms("MobileCLIP2-S0", pretrained=config.clip_weights)[0]
        self.encoder = reparameterize_model(model.visual.eval()).to(config.device, self.dtype).eval()
        self.support: np.ndarray | None = None

    @torch.inference_mode()
    def encode(self, crops: list[np.ndarray]) -> np.ndarray:
        """L2-normalised embeddings.

        Batches are padded to a constant size: ultralytics turns on `cudnn.benchmark`, which
        re-tunes every convolution (~4 s) each time a new batch size shows up.
        """
        outputs = []
        for start in range(0, len(crops), self.batch):
            chunk = np.stack(crops[start : start + self.batch])
            batch = np.zeros((self.batch, *chunk.shape[1:]), np.uint8)
            batch[: len(chunk)] = chunk
            tensor = torch.from_numpy(batch).to(self.config.device)[..., [2, 1, 0]].permute(0, 3, 1, 2)
            features = self.encoder(tensor.to(self.dtype) / 255.0)[: len(chunk)]
            outputs.append(F.normalize(features.float(), dim=-1).cpu())
        return torch.cat(outputs).numpy()

    def set_target(self, cutouts: list[Cutout], backgrounds: list[np.ndarray]) -> None:
        """Encode each cutout at 4 rotations and 2 sizes, pasted on frames of the video."""
        rng, crops = random.Random(self.config.seed + 1), []
        for cutout in cutouts:
            for turns in range(4):
                for size in (35, 80):
                    frame = rng.choice(backgrounds).copy()
                    crops.append(square_crop(frame, paste(frame, cutout, size, rng, turns), self.INPUT_SIZE))
        self.support = self.encode(crops)

    def describe(self, frames: list[np.ndarray], detections: list[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray]]:
        """Per frame: (mean of the 4 best support similarities [N], embeddings [N, D])."""
        crops = [square_crop(f, box, self.INPUT_SIZE) for f, boxes in zip(frames, detections) for box in boxes]
        dim = self.support.shape[1]
        embeddings = self.encode(crops) if crops else np.zeros((0, dim), np.float32)
        scores = np.sort(embeddings @ self.support.T, axis=1)[:, -4:].mean(1)
        cuts = np.cumsum([len(d) for d in detections])[:-1]
        return list(zip(np.split(scores, cuts), np.split(embeddings, cuts)))
