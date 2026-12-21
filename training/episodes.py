"""Synthetic few-shot episodes: "here is the object on one drone frame, find it on another"."""

from __future__ import annotations

import pickle
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

SIZE = 640  # crop of a frame upscaled like at inference (1024 px wide -> 1280)
UPSCALE = 1.25


def _decode(data: bytes, flag: int) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(data, np.uint8), flag)


def _warp(image: np.ndarray, mask: np.ndarray, side: float, rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
    """Random rotation, foreshortening and scale; returns a tight crop."""
    h, w = image.shape[:2]
    angle, scale = rng.uniform(0, 2 * np.pi), side / max(h, w)
    squeeze = np.diag([1.0, rng.uniform(0.55, 1.0)])  # oblique view flattens one axis
    turn = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    tilt = rng.uniform(0, np.pi)
    linear = turn(tilt) @ squeeze @ turn(-tilt) @ turn(angle) * scale
    corners = linear @ np.array([[0, w, w, 0], [0, 0, h, h]], float)
    low, high = corners.min(1), corners.max(1)
    size = np.maximum(np.ceil(high - low).astype(int) + 2, 4)
    matrix = np.hstack([linear, (1 - low)[:, None]])
    if scale < 0.5:  # pre-shrink: warpAffine does not anti-alias
        factor = max(scale * 1.5, 4 / min(h, w))
        image = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, image.shape[1::-1], interpolation=cv2.INTER_AREA)
        matrix[:, :2] = matrix[:, :2] @ np.diag([w / image.shape[1], h / image.shape[0]])
    target = tuple(int(v) for v in size)
    image, mask = cv2.warpAffine(image, matrix, target), cv2.warpAffine(mask, matrix, target)
    ys, xs = np.where(mask > 100)
    if len(xs) < 9:
        return image, mask
    window = np.s_[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    return image[window], mask[window]


def _light(image: np.ndarray, rng: random.Random, strength: float) -> np.ndarray:
    gain = rng.uniform(1 - 0.5 * strength, 1 + 0.15 * strength)
    tint = np.array([rng.uniform(1 - 0.2 * strength, 1 + 0.2 * strength) for _ in range(3)])
    return np.clip(image.astype(np.float32) * gain * tint, 0, 255)


class EpisodeDataset(Dataset):
    """Each item is one object: a prompt image with its boxes, and a query image with 0-2 targets."""

    def __init__(self, cutouts: Path, backgrounds: Path, length: int, seed: int = 0) -> None:
        self.cutouts = pickle.loads(cutouts.read_bytes())
        self.backgrounds = pickle.loads(backgrounds.read_bytes())
        self.length, self.seed = length, seed

    def __len__(self) -> int:
        return self.length

    def _load(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        _, image, mask = self.cutouts[index]
        return _decode(image, cv2.IMREAD_COLOR), _decode(mask, cv2.IMREAD_GRAYSCALE)

    def _frame(self, rng: random.Random) -> np.ndarray:
        image = _decode(rng.choice(self.backgrounds), cv2.IMREAD_COLOR)
        side = int(SIZE / UPSCALE * rng.uniform(0.8, 1.2))
        side = min(side, *image.shape[:2])
        x, y = rng.randint(0, image.shape[1] - side), rng.randint(0, image.shape[0] - side)
        image = cv2.resize(image[y : y + side, x : x + side], (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
        return image[:, ::-1].copy() if rng.random() < 0.5 else image

    def _paste(self, frame: np.ndarray, item, rng: random.Random, sizes, strength: float, used: list) -> list[float] | None:
        side = UPSCALE * float(np.exp(rng.uniform(np.log(sizes[0]), np.log(sizes[1]))))
        image, mask = _warp(*item, side, rng)
        h, w = image.shape[:2]
        for _ in range(8):
            x, y = rng.randint(0, SIZE - w), rng.randint(0, SIZE - h)
            box = [x, y, x + w, y + h]
            if all(box[2] < u[0] or u[2] < box[0] or box[3] < u[1] or u[3] < box[1] for u in used):
                break
        else:
            return None
        alpha = cv2.GaussianBlur(mask, (3, 3), 0).astype(np.float32)[..., None] / 255
        region = frame[y : y + h, x : x + w]
        region[:] = (_light(image, rng, strength) * alpha + region * (1 - alpha)).astype(np.uint8)
        used.append(box)
        return box

    @staticmethod
    def _camera(frame: np.ndarray, rng: random.Random) -> np.ndarray:
        """Blur, exposure and compression applied to object and background together."""
        if rng.random() < 0.5:
            frame = cv2.GaussianBlur(frame, (0, 0), rng.uniform(0.4, 1.4))
        frame = _light(frame, rng, 0.6).astype(np.uint8)
        quality = rng.randint(35, 90)
        return _decode(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes(), cv2.IMREAD_COLOR)

    def __getitem__(self, index: int):
        rng = random.Random(self.seed * 1_000_003 + index)
        target = self._load(rng.randrange(len(self.cutouts)))
        prompt, prompt_boxes = self._frame(rng), []
        for _ in range(3):  # same recipe as YOLOEDetector.set_target
            self._paste(prompt, target, rng, (20, 70), 0.5, prompt_boxes)
        query, used, boxes = self._frame(rng), [], []
        for _ in range(rng.choice((0, 1, 1, 1, 2))):
            box = self._paste(query, target, rng, (10, 100), 1.0, used)
            if box:
                boxes.append(box)
        for _ in range(rng.randint(0, 3)):  # unrelated objects are background for this prompt
            self._paste(query, self._load(rng.randrange(len(self.cutouts))), rng, (10, 100), 1.0, used)
        to_tensor = lambda im: torch.from_numpy(im[..., ::-1].transpose(2, 0, 1).copy())
        return (
            to_tensor(self._camera(query, rng)), torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            to_tensor(prompt), torch.tensor(prompt_boxes, dtype=torch.float32).reshape(-1, 4),
        )


def collate(batch):
    """Object i of the batch is class i, so the other prompts act as negatives for every image."""
    query, boxes, prompt, prompt_boxes = zip(*batch)
    stride = 8
    masks = torch.zeros(len(batch), 1, SIZE // stride, SIZE // stride)
    for i, item in enumerate(prompt_boxes):
        for x1, y1, x2, y2 in (item / stride).round().int().tolist():
            masks[i, 0, y1 : max(y2, y1 + 1), x1 : max(x2, x1 + 1)] = 1
    index = torch.cat([torch.full((len(b),), float(i)) for i, b in enumerate(boxes)])
    flat = torch.cat(boxes) / SIZE
    xywh = torch.cat([(flat[:, :2] + flat[:, 2:]) / 2, flat[:, 2:] - flat[:, :2]], 1)
    return {
        "query": torch.stack(query), "prompt": torch.stack(prompt), "masks": masks,
        "batch_idx": index, "cls": index[:, None].clone(), "bboxes": xywh,
    }
