"""Build the README GIF: for each video, the stretch where the target is best in view."""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import load_boxes

WIDTH, HEIGHT, LENGTH, STEP = 480, 270, 100, 4  # one GIF frame per STEP video frames


def best_start(boxes: dict[int, tuple], width: int, height: int) -> int:
    """Start of the LENGTH-frame window with the most boxes well inside the image."""
    inside = np.zeros(max(boxes) + LENGTH + 1)
    for frame, (x1, y1, x2, y2) in boxes.items():
        margin = min(x1, y1, width - x2, height - y2)
        inside[frame] = np.clip(margin / 100, 0, 1) * np.sqrt((x2 - x1) * (y2 - y1))
    return int(np.convolve(inside, np.ones(LENGTH), "valid").argmax())


def draw(image: np.ndarray, support: np.ndarray, box: tuple | None) -> np.ndarray:
    scale = WIDTH / image.shape[1]
    canvas = cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    canvas[6:76, 6:76] = cv2.resize(support, (70, 70), interpolation=cv2.INTER_AREA)
    cv2.rectangle(canvas, (6, 6), (76, 76), (255, 255, 255), 1)
    if box is not None:
        x1, y1, x2, y2 = box
        radius, cx, cy = int(max(x2 - x1, y2 - y1) * 0.7) + 8, (x1 + x2) // 2, (y1 + y2) // 2
        padded = cv2.copyMakeBorder(image, radius, radius, radius, radius, cv2.BORDER_CONSTANT)
        canvas[6:96, -96:-6] = cv2.resize(padded[cy : cy + 2 * radius, cx : cx + 2 * radius], (90, 90))
        cv2.rectangle(canvas, (WIDTH - 96, 6), (WIDTH - 6, 96), (0, 255, 0), 1)
        corners = [int(v * scale) for v in box]
        cv2.rectangle(canvas, (corners[0] - 2, corners[1] - 2), (corners[2] + 2, corners[3] + 2), (0, 255, 0), 2)
    return canvas[:, :, ::-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", nargs="+")
    parser.add_argument("--dataset", type=Path, default=Path("data/public_test"))
    parser.add_argument("--submission", default="result/submission.json")
    parser.add_argument("--output", default="result/final_demo/demo_readme.gif")
    args = parser.parse_args()

    detections, frames = load_boxes(args.submission, "detections"), []
    for name in args.videos:
        sample = args.dataset / "samples" / name
        support = cv2.imread(str(min((sample / "object_images").iterdir())))
        capture = cv2.VideoCapture(str(sample / "drone_video.mp4"))
        width, height = (int(capture.get(p)) for p in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        start = best_start(detections[name], width, height)
        capture.set(cv2.CAP_PROP_POS_FRAMES, start)
        for frame in range(start, start + LENGTH):
            ok, image = capture.read()
            if ok and (frame - start) % STEP == 0:
                frames.append(draw(image, support, detections[name].get(frame)))
        capture.release()

    # MAXCOVERAGE keeps rare but vivid colours (the target, the box) that a median cut drops.
    palette = Image.fromarray(np.vstack(frames[::6])).quantize(64, method=Image.Quantize.MAXCOVERAGE)
    images = [Image.fromarray(f).quantize(palette=palette, dither=0) for f in frames]
    images[0].save(args.output, save_all=True, append_images=images[1:], duration=40 * STEP, loop=0, optimize=True)


if __name__ == "__main__":
    main()
