"""Real-time mode: follow the support object in a video file, webcam index or RTSP/HTTP stream."""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from src.pipeline.config import PipelineConfig
from src.pipeline.stream import StreamTracker


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Video path, camera index or stream URL")
    parser.add_argument("--support", type=Path, required=True, help="Folder with photos of the target")
    parser.add_argument("--output", type=Path, help="Write an annotated MP4")
    parser.add_argument("--json", type=Path, help="Write one box per frame")
    parser.add_argument("--show", action="store_true", help="Open a window (q to quit)")
    parser.add_argument("--start", type=int, default=0, help="First frame (files only)")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    capture = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if args.start:
        capture.set(cv2.CAP_PROP_POS_FRAMES, args.start)
    ok, image = capture.read()
    if not ok:
        raise SystemExit(f"Cannot read {args.source}")
    tracker = StreamTracker(PipelineConfig.realtime(device=args.device), args.support, image)

    writer, boxes, hits, count, total = None, [], 0, 0, 0.0
    spent: deque[float] = deque(maxlen=10_000)  # bounded: a live stream may run for days
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fps = capture.get(cv2.CAP_PROP_FPS) or 25
        writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, image.shape[1::-1])
    while ok and (not args.max_frames or count < args.max_frames):
        started = time.perf_counter()
        found = tracker.update(image)
        spent.append(time.perf_counter() - started)
        total += spent[-1]
        if found:
            box, score = found
            x1, y1, x2, y2 = np.rint(box).astype(int).tolist()
            hits += 1
            if args.json:
                boxes.append({"frame": args.start + count, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "score": round(score, 4)})
        if writer or args.show:
            canvas = image.copy()
            if found:
                cv2.rectangle(canvas, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), (0, 255, 0), 2)
                cv2.putText(canvas, f"target {score:.1f}", (x1, max(14, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
            recent = list(spent)[-50:]
            cv2.putText(canvas, f"{len(recent) / sum(recent):.0f} fps", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            if writer:
                writer.write(canvas)
            if args.show:
                cv2.imshow("few-shot drone tracker", canvas)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        count += 1
        ok, image = capture.read()
    capture.release()
    if writer:
        writer.release()
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(boxes), encoding="utf-8")
    ordered = sorted(spent)
    print(f"[stream] {count} frames, {count / total:.1f} fps, p95 latency {ordered[int(0.95 * len(ordered))] * 1000:.0f} ms, target in {hits} frames")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
