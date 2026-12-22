"""Batch mode: find the support object in every video of a dataset and write a submission JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.pipeline.config import PipelineConfig
from src.pipeline.extract import FeatureExtractor, VideoFeatures
from src.pipeline.tracker import track_video


def to_segments(result: dict[int, tuple[np.ndarray, float]]) -> list[dict]:
    """Group consecutive frames, the format expected by the challenge."""
    segments: list[dict] = []
    previous = None
    for frame in sorted(result):
        box, score = result[frame]
        x1, y1, x2, y2 = np.rint(box).astype(int).tolist()
        if previous is None or frame != previous + 1:
            segments.append({"bboxes": []})
        segments[-1]["bboxes"].append(
            {"frame": frame, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "score": round(score, 4)}
        )
        previous = frame
    return segments


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/public_test"))
    parser.add_argument("--output", type=Path, default=Path("result/submission.json"))
    parser.add_argument("--features", type=Path, help="Feature cache (default: preprocessed_data/<dataset name>); use a new folder for new weights")
    parser.add_argument("--samples", nargs="*", help="Only these sample ids")
    parser.add_argument("--max-frames", type=int, default=0, help="Smoke test: stop early (not cached)")
    parser.add_argument("--yoloe-weights", default=PipelineConfig.yoloe_weights)
    parser.add_argument("--detect-every", type=int, default=PipelineConfig.detect_every, help="Detector interval in frames; use a new --features folder when changing it")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    config = PipelineConfig(device=args.device, yoloe_weights=args.yoloe_weights, detect_every=args.detect_every)
    cache = args.features or Path("preprocessed_data") / args.dataset.name
    samples = sorted(p for p in (args.dataset / "samples").iterdir() if (p / "drone_video.mp4").exists())
    if args.samples:
        samples = [p for p in samples if p.name in args.samples]
    if not samples:
        raise SystemExit(f"No sample found in {args.dataset / 'samples'}")

    extractor, submission, failed = None, [], []
    for sample in samples:
        path = cache / f"{sample.name}.npz"
        try:
            if path.exists() and not args.max_frames:
                features = VideoFeatures.load(path)
            else:
                extractor = extractor or FeatureExtractor(config)
                features = extractor(sample, args.max_frames)
                if not args.max_frames:
                    features.save(path)
            result = track_video(features, config)
        except RuntimeError as error:  # unreadable video or support set: report, keep going
            print(f"[predict] FAILED {sample.name}: {error}")
            failed.append(sample.name)
            result, features = {}, None
        total = len(features.motion) if features else 0
        print(f"[predict] {sample.name}: target visible in {len(result)}/{total} frames")
        submission.append({"video_id": sample.name, "detections": to_segments(result)})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(submission), encoding="utf-8")
    print(f"[predict] wrote {args.output}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
