"""Pack COCO object cutouts and VisDrone backgrounds into a few large files (NAS friendly).

Reads straight from the zip archives, so nothing is unpacked to hundreds of thousands of small files.
"""

from __future__ import annotations

import argparse
import json
import pickle
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

SIDE = 224  # longest side of a stored cutout
_zip: zipfile.ZipFile | None = None


def _open(path: str) -> None:
    global _zip
    cv2.setNumThreads(1)
    _zip = zipfile.ZipFile(path)


def _read(name: str) -> np.ndarray | None:
    return cv2.imdecode(np.frombuffer(_zip.read(name), np.uint8), cv2.IMREAD_COLOR)


def _cutouts(task: tuple[str, list[dict]]) -> list[tuple[int, bytes, bytes]]:
    name, annotations = task
    image, output = _read(name), []
    if image is None:
        return output
    height, width = image.shape[:2]
    for ann in annotations:
        x, y, w, h = ann["bbox"]
        if x < 2 or y < 2 or x + w > width - 2 or y + h > height - 2:
            continue  # truncated by the photo border
        mask = np.zeros((height, width), np.uint8)
        cv2.fillPoly(mask, [np.round(np.reshape(p, (-1, 2))).astype(np.int32) for p in ann["segmentation"]], 255)
        window = np.s_[int(y) : int(np.ceil(y + h)), int(x) : int(np.ceil(x + w))]
        crop, alpha = image[window], mask[window]
        if (alpha > 0).mean() < 0.3:
            continue
        scale = SIDE / max(crop.shape[:2])
        if scale < 1:
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            alpha = cv2.resize(alpha, crop.shape[1::-1], interpolation=cv2.INTER_AREA)
        output.append(
            (ann["category_id"], cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes(),
             cv2.imencode(".png", alpha)[1].tobytes())
        )
    return output


def _background(name: str) -> bytes | None:
    image = _read(name)
    if image is None:
        return None
    scale = 1024 / image.shape[1]
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--coco", choices=["train2017", "val2017"], default="train2017")
    parser.add_argument("--visdrone", choices=["train", "val"], default="train")
    parser.add_argument("--limit", type=int, default=0, help="Maximum number of COCO images")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(args.raw / "annotations_trainval2017.zip") as archive:
        coco = json.loads(archive.read(f"annotations/instances_{args.coco}.json"))
    names = {i["id"]: f"{args.coco}/{i['file_name']}" for i in coco["images"]}
    grouped = defaultdict(list)
    for ann in coco["annotations"]:
        if not ann["iscrowd"] and ann["area"] >= 80 * 80:
            grouped[names[ann["image_id"]]].append({k: ann[k] for k in ("bbox", "segmentation", "category_id")})
    del coco
    tasks = sorted(grouped.items())
    if args.limit:
        tasks = tasks[: args.limit]
    items: list[tuple[int, bytes, bytes]] = []
    with ProcessPoolExecutor(args.workers, initializer=_open, initargs=(str(args.raw / f"{args.coco}.zip"),)) as pool:
        for done, result in enumerate(pool.map(_cutouts, tasks, chunksize=32), 1):
            items += result
            if done % 10000 == 0:
                print(f"[prepare] {done}/{len(tasks)} images, {len(items)} cutouts", flush=True)
    with (args.output / f"cutouts_{args.coco}.pkl").open("wb") as handle:
        pickle.dump(items, handle, protocol=5)

    archive_path = args.raw / f"VisDrone2019-DET-{args.visdrone}.zip"
    with zipfile.ZipFile(archive_path) as archive:
        images = sorted(n for n in archive.namelist() if n.endswith(".jpg"))
    with ProcessPoolExecutor(args.workers, initializer=_open, initargs=(str(archive_path),)) as pool:
        backgrounds = [b for b in pool.map(_background, images, chunksize=16) if b]
    with (args.output / f"backgrounds_{args.visdrone}.pkl").open("wb") as handle:
        pickle.dump(backgrounds, handle, protocol=5)
    print(f"[prepare] DONE {len(items)} cutouts, {len(backgrounds)} backgrounds", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
