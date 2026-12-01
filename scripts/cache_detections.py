"""Run the detector once on every State Farm image and cache the boxes.

Day 9 needs the detections as classifier inputs. Running YOLO inside the DataLoader would
repeat the same work every epoch and tie the classifier to one detector; a cache decouples
them.

Usage:
    python scripts/cache_detections.py --limit 20 --out scratch/test.csv   # quick test
    python scripts/cache_detections.py                                     # all 22,424 images

Writes data/detections/<run>.csv (git-ignored, like everything under data/: derived from
State Farm). Long format, one row per box. An image with no box gets one row with an
empty `cls`, so every processed image appears at least once.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from ultralytics import YOLO

from dms.data.splits import load_driver_list

IMG_DIR = Path("data/raw/imgs/train")
# Seed 0 of the batch-2 detector: best validation mAP50 (0.840 vs 0.829 for seed 1, within
# noise) and the reference model of the day-8 ablations. Chosen without looking at the test.
WEIGHTS = Path("runs/yolo/yolo11n_batch2_s0/weights/best.pt")
# Low on purpose: filtering later is free, re-running the detector is not. Step 2 can try
# several thresholds, or feed the confidence itself to the classifier.
CONF = 0.05
OUT = Path("data/detections/yolo11n_batch2_s0.csv")
CHUNK = 256  # images per predict call (see main)
COLUMNS = ["img", "cls", "conf", "x1", "y1", "x2", "y2"]


def image_paths(df: pd.DataFrame, limit: int | None) -> list[Path]:
    """Path of each image, in the CSV order (classname/img)."""
    if limit is not None:
        df = df.head(limit)
    return [IMG_DIR / row["classname"] / row["img"] for _, row in df.iterrows()]


def to_rows(result) -> list[dict]:
    """One Ultralytics result -> one dict per box (or one empty row if there is no box)."""
    img = Path(result.path).name  # join key with driver_imgs_list.csv: unique across the dataset
    if len(result.boxes) == 0:
        return [{"img": img, "cls": None, "conf": None,
                 "x1": None, "y1": None, "x2": None, "y2": None}]

    rows = []
    for cls, conf, (x1, y1, x2, y2) in zip(
        result.boxes.cls.tolist(), result.boxes.conf.tolist(), result.boxes.xyxyn.tolist()
    ):
        rows.append({"img": img, "cls": result.names[int(cls)], "conf": round(conf, 4),
                     "x1": round(x1, 4), "y1": round(y1, 4),
                     "x2": round(x2, 4), "y2": round(y2, 4)})
    return rows


def summary(det: pd.DataFrame, n_images: int) -> None:
    """Images processed, boxes per class above a few thresholds, images with no box."""
    print(f"images: {det['img'].nunique()} / {n_images}")
    boxes = det.dropna(subset=["cls"])
    for t in (CONF, 0.25, 0.5):
        counts = boxes[boxes["conf"] >= t]["cls"].value_counts().to_dict()
        print(f"boxes with conf >= {t}: {counts}")
    print(f"images with no box: {det['cls'].isna().sum()}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/raw/driver_imgs_list.csv")
    parser.add_argument("--weights", default=str(WEIGHTS))
    parser.add_argument("--conf", type=float, default=CONF)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()

    df = load_driver_list(args.csv)
    paths = image_paths(df, args.limit)
    model = YOLO(args.weights)

    # A list source makes Ultralytics open every image up front (stream=True does not help):
    # 22k images ~ 20 GB. Chunks keep only CHUNK images in memory at a time.
    rows = []
    for start in range(0, len(paths), CHUNK):
        chunk = [str(p) for p in paths[start : start + CHUNK]]
        for result in model.predict(source=chunk, conf=args.conf, stream=True, verbose=False):
            rows.extend(to_rows(result))
        print(f"{min(start + CHUNK, len(paths))} / {len(paths)}", flush=True)

    det = pd.DataFrame(rows, columns=COLUMNS)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    det.to_csv(out, index=False)
    print(f"saved {len(det)} rows to {out}")
    summary(det, len(paths))


if __name__ == "__main__":
    main()
