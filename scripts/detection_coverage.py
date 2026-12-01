"""Before building the two-branch model: does the detector see the right object in the right class?

For each driving class (c0-c9), the share of images with at least one box of each object
(phone, cup, hand, face) above a confidence threshold. Train and validation drivers only:
looking at the test drivers to design step 2 would be selection on the test set.

Usage:
    python scripts/detection_coverage.py                 # threshold 0.25
    python scripts/detection_coverage.py --conf 0.5

Reads the cache written by scripts/cache_detections.py.
"""
from __future__ import annotations

import argparse

import pandas as pd

from dms.data.splits import load_driver_list, load_splits

OBJECTS = ["phone", "cup", "hand", "face"]


def coverage(images: pd.DataFrame, det: pd.DataFrame, conf: float) -> pd.DataFrame:
    """Rows: driving class. Columns: object. Value: % of images with >= 1 box of that object.

    images: one row per image (img, classname), test drivers already removed.
    det:    the detection cache, one row per box.
    """
    # Denominator: ALL images per class, with or without a box. It is also the base table,
    # so a class with no box of some object shows 0% instead of disappearing.
    table = images.groupby("classname")["img"].nunique().rename("total").to_frame()

    # Boxes of the images we keep (inner: drops the test drivers), above the threshold
    boxes = pd.merge(images[["img", "classname"]], det, on="img", how="inner")
    boxes = boxes[boxes["conf"] >= conf]

    for obj in OBJECTS:
        # DISTINCT images with >= 1 box of this object: two hands in one image count once
        n = boxes[boxes["cls"] == obj].groupby("classname")["img"].nunique()
        table[obj] = 100 * n.reindex(table.index, fill_value=0) / table["total"]
    return table

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/raw/driver_imgs_list.csv")
    parser.add_argument("--splits", default="splits.json")
    parser.add_argument("--det", default="data/detections/yolo11n_batch2_s0.csv")
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    df = load_driver_list(args.csv)
    splits = load_splits(args.splits)
    df = df[~df["subject"].isin(splits["test"])]  # train + val drivers only

    det = pd.read_csv(args.det)
    # An incomplete cache would deflate every percentage silently (the denominator counts
    # images never processed). The cache has a row even for images with no box: check it.
    missing = ~df["img"].isin(det["img"])
    if missing.any():
        raise SystemExit(f"{missing.sum()} of {len(df)} images are not in {args.det}: "
                         "incomplete cache? Re-run scripts/cache_detections.py")

    table = coverage(df, det, args.conf)
    print(f"% of images with >= 1 box, conf >= {args.conf}, train + val drivers "
          "(total = images per class)")
    print(table.round(1).to_string())


if __name__ == "__main__":
    main()
