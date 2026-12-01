"""Build the detection metadata vectors once and save them (day 9, ablation step 2).

build_meta_features takes ~2 minutes on the 22,424 images: too slow to repeat at the start
of every training run. This script runs it once; training loads the file
(dms.data.meta.load_meta_features). The same file goes to Kaggle as a private dataset.

Usage:
    python scripts/save_meta.py

Writes data/detections/meta_<cache name>.npz (git-ignored: derived from State Farm).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from dms.data.meta import (CONF_MIN, FIELDS, SLOTS, build_meta_features, feature_names,
                           load_meta_features, save_meta_features)

DET = Path("data/detections/yolo11n_batch2_s0.csv")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--det", default=str(DET))
    parser.add_argument("--conf-min", type=float, default=CONF_MIN)
    parser.add_argument("--out", default=None, help="default: meta_<det name>.npz next to --det")
    args = parser.parse_args()

    det_path = Path(args.det)
    # The name says which detector produced the vectors, as for the cache
    out = Path(args.out) if args.out else det_path.with_name(f"meta_{det_path.stem}.npz")

    t0 = time.time()
    det = pd.read_csv(det_path)
    features = build_meta_features(det, conf_min=args.conf_min)
    save_meta_features(features, out, conf_min=args.conf_min, source=det_path.as_posix())
    print(f"built and saved in {time.time() - t0:.0f} s")

    # Read the file back: checks the round trip and the slot layout
    loaded = load_meta_features(out)
    X = np.stack(list(loaded.values()))
    print(f"{out}: {X.shape[0]} images x {X.shape[1]} features")

    # Share of images with each slot filled (conf > 0): phone1 ~42%, cup1 ~33%, cup2 ~3% ...
    names = feature_names()
    conf_cols = [i for i, n in enumerate(names) if n.endswith("_conf")]
    filled = {names[i].removesuffix("_conf"): round(100 * float((X[:, i] > 0).mean()), 1)
              for i in conf_cols}
    print(f"slots filled (%), {len(SLOTS)} objects x {len(FIELDS)} fields: {filled}")


if __name__ == "__main__":
    main()
