"""Detection metadata as a fixed-length vector per image (day 9, ablation step 2).

The detector finds a variable number of boxes per image; a network needs a fixed number
of inputs. Each object gets a fixed number of slots, each slot holds
[conf, cx, cy, w, h] (normalised to the image, 0-1). An empty slot is all zeros: conf = 0
doubles as "absent".

Filling the slots of one object takes two steps, in this order:
    1. selection: keep the k most confident boxes (k = number of slots)
    2. ordering:  sort those k by cx, left to right
so slot 1 is "the leftmost of the boxes kept", e.g. a cup in the hand near the face lands
in slot 1 and the cup-holder cup (bottom right, x ~ 0.77) in slot 2.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SLOTS = {"phone": 1, "cup": 2, "hand": 2, "face": 1}  # the order here is the order in the vector
FIELDS = ["conf", "cx", "cy", "w", "h"]
CONF_MIN = 0.2  # fixed before training; not to be tuned on validation
N_FEATURES = sum(SLOTS.values()) * len(FIELDS)  # 30


def feature_names() -> list[str]:
    """Names in vector order, e.g. ["phone1_conf", "phone1_cx", ..., "face1_h"]."""
    names = []
    for obj, n in SLOTS.items():
        for i in range(1, n + 1):
            for f in FIELDS:
                names.append(f"{obj}{i}_{f}")
    return names


def image_features(boxes: pd.DataFrame) -> np.ndarray:
    """Vector of N_FEATURES float32 for ONE image.

    boxes: the cache rows of this image already above the threshold, columns
           cls, conf, x1, y1, x2, y2 (may be empty).
    """
    vec = np.zeros(N_FEATURES, dtype=np.float32)
    start = 0  # index where the current object's first slot begins
    for obj, k in SLOTS.items():
        kept = boxes[boxes["cls"] == obj].nlargest(k, "conf")  # 1. selection
        cx = (kept["x1"] + kept["x2"]) / 2
        kept = kept.assign(cx=cx).sort_values("cx")  # 2. ordering, left to right
        for j, b in enumerate(kept.itertuples()):
            s = start + len(FIELDS) * j
            vec[s : s + len(FIELDS)] = [
                b.conf, b.cx, (b.y1 + b.y2) / 2, b.x2 - b.x1, b.y2 - b.y1,
            ]
        start += len(FIELDS) * k  # advance even when the object has no box
    return vec


def save_meta_features(features: dict[str, np.ndarray], path: str | Path, **provenance) -> None:
    """Write {img: vector} to an .npz: imgs, X, feature_names, plus provenance
    (e.g. conf_min, source cache) so the file says how it was made.

    Images are sorted by name: the same features always give the same file.
    Strings are saved as plain unicode arrays, so loading needs no allow_pickle.
    """
    imgs = sorted(features)
    X = np.stack([features[img] for img in imgs]).astype(np.float32)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, imgs=np.array(imgs), X=X, feature_names=np.array(feature_names()),
             **{k: np.array(v) for k, v in provenance.items()})


def load_meta_features(path: str | Path) -> dict[str, np.ndarray]:
    """{img: vector} from a file written by save_meta_features (scripts/save_meta.py).

    Checks that the file was built with the current slot layout: a file saved before a
    change to SLOTS or FIELDS would silently feed the wrong numbers to the model.
    """
    with np.load(path) as npz:  # closes the file: on Windows an open file cannot be overwritten
        saved = [str(n) for n in npz["feature_names"]]
        X = npz["X"]
        imgs = [str(i) for i in npz["imgs"]]

    current = feature_names()
    if saved != current:
        first = next((i for i, (a, b) in enumerate(zip(saved, current)) if a != b),
                     min(len(saved), len(current)))
        raise ValueError(
            f"{path} was built with a different slot layout ({len(saved)} features, current "
            f"{len(current)}; first difference at index {first}). Re-run scripts/save_meta.py"
        )
    return {img: X[i] for i, img in enumerate(imgs)}


def build_meta_features(det: pd.DataFrame, conf_min: float = CONF_MIN) -> dict[str, np.ndarray]:
    """{img: vector} for EVERY image in the cache, including those with no box above
    conf_min (they get the all-zero vector).

    det: the cache from scripts/cache_detections.py (one row per box; an image with no
         box has one row with an empty cls).
    """
    # TODO: filter by conf_min, group by img, call image_features; then make sure every
    #       img of det is a key, also those whose boxes were all filtered out
    filtered = det[det["conf"] >= conf_min]
    grouped = filtered.groupby("img")
    features = {img: image_features(group) for img, group in grouped}
    # Ensure every image in the cache is a key
    for img in det["img"].unique():
        if img not in features:
            features[img] = np.zeros(N_FEATURES, dtype=np.float32)
    return features
