"""Tests for DriverDataset with the metadata vector (day 9, step C).

Tiny fake images written to tmp_path: no State Farm data needed.
"""
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from dms.data.dataset import DriverDataset
from dms.data.meta import N_FEATURES


@pytest.fixture
def tiny(tmp_path):
    """Two 8x8 images in c1/ and c6/, and their dataframe."""
    for cls, name in [("c1", "img_a.jpg"), ("c6", "img_b.jpg")]:
        (tmp_path / cls).mkdir()
        Image.new("RGB", (8, 8)).save(tmp_path / cls / name)
    df = pd.DataFrame({"subject": ["p001", "p001"], "classname": ["c1", "c6"],
                       "img": ["img_a.jpg", "img_b.jpg"]})
    return df, tmp_path


def test_without_meta_unchanged(tiny):
    # Without meta the item is (image, label), exactly as before: the baseline is untouched
    df, root = tiny
    item = DriverDataset(df, root)[0]
    assert isinstance(item, tuple) and len(item) == 2
    image, label = item
    assert isinstance(image, Image.Image)  # an image, not an (image, vector) pair
    assert label == 1  # c1


def test_with_meta_returns_image_and_vector(tiny):
    # A DIFFERENT vector per image (all 1s, all 2s): an implementation that returns the
    # same vector for every image, or swaps them, fails
    df, root = tiny
    meta = {
        "img_a.jpg": np.ones(N_FEATURES, dtype=np.float32),
        "img_b.jpg": np.full(N_FEATURES, 2, dtype=np.float32),
    }
    dataset = DriverDataset(df, root, meta=meta)
    for idx, expected_label, value in [(0, 1, 1.0), (1, 6, 2.0)]:  # img_a in c1, img_b in c6
        (image, vec), label = dataset[idx]
        assert isinstance(image, Image.Image)
        assert isinstance(vec, torch.Tensor)
        assert vec.shape == (N_FEATURES,)
        assert vec.dtype == torch.float32
        assert label == expected_label
        assert vec.tolist() == [value] * N_FEATURES


def test_missing_image_in_meta_raises(tiny):
    # An image missing from meta must be an error, never a silent all-zero vector
    df, root = tiny
    dataset = DriverDataset(df, root, meta={"img_a.jpg": np.ones(N_FEATURES, np.float32)})
    dataset[0]  # present: fine
    with pytest.raises(KeyError, match="img_b.jpg"):  # the message names the image
        dataset[1]


def test_flip_with_meta_refused(tiny):
    # The flip would mirror the image but not the vector: refused at construction
    df, root = tiny
    meta = {"img_a.jpg": np.ones(N_FEATURES, np.float32),
            "img_b.jpg": np.ones(N_FEATURES, np.float32)}
    with pytest.raises(ValueError, match="hflip"):
        DriverDataset(df, root, hflip=True, meta=meta)
