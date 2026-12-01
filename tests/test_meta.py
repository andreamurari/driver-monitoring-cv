"""Tests for the detection metadata vector (src/dms/data/meta.py).

Each test builds a tiny fake cache by hand, so the expected vector is known exactly.
The data are chosen so that the likely wrong implementations fail: no sorting, sorting by
confidence instead of x, sorting by x before selecting.
"""
import numpy as np
import pandas as pd

import pytest

from dms.data.meta import (N_FEATURES, build_meta_features, feature_names, image_features,
                           load_meta_features, save_meta_features)

# Start index of each slot in the vector (5 numbers per slot: conf, cx, cy, w, h)
PHONE1, CUP1, CUP2, HAND1, HAND2, FACE1 = 0, 5, 10, 15, 20, 25


def boxes(*rows):
    """Fake cache rows: boxes(("hand", 0.9, x1, y1, x2, y2), ...).

    Numeric columns forced to float, as in the real cache: an empty DataFrame would
    otherwise get dtype object.
    """
    df = pd.DataFrame(rows, columns=["cls", "conf", "x1", "y1", "x2", "y2"])
    return df.astype({c: float for c in ["conf", "x1", "y1", "x2", "y2"]})


def slot(vec, start):
    return vec[start : start + 5]


def assert_slot(vec, start, expected):
    # float32: 0.3 is not exactly 0.3, compare with a tolerance
    np.testing.assert_allclose(slot(vec, start), expected, rtol=1e-6, atol=1e-6)


def assert_only_slots_filled(vec, starts):
    """Every slot not in `starts` is all zeros: catches a box written in the wrong slot."""
    for start in (PHONE1, CUP1, CUP2, HAND1, HAND2, FACE1):
        if start not in starts:
            assert np.all(slot(vec, start) == 0), f"slot starting at {start} should be empty"


def test_feature_names_match_vector_length():
    names = feature_names()
    assert len(names) == N_FEATURES
    assert len(names) == len(set(names))  # unique
    # Boundaries between objects: phone has 1 slot, cup 2, hand 2, face 1
    assert names[0] == "phone1_conf"
    assert names[4] == "phone1_h"
    assert names[CUP1] == "cup1_conf"
    assert names[CUP2] == "cup2_conf"
    assert names[HAND1] == "hand1_conf"
    assert names[HAND2] == "hand2_conf"
    assert names[FACE1] == "face1_conf"
    assert names[-1] == "face1_h"


def test_no_boxes_gives_zero_vector():
    vec = image_features(boxes())
    assert vec.shape == (N_FEATURES,)
    assert vec.dtype == np.float32
    assert np.all(vec == 0)


def test_centre_and_size_from_corners():
    vec = image_features(boxes(("phone", 0.5, 0.2, 0.4, 0.4, 0.8)))
    assert vec.dtype == np.float32
    # centre (0.3, 0.6), size 0.2 x 0.4
    assert_slot(vec, PHONE1, [0.5, 0.3, 0.6, 0.2, 0.4])
    assert_only_slots_filled(vec, {PHONE1})


def test_hands_sorted_left_to_right():
    # The RIGHT hand comes first AND is the more confident: an implementation that does
    # not sort, or sorts by confidence, puts it in slot 1 and fails.
    vec = image_features(boxes(
        ("hand", 0.9, 0.6, 0.2, 0.8, 0.4),  # right: centre x 0.7
        ("hand", 0.7, 0.1, 0.2, 0.3, 0.4),  # left:  centre x 0.2
    ))
    assert_slot(vec, HAND1, [0.7, 0.2, 0.3, 0.2, 0.2])
    assert_slot(vec, HAND2, [0.9, 0.7, 0.3, 0.2, 0.2])
    assert_only_slots_filled(vec, {HAND1, HAND2})


def test_selection_by_conf_then_order_by_x():
    # Three cups, two slots.
    # - the far-left one has the lowest confidence: "sort by x, take the first 2" keeps it
    #   and fails
    # - of the two kept, the more confident is on the RIGHT: "take the 2 most confident"
    #   without re-sorting by x puts it in slot 1 and fails
    vec = image_features(boxes(
        ("cup", 0.3, 0.0, 0.0, 0.2, 0.2),  # far left, low confidence: dropped
        ("cup", 0.9, 0.7, 0.8, 0.9, 1.0),  # right (cup-holder-like), most confident
        ("cup", 0.6, 0.3, 0.2, 0.5, 0.4),  # middle
    ))
    assert_slot(vec, CUP1, [0.6, 0.4, 0.3, 0.2, 0.2])
    assert_slot(vec, CUP2, [0.9, 0.8, 0.9, 0.2, 0.2])
    assert_only_slots_filled(vec, {CUP1, CUP2})


def test_one_box_per_object_lands_in_its_own_slot():
    # One box of each object: each goes to slot 1 of its object, nothing spills over
    vec = image_features(boxes(
        ("face", 0.8, 0.4, 0.1, 0.6, 0.3),
        ("phone", 0.5, 0.2, 0.4, 0.4, 0.8),
        ("hand", 0.9, 0.1, 0.5, 0.3, 0.7),
        ("cup", 0.7, 0.7, 0.8, 0.9, 1.0),
    ))
    assert_slot(vec, PHONE1, [0.5, 0.3, 0.6, 0.2, 0.4])
    assert_slot(vec, CUP1, [0.7, 0.8, 0.9, 0.2, 0.2])
    assert_slot(vec, HAND1, [0.9, 0.2, 0.6, 0.2, 0.2])
    assert_slot(vec, FACE1, [0.8, 0.5, 0.2, 0.2, 0.2])
    assert_only_slots_filled(vec, {PHONE1, CUP1, HAND1, FACE1})


def test_empty_image_and_filtered_image_still_present():
    det = pd.DataFrame([
        {"img": "img1.jpg", "cls": None, "conf": None, "x1": None, "y1": None, "x2": None, "y2": None},
        {"img": "img2.jpg", "cls": "phone", "conf": 0.1, "x1": 0.1, "y1": 0.1, "x2": 0.2, "y2": 0.2},
        {"img": "img3.jpg", "cls": "phone", "conf": 0.5, "x1": 0.2, "y1": 0.4, "x2": 0.4, "y2": 0.8},
    ])
    features = build_meta_features(det, conf_min=0.2)
    assert set(features) == {"img1.jpg", "img2.jpg", "img3.jpg"}
    assert np.all(features["img1.jpg"] == 0)  # no box at all
    assert np.all(features["img2.jpg"] == 0)  # only box below conf_min
    assert_slot(features["img3.jpg"], PHONE1, [0.5, 0.3, 0.6, 0.2, 0.4])  # kept


def test_save_load_round_trip(tmp_path):
    features = {
        "img_b.jpg": image_features(boxes(("phone", 0.5, 0.2, 0.4, 0.4, 0.8))),
        "img_a.jpg": np.zeros(N_FEATURES, dtype=np.float32),
    }
    path = tmp_path / "meta.npz"
    save_meta_features(features, path, conf_min=0.2, source="fake.csv")
    loaded = load_meta_features(path)
    assert set(loaded) == set(features)
    assert all(isinstance(k, str) for k in loaded)
    for img, vec in features.items():
        np.testing.assert_array_equal(loaded[img], vec)
    with np.load(path) as npz:  # provenance saved, images sorted, no pickle needed
        assert list(npz["imgs"]) == ["img_a.jpg", "img_b.jpg"]
        assert float(npz["conf_min"]) == 0.2


def test_load_refuses_a_different_slot_layout(tmp_path):
    # A file built before a change to SLOTS/FIELDS: its feature names differ
    path = tmp_path / "old.npz"
    names = feature_names()
    names[0] = "phone1_score"
    np.savez(path, imgs=np.array(["img_a.jpg"]), X=np.zeros((1, N_FEATURES), np.float32),
             feature_names=np.array(names))
    with pytest.raises(ValueError, match="different slot layout"):
        load_meta_features(path)
