"""Unit tests for training-data preparation and the cached selection dataset."""

import os
import tempfile
from pathlib import Path

import torch
from deep_nullspace.physics import DownscalingPhysics
from deep_nullspace.selection import TotalVariationSelector
from deep_nullspace.data import (
    find_bsds500_images,
    load_centre_crops,
    compute_selection_pairs,
    save_selection_cache,
    SelectionPairDataset,
)

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_IMAGES = [ROOT / "data" / "bsds_106047.jpg", ROOT / "data" / "bsds_250087.jpg"]


def test_centre_crops_shape_and_range():
    u = load_centre_crops(SAMPLE_IMAGES, size=64)
    assert u.shape == (2, 3, 64, 64), f"Unexpected crop shape {tuple(u.shape)}"
    assert u.min() >= 0.0 and u.max() <= 1.0, "Crops must lie in [0, 1]"

    g = load_centre_crops(SAMPLE_IMAGES, size=64, grayscale=True)
    assert g.shape == (2, 1, 64, 64), f"Unexpected grayscale shape {tuple(g.shape)}"


def test_find_bsds500_split_layout():
    with tempfile.TemporaryDirectory() as tmp:
        split_dir = Path(tmp) / "BSDS500" / "data" / "images" / "val"
        split_dir.mkdir(parents=True)
        for name in ["2.jpg", "1.jpg", "notes.txt"]:
            (split_dir / name).write_bytes(b"")
        files = find_bsds500_images(tmp, "val")
    assert [p.name for p in files] == ["1.jpg", "2.jpg"], f"Unexpected listing {files}"


def test_selection_pairs_cache_roundtrip():
    u = load_centre_crops(SAMPLE_IMAGES, size=32)
    physics = DownscalingPhysics(img_size=(3, 32, 32), factor=4, filter=None)
    selector = TotalVariationSelector(physics, max_iters=100, method="projected")
    pairs = compute_selection_pairs(u, physics, selector, batch_size=1, verbose=False)

    assert pairs["f"].shape == (2, 3, 8, 8), f"Unexpected measurement shape {tuple(pairs['f'].shape)}"
    assert torch.allclose(pairs["f"], physics.A(u)), "Cached f must equal K u"
    assert pairs["rel_residual"].max() < 1e-6, "Cached selections must be feasible"

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "cache", "toy.pt")
        save_selection_cache(path, pairs, {"factor": 4, "names": ["a", "b"]})
        dataset = SelectionPairDataset(path, indices=[1])
        u_1, f_1, s_1 = dataset[0]

    assert len(dataset) == 1 and dataset.metadata["factor"] == 4, "Metadata/indices not restored"
    assert torch.equal(u_1, pairs["u"][1]) and torch.equal(s_1, pairs["selection"][1]), \
        "Dataset must return the cached triple"
    assert torch.equal(f_1, pairs["f"][1]), "Dataset must return the cached measurement"


def test_selector_factory_and_metadata():
    from deep_nullspace.selection import (MoorePenroseSelector, WaveletSelector, build_selector,
                                          selector_tag)
    from deep_nullspace.data import selector_from_metadata

    physics = DownscalingPhysics(img_size=(1, 16, 16), factor=2, filter=None)
    assert isinstance(build_selector(physics, "mp", max_iters=10), MoorePenroseSelector)
    tv = selector_from_metadata(physics, {"factor": 2}, max_iters=7)
    assert type(tv) is TotalVariationSelector and tv.max_iters == 7, "Old caches must give TV"
    wav = selector_from_metadata(physics, {"selector": "wavelet", "wavelet": "db2",
                                           "wavelet_levels": 1})
    assert isinstance(wav, WaveletSelector) and wav.tv_op.wavelet == "db2"
    assert wav.tv_op.levels == 1
    assert [selector_tag("tv"), selector_tag("wavelet", "db2", 1), selector_tag("mp")] == \
        ["", "_db2L1", "_mp"], "Unexpected cache tags"
