"""Unit tests for training-data preparation and the cached selection dataset."""

import os
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
from deep_nullspace.physics import DownscalingPhysics
from deep_nullspace.selection import TotalVariationSelector
from deep_nullspace.data import (
    AFHQ_CAT_REVISION,
    download_afhq_cat,
    split_afhq_cat_images,
    find_bsds500_images,
    find_images,
    load_centre_crops,
    compute_selection_pairs,
    save_selection_cache,
    SelectionPairDataset,
)

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_IMAGES = [ROOT / "data" / "bsds_106047.jpg", ROOT / "data" / "bsds_250087.jpg"]


def test_download_afhq_cat_export_and_resume():
    from PIL import Image

    rows = [{"image": Image.new("RGB", (128, 128), "red")},
            {"image": Image.new("L", (128, 128), 64)}]
    with tempfile.TemporaryDirectory() as tmp, \
            patch("huggingface_hub.hf_hub_download", return_value="cats.arrow") as download, \
            patch("datasets.Dataset.from_file", return_value=rows):
        paths = download_afhq_cat(tmp, verbose=False)
        assert paths == [Path(tmp) / "AFHQ-Cat-128x128" / "train" / f"{i:06d}.png"
                         for i in range(2)]
        assert find_images(paths[0].parent) == paths
        for path in paths:
            with Image.open(path) as image:
                assert image.size == (128, 128) and image.mode == "RGB"
        metadata = json.loads((paths[0].parent.parent / "metadata.json").read_text())
        assert metadata["num_images"] == 2 and metadata["revision"] == AFHQ_CAT_REVISION
        assert download.call_args.kwargs["revision"] == AFHQ_CAT_REVISION

        first_mtime = paths[0].stat().st_mtime_ns
        paths[1].write_bytes(b"interrupted export")
        assert download_afhq_cat(tmp, verbose=False) == paths
        assert paths[0].stat().st_mtime_ns == first_mtime
        with Image.open(paths[1]) as repaired:
            repaired.load()
            assert repaired.mode == "RGB"


def test_afhq_cat_ordered_split():
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp) / "train"
        directory.mkdir()
        for index in reversed(range(7)):
            (directory / f"{index:06d}.png").touch()
        splits = split_afhq_cat_images(tmp, train_size=5)
        assert [p.stem for p in splits["train"]] == [f"{i:06d}" for i in range(5)]
        assert [p.stem for p in splits["test"]] == ["000005", "000006"]
        assert not set(splits["train"]) & set(splits["test"])
        assert len(find_images(directory)) == 7  # Originals stay intact.
        (directory / "000003.png").unlink()
        try:
            split_afhq_cat_images(tmp, train_size=5)
        except ValueError:
            pass
        else:
            raise AssertionError("An incomplete export must be rejected")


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
