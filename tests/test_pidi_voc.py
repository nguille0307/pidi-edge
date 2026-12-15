"""PASCAL VOC Context pack: edge rule, encoder-independent hashes, padding, build/load round trip."""
import hashlib
import io
import json
import tarfile
import zipfile

import cv2
import numpy as np
import pytest
from scipy.io import savemat

from pidiedge import pidi_kaggle as pk
from pidiedge import pidi_train as pt
from pidiedge import pidi_voc as pv


def test_context_edges_mark_one_pixel_on_the_top_left_side():
    labels = np.zeros((4, 5), np.uint16)
    labels[:, 3:] = 7
    edges = pv.context_edges(labels)
    assert edges[:, 2].all() and edges.sum() == 4  # only the column left of the change
    labels[2:, :] = 9
    edges = pv.context_edges(labels)
    assert edges[1].all()  # row above the horizontal change


def test_edge_hash_ignores_png_encoding():
    edges = np.random.default_rng(0).random((37, 53)) < 0.1
    for level in (1, 9):
        png = cv2.imencode(".png", edges.astype(np.uint8) * 255, [cv2.IMWRITE_PNG_COMPRESSION, level])[1]
        decoded = cv2.imdecode(png, cv2.IMREAD_GRAYSCALE) >= 128
        assert pv.edge_bits_sha256(decoded) == pv.edge_bits_sha256(edges)
    assert pv.edge_bits_sha256(edges.T) != pv.edge_bits_sha256(edges)


def _archives(tmp_path, shapes):
    rng = np.random.default_rng(1)
    context = tmp_path / "trainval.tar.gz"
    with tarfile.open(context, "w:gz") as tar:
        for image_id, (h, w) in shapes.items():
            buf = io.BytesIO()
            labels = (rng.random((h, w)) < 0.5).astype(np.uint16) + (np.arange(w) > w // 2)
            savemat(buf, {"LabelMap": labels})
            info = tarfile.TarInfo(f"trainval/{image_id}.mat")
            info.size = buf.tell()
            buf.seek(0)
            tar.addfile(info, buf)
    voc = tmp_path / "voc.tar"
    with tarfile.open(voc, "w") as tar:
        for image_id, (h, w) in shapes.items():
            data = cv2.imencode(".jpg", rng.integers(0, 255, (h, w, 3), dtype=np.uint8))[1].tobytes()
            info = tarfile.TarInfo(f"{pv.VOC_JPEG_DIR}/{image_id}.jpg")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    sha1 = hashlib.sha1(context.read_bytes()).hexdigest()
    return context, voc, sha1


def test_pack_round_trip_padding_and_exclusion(tmp_path):
    shapes = {"2008_000001": (40, 50), "2008_000002": (30, 20), "2009_003829": (25, 25)}
    context, voc, sha1 = _archives(tmp_path, shapes)
    records = pv.split_records(context, sha1)
    assert [r["image_id"] for r in records] == ["2008_000001", "2008_000002"]  # UDED image left out
    with pytest.raises(ValueError):
        pv.split_records(context)  # the real published SHA-1 does not match a synthetic tarball
    report = pv.prepare(records, voc, context, tmp_path / "pack.zip", sha1)
    assert report["images"] == 2
    pairs, summary = pv.load_voc_pairs(records, tmp_path / "pack.zip", min_side=32, context_sha1=sha1)
    assert len(pairs) == 2 and summary["pack_sha256"] == report["pack_sha256"]
    small = pairs[1]
    assert small.image_bgr.shape == (32, 32, 3) and small.truth.shape == (32, 32)
    assert small.valid[:30, :20].all() and not small.valid[30:].any() and not small.valid[:, 20:].any()
    assert not small.truth[~small.valid].any()
    images, targets, valid = pt.sample_batch(pairs, 24, 4, np.random.default_rng(0))
    assert images.shape == (4, 3, 24, 24) and targets.shape == valid.shape == (4, 1, 24, 24)


def test_pack_rejects_tampered_edges(tmp_path):
    shapes = {"2008_000001": (40, 50)}
    context, voc, sha1 = _archives(tmp_path, shapes)
    records = pv.split_records(context, sha1)
    pv.prepare(records, voc, context, tmp_path / "pack.zip", sha1)
    with zipfile.ZipFile(tmp_path / "pack.zip") as src, zipfile.ZipFile(tmp_path / "bad.zip", "w") as dst:
        for name in src.namelist():
            data = src.read(name)
            if name.startswith("edges/"):
                data = cv2.imencode(".png", np.zeros((40, 50), np.uint8))[1].tobytes()
            dst.writestr(name, data)
    with pytest.raises(ValueError, match="differs from the frozen split"):
        pv.load_voc_pairs(records, tmp_path / "bad.zip", context_sha1=sha1)
    bad = dict(records[0], edge_bits_sha256="0" * 64)
    with pytest.raises(ValueError, match="differ from the frozen split"):
        pv.prepare([bad], voc, context, tmp_path / "x.zip", sha1)


def test_training_sources_mix():
    spec = {"name": "x", "bsds_mix": 0.25, "voc_mix": 0.25}
    sources = pk.training_sources(spec, ["b"], ["s"], ["v"])
    assert [p for _, p in sources] == [0.5, 0.25, 0.25]
    with pytest.raises(RuntimeError):
        pk.training_sources(spec, ["b"], ["s"], None)
    assert pk.training_sources({"name": "y", "bsds_mix": 0.5}, ["b"], ["s"]) == [(["b"], 0.5), (["s"], 0.5)]
