"""PASCAL VOC 2010 + PASCAL-Context edges for PiDi-Edge training (experiment E2).

RCF and PiDiNet add "flipped PASCAL VOC Context" to BSDS training, with edges taken
from the PASCAL-Context semantic masks. Their pre-built archive is no longer online
(mftp.mmcheng.net returns 404 since at least 2026-12), so the edges are rebuilt here
from the official sources, and the rule is written down:

* annotations: PASCAL-Context ``trainval.tar.gz`` (Mottaghi et al., CVPR 2014), checked
  against the SHA-1 published on its page; 10,103 459-class label maps;
* images: PASCAL VOC 2010 trainval (Everingham et al.), the original JPEG bytes;
* edge rule: pixel (y, x) is an edge when its label differs from the pixel to its right
  or the one below it, a one-pixel boundary on the top/left side of each label change;
* the 3 PASCAL-Context images of the UDED pseudo-test are left out (see ``EXCLUDED``).

The frozen split ``splits/voc_context/train.jsonl`` stores, per image, the SHA-256 of
the packed edge bits (shape + ``np.packbits``), which does not depend on the PNG
encoder, so the derivation is checked bit for bit wherever it runs. Image hashes are
recorded when the pack is built (the VOC server publishes none) and checked on load.

Images stay JPEG-encoded in memory and are decoded per sample (``VocPairs``): the
decoded set would need ~6 GB. Images with a side below ``MIN_SIDE`` are padded; the
padding is marked invalid, so it never enters the loss.
"""
from __future__ import annotations

import hashlib
import io
import json
import tarfile
import zipfile
from pathlib import Path

import cv2
import numpy as np

from .pidi_train import EdgePair

CONTEXT_URL = "https://cs.stanford.edu/~roozbeh/pascal-context/trainval.tar.gz"
CONTEXT_SHA1 = "e1375777199dcc02097e68aea755415ca173aa2d"  # published on the PASCAL-Context page
VOC_URL = "http://host.robots.ox.ac.uk/pascal/VOC/voc2010/VOCtrainval_03-May-2010.tar"
VOC_JPEG_DIR = "VOCdevkit/VOC2010/JPEGImages"
PACK_VERSION = "voc-context-edges-v1"
PACK_NAME = f"{PACK_VERSION}.zip"
MIN_SIDE = 320  # the training crop
# PASCAL-Context images that are part of UDED (the cross-dataset pseudo-test).
EXCLUDED = {"2009_003829": "UDED 20", "2010_002838": "UDED 24", "2008_002622": "UDED 25"}


def context_edges(label_map: np.ndarray) -> np.ndarray:
    """Boolean edge map: label differs from the right or the lower neighbour."""
    label_map = np.asarray(label_map)
    edges = np.zeros(label_map.shape, bool)
    edges[:, :-1] |= label_map[:, :-1] != label_map[:, 1:]
    edges[:-1] |= label_map[:-1] != label_map[1:]
    return edges


def edge_bits_sha256(edges: np.ndarray) -> str:
    """Encoder-independent hash of a boolean map: its shape, then its packed bits."""
    edges = np.asarray(edges, bool)
    digest = hashlib.sha256(f"{edges.shape[0]}x{edges.shape[1]}:".encode())
    digest.update(np.packbits(edges).tobytes())
    return digest.hexdigest()


def read_label_map(data: bytes) -> np.ndarray:
    from scipy.io import loadmat

    return loadmat(io.BytesIO(data))["LabelMap"]


def _sha(data: bytes, name: str = "sha256") -> str:
    return hashlib.new(name, data).hexdigest()


def _file_digest(path: Path, name: str) -> str:
    digest = hashlib.new(name)
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _context_maps(context_tar: Path):
    """Yield (image_id, label map) from the PASCAL-Context annotation tarball."""
    with tarfile.open(context_tar, "r:gz") as tar:
        for member in tar:
            name = member.name
            if member.isfile() and name.startswith("trainval/") and name.endswith(".mat"):
                yield Path(name).stem, read_label_map(tar.extractfile(member).read())


def split_records(context_tar: Path, context_sha1: str = CONTEXT_SHA1) -> list[dict]:
    """The frozen split: every PASCAL-Context image except ``EXCLUDED``, sorted by id."""
    if _file_digest(context_tar, "sha1") != context_sha1:
        raise ValueError("PASCAL-Context trainval.tar.gz does not match its published SHA-1")
    records = []
    for image_id, label_map in _context_maps(context_tar):
        if image_id in EXCLUDED:
            continue
        edges = context_edges(label_map)
        records.append({"image_id": image_id, "height": int(edges.shape[0]), "width": int(edges.shape[1]),
                        "edge_bits_sha256": edge_bits_sha256(edges),
                        "edge_fraction": round(float(edges.mean()), 5)})
    return sorted(records, key=lambda r: r["image_id"])


def prepare(records: list[dict], voc_tar: Path, context_tar: Path, out_zip: Path,
            context_sha1: str = CONTEXT_SHA1) -> dict:
    """Build the pack: original VOC JPEGs + derived edge PNGs + manifest, as one zip.

    Every derived edge map must match the frozen split bit for bit, and every JPEG must
    decode to the size of its label map.
    """
    if _file_digest(context_tar, "sha1") != context_sha1:
        raise ValueError("PASCAL-Context trainval.tar.gz does not match its published SHA-1")
    wanted = {r["image_id"]: r for r in records}
    if set(wanted) & set(EXCLUDED):
        raise ValueError("the split contains an excluded (UDED) image")
    edges_png = {}
    for image_id, label_map in _context_maps(context_tar):
        if image_id not in wanted:
            continue
        edges = context_edges(label_map)
        if edge_bits_sha256(edges) != wanted[image_id]["edge_bits_sha256"]:
            raise ValueError(f"derived edges differ from the frozen split: {image_id}")
        ok, png = cv2.imencode(".png", edges.astype(np.uint8) * 255)
        if not ok:
            raise RuntimeError(f"PNG encoding failed: {image_id}")
        edges_png[image_id] = png.tobytes()
    if set(edges_png) != set(wanted):
        raise ValueError(f"label maps missing for {len(set(wanted) - set(edges_png))} images")
    out_zip = Path(out_zip)
    tmp = out_zip.with_name(out_zip.name + ".tmp")
    entries = []
    with tarfile.open(voc_tar, "r:") as tar, zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as pack:
        for member in tar:
            name = member.name
            if not (member.isfile() and name.startswith(VOC_JPEG_DIR + "/")):
                continue
            image_id = Path(name).stem
            if image_id not in wanted:
                continue
            data = tar.extractfile(member).read()
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            record = wanted[image_id]
            if image is None or image.shape[:2] != (record["height"], record["width"]):
                raise ValueError(f"VOC image unreadable or of the wrong size: {image_id}")
            pack.writestr(f"images/{image_id}.jpg", data)
            pack.writestr(f"edges/{image_id}.png", edges_png[image_id])
            entries.append({"image_id": image_id, "image_sha256": _sha(data),
                            "edge_png_sha256": _sha(edges_png[image_id])})
        if len(entries) != len(wanted):
            missing = sorted(set(wanted) - {e["image_id"] for e in entries})
            raise ValueError(f"{len(missing)} images missing from the VOC tar, e.g. {missing[:3]}")
        manifest = {"version": PACK_VERSION, "images": len(entries), "min_side": MIN_SIDE,
                    "context_sha1": context_sha1, "context_url": CONTEXT_URL,
                    "voc_url": VOC_URL, "voc_tar_sha256": _file_digest(voc_tar, "sha256"),
                    "excluded": EXCLUDED, "entries": sorted(entries, key=lambda e: e["image_id"])}
        pack.writestr("manifest.json", json.dumps(manifest, indent=1))
    tmp.replace(out_zip)
    return {k: v for k, v in manifest.items() if k != "entries"} | {"pack_sha256": _file_digest(out_zip, "sha256")}


class VocPairs:
    """List-like set of VOC pairs decoded on demand (``sample_batch`` only needs len/index)."""

    def __init__(self, items: list[tuple[str, bytes, bytes]], min_side: int = MIN_SIDE):
        self.items, self.min_side = items, min_side

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> EdgePair:
        image_id, jpg, png = self.items[index]
        image = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        truth = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE) >= 128
        valid = np.ones(truth.shape, bool)
        pad_y, pad_x = max(0, self.min_side - truth.shape[0]), max(0, self.min_side - truth.shape[1])
        if pad_y or pad_x:
            image = cv2.copyMakeBorder(image, 0, pad_y, 0, pad_x, cv2.BORDER_REFLECT_101)
            truth = np.pad(truth, ((0, pad_y), (0, pad_x)))
            valid = np.pad(valid, ((0, pad_y), (0, pad_x)))
        return EdgePair(f"voc_{image_id}", image, truth, valid)


def load_voc_pairs(records: list[dict], pack: Path, min_side: int = MIN_SIDE,
                   context_sha1: str = CONTEXT_SHA1) -> tuple[VocPairs, dict]:
    """Read the pack zip and check it against the frozen split.

    Returns the pairs and a summary (manifest fields, pack hash) for the run record.
    """
    pack = Path(pack)
    pack_sha = _file_digest(pack, "sha256")
    source = zipfile.ZipFile(pack)
    read = source.read
    try:
        manifest = json.loads(read("manifest.json"))
        if manifest["version"] != PACK_VERSION or manifest["context_sha1"] != context_sha1:
            raise ValueError("unexpected VOC pack version")
        entries = {e["image_id"]: e for e in manifest["entries"]}
        if set(entries) != {r["image_id"] for r in records}:
            raise ValueError("the VOC pack does not hold exactly the frozen split")
        items = []
        for record in records:
            image_id = record["image_id"]
            jpg, png = read(f"images/{image_id}.jpg"), read(f"edges/{image_id}.png")
            if _sha(jpg) != entries[image_id]["image_sha256"]:
                raise ValueError(f"VOC image hash mismatch: {image_id}")
            edges = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE) >= 128
            if edge_bits_sha256(edges) != record["edge_bits_sha256"]:
                raise ValueError(f"VOC edge map differs from the frozen split: {image_id}")
            items.append((image_id, jpg, png))
    finally:
        source.close()
    summary = {k: manifest[k] for k in ("version", "images", "voc_tar_sha256", "context_sha1")}
    return VocPairs(items, min_side), summary | {"pack_sha256": pack_sha}
