"""Phase-1 data for PiDi-Edge.

Three tracks, each with its own frozen manifests:

* **BIPED track**: the v8/v9 Neural Edge manifests, reused byte-for-byte
  (train 1211 / validation 168 / test 171), so PiDi-Edge and Union 512 are
  compared on identical data. The 50 human test images are the official BIPED test.
* **BSDS500 track**: train 200 / validation 100 / test 200 from the official
  split, with several human annotators per image. Training targets follow the
  RCF/PiDiNet protocol: a pixel is an edge when at least ``eta`` of the
  annotators mark it, a non-edge when none do, and ignored in between.
  Test targets are hashed but never decoded here.
* **Distillation pool**: Flickr2K photographs resized to a 1280 px long side
  (the resolution Union 512 was trained on) and labelled with Union 512's soft
  probability. These records are training-only.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

BSDS_REF = "balraj98/berkeley-segmentation-dataset-500-bsds500"
BSDS_LICENSE = "BSDS500 research terms (UC Berkeley); non-commercial"
BSDS_SPLITS = {"train": "train", "val": "validation", "test": "test"}
CONSENSUS_ETA = 0.3
CONSENSUS_VERSION = "bsds500-annotator-mean-v1"

FLICKR2K_REF = "daehoyang/flickr2k"
FLICKR2K_LICENSE = "Flickr2K (EDSR collection of Flickr photos); research use, per-image licence not recorded"
DISTILL_LONG_SIDE = 1280
DISTILL_SALT = "pidi-edge-distill-v1"

TEACHER_ID = "kernelft-neural-edge-union-512"
UNION_CHECKPOINT_SHA256 = "a7716828b8e540c71827dea68f6a1af97b282dab5b40e74b272467ba85013a66"
TEACHER_TILE = 512
TEACHER_STRIDE = 384
TEACHER_VERSION = "union512-hann-tiles-512-384-v1"

# Pre-registered gate (2026-12-10), fixed before any Flickr2K output exists.
# On its own BIPED validation Union covers 6.2 % of pixels at its Balanced
# threshold 0.85; on native BSDS500 photos it covers 37–60 % (out of
# distribution: texture fires). A distilled target is kept only if it looks
# in-distribution, and the distillation track is dropped if too few survive.
DISTILL_MAX_COVERAGE_085 = 0.15
DISTILL_MIN_KEPT_FRACTION = 0.5


# ------------------------------------------------------------------ hashing


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_jsonl(path: Path, records: Iterable[dict]) -> str:
    """Write one JSON object per line with sorted keys; return the file's SHA-256."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(record, sort_keys=True, allow_nan=False) for record in records]
    path.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    return sha256_file(path)


def select_by_hash(names: Iterable[str], count: int, salt: str = DISTILL_SALT) -> list[str]:
    """Deterministic, order-independent subset: the ``count`` names with the smallest salted hash."""
    unique = sorted(set(names))
    ranked = sorted(unique, key=lambda name: hashlib.sha256(f"{salt}:{name}".encode()).hexdigest())
    return sorted(ranked[:count])


# ------------------------------------------------------------------ BSDS500


def read_bsds_boundaries(path: Path) -> np.ndarray:
    """Return a K×H×W uint8 {0,1} stack, one boundary map per human annotator."""
    from scipy.io import loadmat

    truth = loadmat(str(path))["groundTruth"]
    maps = [np.asarray(truth[0, k]["Boundaries"][0, 0], dtype=np.uint8) for k in range(truth.shape[1])]
    if not maps:
        raise ValueError(f"{path} has no annotators")
    stack = np.stack(maps)
    if stack.max() > 1:
        raise ValueError(f"{path} boundaries are not binary")
    return stack


def consensus_map(boundaries: np.ndarray) -> np.ndarray:
    """Fraction of annotators that mark each pixel, in [0, 1]."""
    if boundaries.ndim != 3:
        raise ValueError("expected K×H×W boundaries")
    return boundaries.astype(np.float32).mean(axis=0)


def encode_unit(value: np.ndarray) -> np.ndarray:
    """[0, 1] float → uint8 PNG plane (max error 1/510)."""
    return np.round(np.clip(value, 0.0, 1.0) * 255.0).astype(np.uint8)


def decode_unit(value: np.ndarray) -> np.ndarray:
    return value.astype(np.float32) / 255.0


def training_target(consensus: np.ndarray, eta: float = CONSENSUS_ETA) -> tuple[np.ndarray, np.ndarray]:
    """RCF/PiDiNet rule: edge if consensus ≥ eta, background if 0, ignored in between.

    Returns ``(target, weight)``: target is 1/0, weight is 0 for ignored pixels.
    A tolerance of one PNG step (1/255) absorbs the quantisation of stored
    consensus maps (3/10 = 0.3 is stored as 76/255 = 0.298). No vote fraction
    with ≤ 10 annotators lies within 1/255 below eta = 0.3.
    """
    positive = consensus >= eta - 1.0 / 255.0
    negative = consensus <= 0.5 / 255.0
    target = positive.astype(np.float32)
    weight = (positive | negative).astype(np.float32)
    return target, weight


def build_bsds_manifests(root: Path, label_root: Path, eta: float = CONSENSUS_ETA) -> dict[str, list[dict]]:
    """Hash every BSDS500 pair and write consensus PNGs for train/validation.

    Paths in the records are relative to ``root`` / ``label_root`` so the same
    manifest works locally and under /kaggle/input.
    """
    root, label_root = Path(root), Path(label_root)
    manifests: dict[str, list[dict]] = {}
    for folder, split in BSDS_SPLITS.items():
        images = sorted((root / "images" / folder).glob("*.jpg"))
        records = []
        for image_path in images:
            truth_path = root / "ground_truth" / folder / f"{image_path.stem}.mat"
            if not truth_path.exists():
                raise FileNotFoundError(f"missing ground truth for {image_path.name}")
            source_sha = sha256_file(image_path)
            record = {
                "sample_id": hashlib.sha256(f"bsds500:{source_sha}".encode()).hexdigest()[:24],
                "image_id": image_path.stem,
                "dataset": BSDS_REF,
                "license": BSDS_LICENSE,
                "split": split,
                "target_kind": "human-multi",
                "source_relpath": image_path.relative_to(root).as_posix(),
                "source_sha256": source_sha,
                "truth_relpath": truth_path.relative_to(root).as_posix(),
                "truth_sha256": sha256_file(truth_path),
            }
            if split != "test":
                boundaries = read_bsds_boundaries(truth_path)
                consensus = consensus_map(boundaries)
                target, weight = training_target(consensus, eta)
                label_path = label_root / split / f"{image_path.stem}.png"
                label_path.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(label_path), encode_unit(consensus)):
                    raise OSError(f"could not write {label_path}")
                record.update({
                    "annotators": int(boundaries.shape[0]),
                    "height": int(consensus.shape[0]),
                    "width": int(consensus.shape[1]),
                    "consensus_relpath": label_path.relative_to(label_root).as_posix(),
                    "consensus_sha256": sha256_file(label_path),
                    "consensus_version": CONSENSUS_VERSION,
                    "eta": eta,
                    "edge_fraction": round(float(target.mean()), 6),
                    "ignored_fraction": round(float(1.0 - weight.mean()), 6),
                })
            else:
                record["test_decoded"] = False
            records.append(record)
        manifests[split] = records
    return manifests


def split_audit(manifests: dict[str, list[dict]]) -> dict[str, object]:
    """Exact-hash disjointness between splits (no near-duplicate check)."""
    report: dict[str, object] = {"splits": {k: len(v) for k, v in manifests.items()}}
    names = list(manifests)
    for key in ("source_sha256", "sample_id"):
        for i, left in enumerate(names):
            for right in names[i + 1:]:
                shared = {r[key] for r in manifests[left]} & {r[key] for r in manifests[right]}
                if shared:
                    raise ValueError(f"split leakage on {key}: {left}/{right} share {len(shared)}")
        for split, records in manifests.items():
            if len({r[key] for r in records}) != len(records):
                raise ValueError(f"duplicate {key} inside {split}")
    report["exact_disjoint"] = True
    report["near_duplicates_checked"] = False
    return report


# ------------------------------------------------------------------ distillation


def resize_long_side(image: np.ndarray, long_side: int = DISTILL_LONG_SIDE) -> np.ndarray:
    """Downscale (INTER_AREA) so the longer side is ``long_side``; never upscale."""
    height, width = image.shape[:2]
    scale = long_side / max(height, width)
    if scale >= 1.0:
        return image
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def tile_starts(length: int, tile: int = TEACHER_TILE, stride: int = TEACHER_STRIDE) -> list[int]:
    if length <= tile:
        return [0]
    return sorted({*range(0, length - tile + 1, stride), length - tile})


def hann_window(tile: int = TEACHER_TILE, floor: float = 0.05) -> np.ndarray:
    line = np.maximum(np.hanning(tile), floor)
    return np.outer(line, line).astype(np.float32)


def load_union_teacher(checkpoint: Path, device: str = "cpu", expected_sha256: str = UNION_CHECKPOINT_SHA256):
    """Union 512 (v9 combined) in eval mode, refusing any other checkpoint."""
    import torch

    from .specialist_model import SpecialistResUNet

    actual = sha256_file(checkpoint)
    if actual != expected_sha256:
        raise ValueError(f"teacher checkpoint hash {actual[:12]}… is not Union 512")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = SpecialistResUNet("combined", (32, 64, 128, 256), 2)
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval()


def teacher_probability(model, image_bgr: np.ndarray, device: str = "cpu", batch: int = 4) -> np.ndarray:
    """Union probability for a whole image: v2 guidance once, 512 tiles, Hann blend."""
    import torch

    from .specialist_preprocessing import build_features

    features, _support = build_features(image_bgr, "combined")
    _, height, width = features.shape
    pad_h, pad_w = max(0, TEACHER_TILE - height), max(0, TEACHER_TILE - width)
    if pad_h or pad_w:
        features = np.pad(features, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge")
    out = np.zeros(features.shape[1:], np.float32)
    weight = np.zeros_like(out)
    window = hann_window()
    coords = [(y, x) for y in tile_starts(out.shape[0]) for x in tile_starts(out.shape[1])]
    with torch.inference_mode():
        for offset in range(0, len(coords), batch):
            group = coords[offset:offset + batch]
            value = torch.from_numpy(np.stack([
                features[:, y:y + TEACHER_TILE, x:x + TEACHER_TILE] for y, x in group
            ])).to(device)
            logits, _sides = model.forward_logits(value)
            probs = logits.sigmoid()[:, 0].float().cpu().numpy()
            if not np.isfinite(probs).all():
                raise ValueError("non-finite teacher output")
            for prob, (y, x) in zip(probs, group):
                out[y:y + TEACHER_TILE, x:x + TEACHER_TILE] += prob * window
                weight[y:y + TEACHER_TILE, x:x + TEACHER_TILE] += window
    if not (weight > 0).all():
        raise AssertionError("teacher tiling left pixels uncovered")
    return (out / weight)[:height, :width]


def gate_distillation(records: list[dict]) -> tuple[list[dict], dict[str, object]]:
    """Apply the pre-registered coverage gate; return kept records and a report."""
    kept = [r for r in records if r["coverage_at_0_85"] <= DISTILL_MAX_COVERAGE_085]
    fraction = len(kept) / len(records) if records else 0.0
    report = {
        "rule": f"coverage_at_0_85 <= {DISTILL_MAX_COVERAGE_085}",
        "total": len(records), "kept": len(kept), "kept_fraction": round(fraction, 4),
        "track_accepted": fraction >= DISTILL_MIN_KEPT_FRACTION,
        "min_kept_fraction": DISTILL_MIN_KEPT_FRACTION,
    }
    return kept, report


def distillation_record(
    source_relpath: str,
    source_sha256: str,
    image_shape: tuple[int, int],
    resized_sha256: str,
    target_relpath: str,
    target_sha256: str,
    probability: np.ndarray,
) -> dict:
    """``resized_sha256`` hashes the resized uint8 BGR pixels, so the trainer can
    detect an OpenCV resize that drifted from the one the teacher saw."""
    return {
        "sample_id": hashlib.sha256(f"flickr2k:{source_sha256}".encode()).hexdigest()[:24],
        "dataset": FLICKR2K_REF,
        "license": FLICKR2K_LICENSE,
        "split": "train",
        "target_kind": "distilled",
        "source_relpath": source_relpath,
        "source_sha256": source_sha256,
        "long_side": DISTILL_LONG_SIDE,
        "height": int(image_shape[0]),
        "width": int(image_shape[1]),
        "resized_sha256": resized_sha256,
        "teacher": TEACHER_ID,
        "teacher_checkpoint_sha256": UNION_CHECKPOINT_SHA256,
        "teacher_version": TEACHER_VERSION,
        "target_relpath": target_relpath,
        "target_sha256": target_sha256,
        "mean_probability": round(float(probability.mean()), 6),
        "coverage_at_0_5": round(float((probability >= 0.5).mean()), 6),
        # 0.85 is Union's calibrated Balanced threshold: the comparable coverage figure.
        "coverage_at_0_85": round(float((probability >= 0.85).mean()), 6),
    }
