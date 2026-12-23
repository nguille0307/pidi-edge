"""PiDi-Edge training and validation helpers.

First used by the CPU pilot (`experiments/neural_edge_pidi/manage.py pilot-*`); the
phase-3 trainer will extend it. The loss follows HED/RCF (class-balanced BCE on every
side output, the fusion and the final map) plus a Tanimoto overlap term. Validation
uses the v9 rule — 39 thresholds, thin-v2 NMS + hysteresis, 2 px tolerance — so
PiDi-Edge and Union 512 are scored the same way.
"""
from __future__ import annotations

import dataclasses
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch
from torch.nn import functional

from .edge_metrics import boundary_score
from .pidi_data import decode_unit, sha256_file, training_target
from .specialist_preprocessing import hysteresis, thin_probability

THRESHOLDS = tuple(round(0.025 * step, 3) for step in range(1, 40))
TOLERANCE = 2
WEAK_RATIO = 0.5
KAGGLE_BIPED_PREFIX = "/kaggle/input/datasets/xavysp/biped/"
# PiDi-Edge input contract: RGB float in [0, 1], N×3×H×W (no mean/std normalisation).
INPUT_CONTRACT = "pidi-edge-rgb01-v1"


# ----------------------------------------------------------------------------- losses
LOSSES = ("bce", "focal_hybrid")


def weighted_bce(logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor,
                 lam: float = 1.1, focal: bool = False, soft: torch.Tensor | None = None) -> torch.Tensor:
    """RCF class-balanced BCE, per image; pixels with valid == False do not count.

    ``focal`` (E6, "focal_hybrid"): each pixel is scaled by 0.5 + 0.5·(1 − p_t)², so
    hard pixels keep their full RCF weight and easy ones drop to half.
    ``soft`` (E4): BCE against this soft target, with the class weights of ``target``.
    """
    dims = tuple(range(1, target.ndim))
    positive = (target > 0.5) & valid
    negative = (target <= 0.5) & valid
    n_pos = positive.sum(dims, keepdim=True).float()
    n_neg = negative.sum(dims, keepdim=True).float()
    total = (n_pos + n_neg).clamp(min=1.0)
    weight = positive * (n_neg / total) + negative * (lam * n_pos / total)
    if focal:
        p = logits.detach().sigmoid()
        p_t = torch.where(target > 0.5, p, 1.0 - p)
        weight = weight * (0.5 + 0.5 * (1.0 - p_t) ** 2)
    goal = target if soft is None else soft
    loss = functional.binary_cross_entropy_with_logits(logits, goal, weight=weight, reduction="sum")
    return loss / total.sum()


def tanimoto(probability: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """1 − soft Jaccard overlap; 0 when prediction and target coincide."""
    dims = tuple(range(1, target.ndim))
    mask = valid.float()
    p, y = probability * mask, target * mask
    intersection = (p * y).sum(dims)
    union = (p * p).sum(dims) + (y * y).sum(dims) - intersection
    return (1.0 - intersection / (union + 1e-6)).mean()


def pidi_loss(final: torch.Tensor, aux: tuple[torch.Tensor, ...], target: torch.Tensor,
              valid: torch.Tensor, tanimoto_weight: float = 0.3, loss_name: str = "bce",
              soft: torch.Tensor | None = None) -> torch.Tensor:
    """Deep supervision on 6 maps (4 sides, fusion, final) + Tanimoto on the final map.

    ``soft`` replaces the label in every BCE; class weights and Tanimoto keep the hard label.
    """
    if loss_name not in LOSSES:
        raise ValueError(f"unknown loss {loss_name!r}")
    maps = (final, *aux)
    focal = loss_name == "focal_hybrid"
    loss = sum(weighted_bce(logits, target, valid, focal=focal, soft=soft) for logits in maps)
    return loss + tanimoto_weight * tanimoto(final.sigmoid(), target, valid)


def warmup_cosine(step: int, warmup: int, total: int) -> float:
    """Learning-rate multiplier: linear warm-up, then cosine decay to 0."""
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


OPTIMIZERS = ("adamw_cosine", "adam_step")


def step_decay(step: int, total: int) -> float:
    """PiDiNet's schedule scaled to ``total`` steps: ×0.1 at 8/14, ×0.01 at 12/14."""
    if step < total * 8 / 14:
        return 1.0
    return 0.1 if step < total * 12 / 14 else 0.01


# ------------------------------------------------------------------------------- data
@dataclass(frozen=True)
class EdgePair:
    name: str
    image_bgr: np.ndarray
    truth: np.ndarray  # bool H×W
    valid: np.ndarray | None = None  # bool H×W; False = ignored (BSDS doubtful pixels)
    # Soft label map in [0, 1] (BSDS consensus). Only the full augmentation reads it:
    # a warped pixel is background only where no annotator marked anything nearby.
    soft: np.ndarray | None = None
    # K×H×W uint8 per-annotator boundaries (BSDS), read only with random_annotator (E6).
    annotators: np.ndarray | None = None
    # H×W float16 teacher probability (E5, DiffusionEdge), a soft target alongside the label.
    teacher: np.ndarray | None = None
    # H×W uint8 raw BIPED label, kept only for the TEED label lift (E6).
    gray: np.ndarray | None = None


def local_biped_path(kaggle_path: str, biped_root: Path) -> Path:
    if not kaggle_path.startswith(KAGGLE_BIPED_PREFIX):
        raise ValueError(f"not a BIPED path: {kaggle_path}")
    return biped_root / kaggle_path[len(KAGGLE_BIPED_PREFIX):]


def load_biped_pairs(records: list[dict], biped_root: Path, keep_gray: bool = False) -> list[EdgePair]:
    """Human BIPED pairs from frozen manifest records, verified by SHA-256."""
    pairs = []
    for record in records:
        if record["target_kind"] != "human":
            continue
        image_path = local_biped_path(record["source_path"], biped_root)
        target_path = local_biped_path(record["target_path"], biped_root)
        if sha256_file(image_path) != record["source_sha256"]:
            raise ValueError(f"image hash mismatch: {image_path}")
        if sha256_file(target_path) != record["target_sha256"]:
            raise ValueError(f"target hash mismatch: {target_path}")
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        gray = cv2.imread(str(target_path), cv2.IMREAD_GRAYSCALE)
        truth = gray >= 128  # v9 hard-target rule
        if image.shape[:2] != truth.shape:
            raise ValueError(f"image/target size differ: {image_path.name}")
        pairs.append(EdgePair(image_path.stem, image, truth, gray=gray if keep_gray else None))
    if not pairs:
        raise ValueError("no human pairs in these records")
    return pairs


def load_bsds_pairs(records: list[dict], bsds_root: Path, label_root: Path) -> list[EdgePair]:
    """BSDS500 consensus pairs (train/validation only), verified by SHA-256.

    truth = consensus ≥ eta (RCF rule); valid marks edge or clean background, so
    pixels only some annotators marked are left out of the loss.
    """
    pairs = []
    for record in records:
        if record["split"] == "test":
            raise ValueError("BSDS test stays closed until thresholds are frozen")
        image_path = bsds_root / record["source_relpath"]
        label_path = label_root / record["consensus_relpath"]
        if sha256_file(image_path) != record["source_sha256"]:
            raise ValueError(f"image hash mismatch: {image_path}")
        if sha256_file(label_path) != record["consensus_sha256"]:
            raise ValueError(f"consensus hash mismatch: {label_path}")
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        consensus = decode_unit(cv2.imread(str(label_path), cv2.IMREAD_GRAYSCALE))
        target, weight = training_target(consensus, record["eta"])
        if image.shape[:2] != target.shape:
            raise ValueError(f"image/label size differ: {image_path.name}")
        pairs.append(EdgePair(f"bsds_{record['image_id']}", image, target > 0.5, weight > 0,
                              soft=consensus))
    if not pairs:
        raise ValueError("no BSDS records")
    return pairs


def to_tensor(image_bgr: np.ndarray) -> torch.Tensor:
    """H×W×3 BGR uint8 → 3×H×W RGB float in [0, 1] (INPUT_CONTRACT)."""
    rgb = np.ascontiguousarray(image_bgr[..., ::-1].transpose(2, 0, 1))
    return torch.from_numpy(rgb).float().div_(255.0)


# HED/RCF/PiDiNet BSDS augmentation: 16 rotations x 3 scales x horizontal flip.
FULL_ANGLES = tuple(22.5 * k for k in range(16))
FULL_SCALES = (0.5, 1.0, 1.5)
SHRINK_EDGE_FRACTION = 0.2  # area-shrunk truth ≥ this → edge (a 1-px line covers ≥ 1/4 of a 2×2 block)
# Geometric presets for augment_crop: (angles, scales). "rot90" is the plain-crop path.
AUGMENT_PRESETS = {
    "full": (FULL_ANGLES, FULL_SCALES),        # E1: HED/RCF/PiDiNet protocol
    "rot16": (FULL_ANGLES, (1.0,)),            # E1b-1: rotations only
    "rot16_up": (FULL_ANGLES, (1.0, 1.5)),     # E1b-2: rotations + up-scaling, never shrinking
    "full_reflect": (FULL_ANGLES, FULL_SCALES),  # wave 1: "full", but the image is mirrored outside its border
}
REFLECT_PRESETS = ("full_reflect",)
# "flip": a plain crop, only mirrored left-right (how PiDiNet uses VOC: original + flip).
AUGMENTATIONS = ("rot90", "flip") + tuple(AUGMENT_PRESETS)


def _window(array: np.ndarray, cy: int, cx: int, half: int) -> np.ndarray:
    """``array[cy-half:cy+half, cx-half:cx+half]``, zero-padded outside the image."""
    height, width = array.shape[:2]
    out = np.zeros((2 * half, 2 * half) + array.shape[2:], array.dtype)
    y0, y1 = max(0, cy - half), min(height, cy + half)
    x0, x1 = max(0, cx - half), min(width, cx + half)
    out[y0 - (cy - half):y1 - (cy - half), x0 - (cx - half):x1 - (cx - half)] = array[y0:y1, x0:x1]
    return out


def _window_reflect(array: np.ndarray, cy: int, cx: int, half: int) -> np.ndarray:
    """Like :func:`_window`, but mirrored outside the image (edge pixel not repeated)."""
    def index(centre: int, length: int) -> np.ndarray:
        period = max(1, 2 * (length - 1))
        position = np.arange(centre - half, centre + half) % period
        return np.minimum(position, period - position) if length > 1 else np.zeros(2 * half, np.int64)

    return array[np.ix_(index(cy, array.shape[0]), index(cx, array.shape[1]))]


def _centre(length: int, span: float, rng: np.random.Generator) -> int:
    """Random centre keeping a ±``span`` window inside ``length`` when it fits."""
    low, high = int(math.ceil(span)), length - int(math.ceil(span))
    if high < low:
        return length // 2
    return int(rng.integers(low, high + 1))


def augment_crop(pair: EdgePair, size: int, rng: np.random.Generator,
                 angles: tuple[float, ...] = FULL_ANGLES,
                 scales: tuple[float, ...] = FULL_SCALES,
                 teacher_out: list | None = None,
                 reflect: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One ``size``×``size`` sample rotated, rescaled and maybe flipped → (image, truth, valid).

    Only a window around a random centre is transformed, so the cost does not grow
    with the image. Every layer goes through the same warp (area averaging when
    shrinking, bilinear otherwise):

    * edge where the warped binary truth is ≥ 0.5 — a 1-pixel line keeps at least
      one pixel per cross-section after any rotation; when shrinking, the truth is
      first re-binarised at ``SHRINK_EDGE_FRACTION`` so thin lines are not lost;
    * background only where the warped soft map is ~0 (no annotator nearby);
    * everything else — blurred borders, doubtful BSDS pixels, pixels outside the
      source image — is ignored, as in RCF.

    With angle 0, scale 1 and no flip the result equals a plain crop.

    ``reflect``: pixels outside the source image show its mirror instead of black. They
    stay ignored, so labels, valid pixels and the random draws are those of the black version.
    """
    angle = float(angles[int(rng.integers(len(angles)))])
    scale = float(scales[int(rng.integers(len(scales)))])
    flip = bool(rng.random() < 0.5)
    height, width = pair.truth.shape
    span = size / (2.0 * scale)
    cy, cx = _centre(height, span, rng), _centre(width, span, rng)
    half = int(math.ceil(size * math.sqrt(2.0) / (2.0 * scale))) + 2
    truth = pair.truth.astype(np.float32)
    layers = {
        "image": (_window_reflect if reflect else _window)(pair.image_bgr, cy, cx, half),
        "truth": _window(truth, cy, cx, half),
        "soft": _window(pair.soft.astype(np.float32) if pair.soft is not None else truth, cy, cx, half),
        "inside": _window(np.ones((height, width), np.float32), cy, cx, half),
    }
    if pair.valid is not None and pair.soft is None:
        layers["valid"] = _window(pair.valid.astype(np.float32), cy, cx, half)
    if teacher_out is not None and pair.teacher is not None:  # E5: warped like the image
        layers["teacher"] = _window(pair.teacher.astype(np.float32), cy, cx, half)
    centre = float(half)
    if scale != 1.0:
        side = int(round(2 * half * scale))
        interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        layers = {k: cv2.resize(v, (side, side), interpolation=interpolation) for k, v in layers.items()}
        centre = (half + 0.5) * side / (2 * half) - 0.5
        if scale < 1.0:  # max-pool-like: a line that touches a shrunk pixel keeps it
            layers["truth"] = (layers["truth"] >= SHRINK_EDGE_FRACTION).astype(np.float32)
    matrix = cv2.getRotationMatrix2D((centre, centre), angle, 1.0)
    matrix[:, 2] += size // 2 - centre
    warped = {k: cv2.warpAffine(v, matrix, (size, size), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
              for k, v in layers.items()}
    edge = warped["truth"] >= 0.5 - 1.0 / 255.0
    background = warped["soft"] <= 0.5 / 255.0
    valid = (edge | background) & (warped["inside"] >= 0.999)
    if "valid" in warped:
        valid &= warped["valid"] >= 0.999
    image = warped["image"]
    teacher = warped.get("teacher")
    if flip:
        image, edge, valid = image[:, ::-1], edge[:, ::-1], valid[:, ::-1]
        teacher = teacher[:, ::-1] if teacher is not None else None
    if teacher is not None:
        teacher_out.append(np.clip(teacher, 0.0, 1.0))
    return image, edge, valid


def one_annotator(pair: EdgePair, rng: np.random.Generator) -> EdgePair:
    """E6: the pair with a single random annotator's boundaries as a hard label."""
    k = int(rng.integers(len(pair.annotators)))
    return EdgePair(pair.name, pair.image_bgr, pair.annotators[k] > 0)


LIFT_THRESHOLD = 25  # TEED label lift on BIPED: gt/255 > 0.1 counts as edge (instead of ≥ 128)


def lifted(pair: EdgePair) -> EdgePair:
    """E6: hard-label version of TEED's lift (``gt[gt > 0.1] += 0.2``): faint BIPED edges count."""
    return dataclasses.replace(pair, truth=pair.gray > LIFT_THRESHOLD)


def sample_batch(pairs: list[EdgePair], size: int, batch: int, rng: np.random.Generator,
                 augment: str = "rot90", random_annotator: bool = False, label_lift: bool = False
                 ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Random crops + mild brightness/contrast jitter → (images, targets, valid).

    ``augment="rot90"`` (the pilot and diag recipe): rot90 multiples and flips of a
    plain crop. Any name in ``AUGMENT_PRESETS`` uses :func:`augment_crop` with that
    preset's angles and scales (``"full"``: 16 angles × 3 scales × flip).
    """
    if augment not in AUGMENTATIONS:
        raise ValueError(f"unknown augmentation {augment!r}")
    images, targets, valids, teachers = [], [], [], []
    for _ in range(batch):
        pair = pairs[int(rng.integers(len(pairs)))]
        if random_annotator and pair.annotators is not None:
            pair = one_annotator(pair, rng)
        if label_lift and pair.gray is not None:
            pair = lifted(pair)
        teacher = None
        if augment in AUGMENT_PRESETS:
            angles, scales = AUGMENT_PRESETS[augment]
            extra: list = []
            image, truth, valid = augment_crop(pair, size, rng, angles, scales, teacher_out=extra,
                                               reflect=augment in REFLECT_PRESETS)
            teacher = extra[0] if extra else None
        else:
            height, width = pair.truth.shape
            y0 = int(rng.integers(0, height - size + 1))
            x0 = int(rng.integers(0, width - size + 1))
            image = pair.image_bgr[y0:y0 + size, x0:x0 + size]
            truth = pair.truth[y0:y0 + size, x0:x0 + size]
            valid = pair.valid[y0:y0 + size, x0:x0 + size] if pair.valid is not None else np.ones_like(truth)
            if pair.teacher is not None:
                teacher = pair.teacher[y0:y0 + size, x0:x0 + size].astype(np.float32)
            turns = 0 if augment == "flip" else int(rng.integers(4))
            image, truth, valid = np.rot90(image, turns), np.rot90(truth, turns), np.rot90(valid, turns)
            teacher = np.rot90(teacher, turns) if teacher is not None else None
            if rng.random() < 0.5:
                image, truth, valid = image[:, ::-1], truth[:, ::-1], valid[:, ::-1]
                teacher = teacher[:, ::-1] if teacher is not None else None
        teachers.append(teacher)
        value = to_tensor(image)
        value = ((value - 0.5) * rng.uniform(0.8, 1.2) + 0.5 + rng.uniform(-0.08, 0.08)).clamp_(0, 1)
        images.append(value)
        targets.append(torch.from_numpy(np.ascontiguousarray(truth))[None].float())
        valids.append(torch.from_numpy(np.ascontiguousarray(valid))[None])
    targets = torch.stack(targets)
    if any(t is not None for t in teachers):  # E5: teacher as a 2nd target channel, −1 where missing
        extra = torch.stack([torch.from_numpy(np.ascontiguousarray(t))[None].float() if t is not None
                             else torch.full_like(targets[0], -1.0) for t in teachers])
        targets = torch.cat((targets, extra), dim=1)
    return torch.stack(images), targets, torch.stack(valids)


# -------------------------------------------------------------------------- inference
@torch.inference_mode()
def predict_probability(model: torch.nn.Module, image_bgr: np.ndarray) -> np.ndarray:
    """Whole-image PiDi-Edge probability (the net is fully convolutional)."""
    model.eval()
    final, _aux = model.forward_logits(to_tensor(image_bgr)[None])
    probability = final.sigmoid()[0, 0].numpy().astype(np.float32)
    if not np.isfinite(probability).all():
        raise ValueError("non-finite PiDi-Edge output")
    return probability


def evaluate(probabilities: list[np.ndarray], pairs: list[EdgePair],
             thresholds: tuple[float, ...] = THRESHOLDS, modes: tuple[str, ...] = ("refined", "raw")) -> dict:
    """v9 rule: macro P/R/F1 over images per threshold; best threshold by (F1, P); OIS."""
    if len(probabilities) != len(pairs) or not pairs:
        raise ValueError("probabilities and pairs must be non-empty and aligned")
    scores = {mode: np.zeros((len(pairs), len(thresholds), 3)) for mode in modes}
    for i, (probability, pair) in enumerate(zip(probabilities, pairs)):
        if probability.shape != pair.truth.shape:
            raise ValueError(f"shape mismatch on {pair.name}")
        nms = thin_probability(probability, pair.image_bgr) if "refined" in modes else None
        for j, threshold in enumerate(thresholds):
            if "refined" in modes:
                s = boundary_score(hysteresis(nms, threshold, WEAK_RATIO), pair.truth, tolerance=TOLERANCE)
                scores["refined"][i, j] = (s.precision, s.recall, s.f1)
            if "raw" in modes:
                s = boundary_score(probability >= threshold, pair.truth, tolerance=TOLERANCE)
                scores["raw"][i, j] = (s.precision, s.recall, s.f1)
    result = {}
    for mode, values in scores.items():
        mean = values.mean(axis=0)
        best = max(range(len(thresholds)), key=lambda j: (mean[j, 2], mean[j, 0]))
        result[mode] = {
            "curve": [{"threshold": t, "precision": float(p), "recall": float(r), "f1": float(f)}
                      for t, (p, r, f) in zip(thresholds, mean)],
            "selected": {"threshold": thresholds[best], "precision": float(mean[best, 0]),
                         "recall": float(mean[best, 1]), "f1": float(mean[best, 2])},
            "ois_f1": float(values[:, :, 2].max(axis=1).mean()),
            "per_image_f1": [float(v) for v in values[:, best, 2]],
        }
    return result


# --------------------------------------------------------------------------- training
TRAIN_STATE_VERSION = "pidi-train-state-v1"


@torch.no_grad()
def ema_update(ema: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    """ema ← decay·ema + (1 − decay)·model for floating-point state; other buffers are copied."""
    current = model.state_dict()
    for name, value in ema.state_dict().items():
        if value.dtype.is_floating_point:
            value.mul_(decay).add_(current[name].detach(), alpha=1.0 - decay)
        else:
            value.copy_(current[name])


def train(model: torch.nn.Module, pairs: list[EdgePair] | list[tuple[list[EdgePair], float]], *, steps: int, crop: int, batch: int,
          lr: float, weight_decay: float = 1e-4, seed: int = 0, max_grad_norm: float = 1.0,
          on_step: Callable[[dict], None] | None = None,
          checkpoint_every: int = 0, on_checkpoint: Callable[[int], None] | None = None,
          device: str = "cpu", amp: bool = False, augment: str = "rot90",
          resume: dict | None = None, resume_every: int = 0,
          on_resume_state: Callable[[dict], None] | None = None, prefetch: bool = False,
          ema: torch.nn.Module | None = None, ema_decay: float = 0.999,
          tanimoto_weight: float = 0.3, optimizer_name: str = "adamw_cosine",
          loss_name: str = "bce", self_distill: float = 0.0, random_annotator: bool = False,
          teacher_weight: float = 0.0, label_lift: bool = False, self_distill_mode: str = "add",
          source_augments: list[str] | None = None, mix_per_sample: bool = False) -> list[dict]:
    """AdamW + warm-up/cosine; deep supervision; aborts on a non-finite loss.

    ``pairs`` is one list of pairs, or ``[(pairs, probability), ...]``: each batch then
    comes from a single source drawn with those probabilities. ``device``/``amp`` only
    matter on GPUs (CUDA, fp16 autocast + GradScaler); the CPU defaults are the
    pilot's exact code path. Batches are always sampled on the CPU from the same RNG, so
    the data stream does not depend on the device.

    Resumable training (Colab sessions end without warning): every ``resume_every``
    steps ``on_resume_state`` receives the full state — weights, optimizer, scheduler,
    GradScaler and both RNGs — and must save it right away (the tensors are live).
    Passing that dict back as ``resume`` continues exactly where it stopped: the
    batches and the updates are the same as in an uninterrupted run.

    ``prefetch`` samples the next batch in a background thread while the GPU works
    (OpenCV releases the GIL); the stream is unchanged because a single thread draws
    from the RNG in the same order.

    ``ema``: a copy of ``model`` that this function keeps as the exponential moving
    average of its weights (all floating-point state), updated after every optimizer
    step with ``min(ema_decay, (1 + t) / (10 + t))`` (t = updates so far), so early
    averages are not dominated by the random initial weights. It is part of the
    resumable state.

    ``optimizer_name``: ``"adamw_cosine"`` (our recipe: AdamW, 5 % warm-up, cosine) or
    ``"adam_step"`` (PiDiNet's: Adam with L2 weight decay, no warm-up, learning rate
    ×0.1 at 8/14 and 12/14 of training, as its 14-epoch schedule).

    E4–E6 screens: ``loss_name="focal_hybrid"`` (see :func:`weighted_bce`);
    ``self_distill`` = w_max adds w(t)·BCE(final, EMA probability) with the class weights
    of the label, w rising linearly from 0 to w_max over training (needs ``ema``);
    ``random_annotator`` trains BSDS on one random annotator per sample.
    E5: ``teacher_weight`` adds teacher_weight·BCE(final, teacher map) with the class
    weights of the label, over valid pixels that have a teacher map. E6:
    ``label_lift`` uses TEED's lifted BIPED labels (see :func:`lifted`).

    Wave 1: ``self_distill_mode="replace"`` follows PEdger: the BCE target of every
    supervised map becomes (1 − w(t))·label + w(t)·EMA probability instead of adding a term
    on the final map. ``source_augments`` gives each source its own augmentation.
    ``mix_per_sample`` draws the source of every image, not of every batch.
    """
    sources = pairs if pairs and isinstance(pairs[0], tuple) else [(pairs, 1.0)]
    probabilities = np.asarray([p for _, p in sources], np.float64)
    if (probabilities <= 0).any():
        raise ValueError("source probabilities must be positive")
    probabilities /= probabilities.sum()
    if augment not in AUGMENTATIONS:
        raise ValueError(f"unknown augmentation {augment!r}")
    config = {"steps": steps, "crop": crop, "batch": batch, "lr": lr, "weight_decay": weight_decay, "seed": seed,
              "max_grad_norm": max_grad_norm, "amp": amp, "augment": augment,
              "sources": [[len(s), float(p)] for (s, _), p in zip(sources, probabilities)],
              "ema_decay": ema_decay if ema is not None else None}
    if tanimoto_weight != 0.3 or optimizer_name != "adamw_cosine":  # older states keep their config
        config.update({"tanimoto_weight": tanimoto_weight, "optimizer": optimizer_name})
    if loss_name != "bce" or self_distill or random_annotator:
        config.update({"loss": loss_name, "self_distill": self_distill, "random_annotator": random_annotator})
    if teacher_weight or label_lift:
        config.update({"teacher_weight": teacher_weight, "label_lift": label_lift})
    if self_distill_mode != "add" or source_augments is not None or mix_per_sample:
        config.update({"self_distill_mode": self_distill_mode, "source_augments": source_augments,
                       "mix_per_sample": mix_per_sample})
    if self_distill_mode not in ("add", "replace"):
        raise ValueError(f"unknown self-distillation mode {self_distill_mode!r}")
    augments = [augment] * len(sources) if source_augments is None else list(source_augments)
    if len(augments) != len(sources) or any(a not in AUGMENTATIONS for a in augments):
        raise ValueError("source_augments needs one known augmentation per source")
    if self_distill and ema is None:
        raise ValueError("self_distill needs an EMA model")
    if optimizer_name not in OPTIMIZERS:
        raise ValueError(f"unknown optimizer {optimizer_name!r}")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device_type = torch.device(device).type
    if amp and device_type != "cuda":
        raise ValueError("amp is only used on CUDA")
    model.to(device)
    if ema is not None:
        ema.to(device).eval()
        for parameter in ema.parameters():
            parameter.requires_grad_(False)
    scaler = torch.amp.GradScaler(device_type, enabled=amp)
    if optimizer_name == "adam_step":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: step_decay(s, steps))
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        warmup = max(1, steps // 20)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: warmup_cosine(s, warmup, steps))
    first = 0
    if resume is not None:
        if resume.get("version") != TRAIN_STATE_VERSION:
            raise ValueError("unknown training-state version")
        if resume["config"] != config:
            raise ValueError("the saved state belongs to a different training configuration")
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        scheduler.load_state_dict(resume["scheduler"])
        scaler.load_state_dict(resume["scaler"])
        if ema is not None:
            ema.load_state_dict(resume["ema"])
        rng.bit_generator.state = resume["numpy_rng"]
        torch.set_rng_state(resume["torch_rng"])
        if device_type == "cuda" and resume.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(resume["cuda_rng"])
        first = int(resume["step"])

    def draw() -> tuple[dict, tuple[torch.Tensor, ...]]:
        before = rng.bit_generator.state  # a dict snapshot: the RNG state this batch starts from
        if mix_per_sample:
            picks = rng.choice(len(sources), size=batch, p=probabilities)
            samples = [sample_batch(sources[k][0], crop, 1, rng, augments[k], random_annotator, label_lift)
                       for k in picks]
            return before, tuple(torch.cat(parts) for parts in zip(*samples))
        k = int(rng.choice(len(sources), p=probabilities))
        return before, sample_batch(sources[k][0], crop, batch, rng, augments[k], random_annotator, label_lift)

    def state(step: int, rng_state: dict) -> dict:
        return {"version": TRAIN_STATE_VERSION, "step": step, "config": config,
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                "ema": ema.state_dict() if ema is not None else None,
                "numpy_rng": rng_state, "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device_type == "cuda" else None}

    pool = ThreadPoolExecutor(1) if prefetch else None
    pending = pool.submit(draw) if pool else None
    history, started = [], time.perf_counter()
    try:
        for step in range(first, steps):
            model.train()
            if pool:
                _, (images, targets, valid) = pending.result()
                pending = pool.submit(draw) if step + 1 < steps else None
            else:
                _, (images, targets, valid) = draw()
            if device != "cpu":
                images, targets, valid = (t.to(device, non_blocking=True) for t in (images, targets, valid))
            teacher = None
            if targets.shape[1] == 2:
                targets, teacher = targets[:, :1], targets[:, 1:]
            with torch.autocast(device_type=device_type, dtype=torch.float16, enabled=amp):
                final, aux = model.forward_logits(images)
            soft = None
            if self_distill:
                with torch.no_grad(), torch.autocast(device_type=device_type, dtype=torch.float16, enabled=amp):
                    ema_probability = ema.forward_logits(images)[0].float().sigmoid()
                weight = self_distill * step / max(1, steps - 1)
                if self_distill_mode == "replace":
                    soft = (1.0 - weight) * targets + weight * ema_probability
            # The loss always runs in fp32 (logits are cast up), as BCE needs.
            loss = pidi_loss(final.float(), tuple(a.float() for a in aux), targets, valid, tanimoto_weight,
                             loss_name, soft)
            if self_distill and self_distill_mode == "add":
                loss = loss + weight * weighted_bce(final.float(), targets, valid, soft=ema_probability)
            if teacher_weight and teacher is not None:
                has_teacher = valid & (teacher >= 0)
                loss = loss + teacher_weight * weighted_bce(final.float(), targets, has_teacher,
                                                            soft=teacher.clamp(min=0.0))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step + 1}")
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            if ema is not None:
                ema_update(ema, model, min(ema_decay, (step + 1) / (step + 10)))
            row = {"step": step + 1, "loss": float(loss.detach()), "lr": scheduler.get_last_lr()[0],
                   "seconds": time.perf_counter() - started}
            history.append(row)
            if on_step:
                on_step(row)
            if on_checkpoint and checkpoint_every and (step + 1) % checkpoint_every == 0:
                on_checkpoint(step + 1)
            if on_resume_state and resume_every and ((step + 1) % resume_every == 0 or step + 1 == steps):
                # The next batch may already be in flight: resume from the RNG state it started from.
                next_state = pending.result()[0] if pending is not None else rng.bit_generator.state
                on_resume_state(state(step + 1, next_state))
    finally:
        if pool:
            pool.shutdown(wait=True, cancel_futures=True)
    return history
