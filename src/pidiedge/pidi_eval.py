"""Official-style edge benchmark: BSDS500 protocol in pure Python (ODS / OIS / AP).

Re-implements the pieces every edge paper uses (HED, RCF, PiDiNet, TEED, DexiNed):

* ``edges_nms`` — Dollár's structured-edge NMS (convTri, orientation from second
  derivatives, edgesNmsMex with r=1, s=5, m=1.01);
* ``correspond_pixels`` — one-to-one matching of predicted and ground-truth
  boundary pixels within ``max_dist`` × image diagonal (the BSDS ``correspondPixels``).
  BSDS solves a min-cost assignment whose outlier cost dwarfs any real match, so
  the number of matched pixels equals a maximum-cardinality bipartite matching,
  computed here exactly as a unit-capacity max flow (Dinic);
* ``evaluate_image`` / ``summarize`` — ``edgesEvalImg`` / ``edgesEvalDir``: 99
  thresholds, MATLAB ``bwmorph(...,'thin',inf)`` thinning, ODS with the 100-step
  interpolation of ``findBestRPF``, OIS from per-image best counts, AP.

It is only trusted after reproducing published numbers of third-party models
(`manage.py bench-validate`); until then every result here is provisional.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow
from skimage.morphology import thin

MAX_DIST = 0.0075
N_THRESHOLDS = 99


# ------------------------------------------------------------------------------ NMS
def conv_tri(image: np.ndarray, radius: float) -> np.ndarray:
    """Piotr's convTri: separable triangle filter with symmetric padding."""
    if radius == 0:
        return image.astype(np.float32)
    if radius <= 1:
        p = 12.0 / radius / (radius + 2) - 2
        kernel = np.array([1.0, p, 1.0]) / (2 + p)
    else:
        r = int(radius)
        kernel = np.concatenate([np.arange(1, r + 2), np.arange(r, 0, -1)]) / (r + 1) ** 2
    kernel = kernel.astype(np.float32)
    return cv2.sepFilter2D(image.astype(np.float32), -1, kernel, kernel, borderType=cv2.BORDER_REFLECT)


def _interp(image: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h, w = image.shape
    x = np.clip(x, 0, w - 1.001)
    y = np.clip(y, 0, h - 1.001)
    x0, y0 = x.astype(np.int64), y.astype(np.int64)
    dx, dy = x - x0, y - y0
    return (image[y0, x0] * (1 - dx) * (1 - dy) + image[y0, x0 + 1] * dx * (1 - dy)
            + image[y0 + 1, x0] * (1 - dx) * dy + image[y0 + 1, x0 + 1] * dx * dy)


def edges_nms(probability: np.ndarray, r: int = 1, s: int = 5, m: float = 1.01) -> np.ndarray:
    """Structured-edge NMS exactly as the HED/RCF/PiDiNet MATLAB post-processing."""
    edges = conv_tri(probability, 1)
    oy, ox = np.gradient(conv_tri(edges, 4))
    _, oxx = np.gradient(ox)
    oyy, oxy = np.gradient(oy)
    with np.errstate(divide="ignore", invalid="ignore"):  # MATLAB: x/0 → ±inf, atan → ±pi/2
        orientation = np.mod(np.arctan(oyy * np.sign(-oxy) / (oxx + 1e-5)), np.pi)
    orientation = np.nan_to_num(orientation)  # 0/0 on perfectly flat maps (e.g. min-max TEED output)
    out = edges.copy()
    ys, xs = np.nonzero(edges)
    if len(ys):
        e = edges[ys, xs] * m
        cos, sin = np.cos(orientation[ys, xs]), np.sin(orientation[ys, xs])
        keep = np.ones(len(ys), bool)
        for d in range(-r, r + 1):
            if d:
                keep &= ~(e < _interp(edges, xs + d * cos, ys + d * sin))
        out[ys[~keep], xs[~keep]] = 0
    h, w = out.shape
    s = int(min(s, w // 2, h // 2))
    for i in range(s):
        factor = i / s
        out[:, i] *= factor
        out[:, w - 1 - i] *= factor
        out[i, :] *= factor
        out[h - 1 - i, :] *= factor
    return out


# ------------------------------------------------------------------------- matching
def correspond_pixels(predicted: np.ndarray, truth: np.ndarray,
                      max_dist: float = MAX_DIST) -> tuple[np.ndarray, np.ndarray]:
    """One-to-one matches within max_dist × diagonal → (matched predicted, matched truth) masks."""
    predicted, truth = predicted.astype(bool), truth.astype(bool)
    h, w = predicted.shape
    radius = max_dist * np.hypot(h, w)
    py, px = np.nonzero(predicted)
    ty, tx = np.nonzero(truth)
    match_p, match_t = np.zeros_like(predicted), np.zeros_like(truth)
    if not len(py) or not len(ty):
        return match_p, match_t
    truth_index = np.full((h, w), -1, np.int64)
    truth_index[ty, tx] = np.arange(len(ty))
    rows, cols = [], []
    span = int(np.floor(radius))
    for dy in range(-span, span + 1):
        for dx in range(-span, span + 1):
            if dx * dx + dy * dy > radius * radius:
                continue
            y, x = py + dy, px + dx
            inside = (y >= 0) & (y < h) & (x >= 0) & (x < w)
            j = np.full(len(py), -1, np.int64)
            j[inside] = truth_index[y[inside], x[inside]]
            hit = j >= 0
            rows.append(np.nonzero(hit)[0])
            cols.append(j[hit])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    graph = csr_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(len(py), len(ty)))
    pairing = _maximum_matching(graph)  # row → column or −1
    matched = pairing >= 0
    match_p[py[matched], px[matched]] = True
    match_t[ty[pairing[matched]], tx[pairing[matched]]] = True
    return match_p, match_t


def _maximum_matching(graph: csr_matrix) -> np.ndarray:
    """Maximum-cardinality bipartite matching as a unit-capacity max flow (Dinic).

    Same cardinality as Hopcroft-Karp, but scipy's Hopcroft-Karp routine took up to
    70 s on some low-threshold BSDS graphs; Dinic stays at milliseconds.
    Nodes: 0 source, 1..n predicted, n+1..n+m truth, n+m+1 sink.
    """
    n, m = graph.shape
    edges = graph.tocoo()
    sink = n + m + 1
    src = np.concatenate([np.zeros(n), edges.row + 1, np.arange(n + 1, n + m + 1)]).astype(np.int32)
    dst = np.concatenate([np.arange(1, n + 1), edges.col + n + 1, np.full(m, sink)]).astype(np.int32)
    network = csr_matrix((np.ones(len(src), np.int32), (src, dst)), shape=(sink + 1, sink + 1))
    flow = maximum_flow(network, 0, sink, method="dinic").flow.tocoo()
    used = (flow.data > 0) & (flow.row >= 1) & (flow.row <= n) & (flow.col > n) & (flow.col <= n + m)
    pairing = np.full(n, -1, np.int64)
    pairing[flow.row[used] - 1] = flow.col[used] - n - 1
    return pairing


# ----------------------------------------------------------------------- evaluation
def thresholds(count: int = N_THRESHOLDS) -> np.ndarray:
    return np.linspace(1.0 / (count + 1), 1.0 - 1.0 / (count + 1), count)


@dataclass(frozen=True)
class ImageCounts:
    """Per-threshold counts for one image (edgesEvalImg output)."""
    cnt_r: np.ndarray
    sum_r: np.ndarray
    cnt_p: np.ndarray
    sum_p: np.ndarray


def evaluate_image(edges: np.ndarray, truths: list[np.ndarray], *, max_dist: float = MAX_DIST,
                   count: int = N_THRESHOLDS, apply_thin: bool = True,
                   thin_prediction: bool | None = None) -> ImageCounts:
    """``edges`` is the NMS output in [0, 1]; ``truths`` one boundary map per annotator.

    ``thin_prediction=False`` (with the raw map instead of the NMS output) is CEval:
    the prediction is scored as it comes out of the network, so thick edges cost
    precision; the ground truth is still thinned as in the standard protocol.
    """
    thin_prediction = apply_thin if thin_prediction is None else thin_prediction
    truths = [thin(t > 0) if apply_thin else t > 0 for t in truths]
    out = np.zeros((4, count), np.int64)
    for k, threshold in enumerate(thresholds(count)):
        binary = edges >= max(np.finfo(np.float32).eps, threshold)
        if thin_prediction:
            binary = thin(binary)
        matched_e = np.zeros_like(binary)
        matched_g, all_g = 0, 0
        for truth in truths:
            match_p, match_t = correspond_pixels(binary, truth, max_dist)
            matched_e |= match_p
            matched_g += int(match_t.sum())
            all_g += int(truth.sum())
        out[:, k] = (matched_g, all_g, int(matched_e.sum()), int(binary.sum()))
    return ImageCounts(*out)


def _f(p, r):
    return 2 * p * r / np.maximum(np.finfo(float).eps, p + r)


def _best_rpf(t, r, p):
    a = np.linspace(0, 1, 100)
    best = (-1.0, 0.0, 0.0, 0.0)
    for j in range(1, len(t)):
        rj, pj, tj = r[j] * a + r[j - 1] * (1 - a), p[j] * a + p[j - 1] * (1 - a), t[j] * a + t[j - 1] * (1 - a)
        fj = _f(pj, rj)
        k = int(np.argmax(fj))
        if fj[k] > best[0]:
            best = (float(fj[k]), float(rj[k]), float(pj[k]), float(tj[k]))
    return best


def summarize(counts: list[ImageCounts]) -> dict:
    """edgesEvalDir: ODS (interpolated), OIS (per-image best counts), AP and the PR curve."""
    count = len(counts[0].cnt_r)
    t = thresholds(count)
    cnt_r = np.sum([c.cnt_r for c in counts], axis=0)
    sum_r = np.sum([c.sum_r for c in counts], axis=0)
    cnt_p = np.sum([c.cnt_p for c in counts], axis=0)
    sum_p = np.sum([c.sum_p for c in counts], axis=0)
    eps = np.finfo(float).eps
    r = cnt_r / np.maximum(eps, sum_r)
    p = cnt_p / np.maximum(eps, sum_p)
    ods_f, ods_r, ods_p, ods_t = _best_rpf(t, r, p)
    ois = np.zeros(4)
    for c in counts:
        rr = c.cnt_r / np.maximum(eps, c.sum_r)
        pp = c.cnt_p / np.maximum(eps, c.sum_p)
        k = int(np.argmax(_f(pp, rr)))
        ois += (c.cnt_r[k], c.sum_r[k], c.cnt_p[k], c.sum_p[k])
    ois_r, ois_p = ois[0] / max(eps, ois[1]), ois[2] / max(eps, ois[3])
    # AP as in edgesEvalDir: unique recalls (last occurrence, MATLAB legacy), interp on 0:.01:1
    order = np.argsort(r, kind="stable")
    rs, ps = r[order], p[order]
    last = np.r_[rs[1:] != rs[:-1], True]
    grid = np.linspace(0, 1, 101)
    interp = np.interp(grid, rs[last], ps[last], left=np.nan, right=np.nan)
    ap = float(np.nansum(interp) / 100)
    return {"ods": ods_f, "ods_threshold": ods_t, "ods_recall": ods_r, "ods_precision": ods_p,
            "ois": float(_f(ois_p, ois_r)), "ap": ap,
            "curve": [{"threshold": float(a), "recall": float(b), "precision": float(c)} for a, b, c in zip(t, r, p)]}


# ------------------------------------------------------------------ statistics, crispness
def stack_counts(counts: list[ImageCounts]) -> np.ndarray:
    """Images × 4 × thresholds array (cnt_r, sum_r, cnt_p, sum_p), for saving and resampling."""
    return np.stack([np.stack([c.cnt_r, c.sum_r, c.cnt_p, c.sum_p]) for c in counts])


def ods_of(stacked: np.ndarray) -> float:
    """ODS of an images × 4 × thresholds array (same interpolation as :func:`summarize`)."""
    cnt_r, sum_r, cnt_p, sum_p = stacked.sum(axis=0)
    eps = np.finfo(float).eps
    return _best_rpf(thresholds(stacked.shape[2]), cnt_r / np.maximum(eps, sum_r), cnt_p / np.maximum(eps, sum_p))[0]


def paired_bootstrap(a: np.ndarray, b: np.ndarray, resamples: int = 1000, seed: int = 0) -> dict:
    """ΔODS = ODS(b) − ODS(a) on the same images, with a 95 % paired bootstrap interval.

    Each resample draws images with replacement and re-chooses the ODS threshold for
    both models (the pre-registered rule), so the interval includes threshold choice.
    """
    if a.shape != b.shape:
        raise ValueError("paired bootstrap needs the same images in the same order")
    rng = np.random.default_rng(seed)
    n = a.shape[0]
    deltas = np.empty(resamples)
    for i in range(resamples):
        idx = rng.integers(0, n, n)
        deltas[i] = ods_of(b[idx]) - ods_of(a[idx])
    low, high = np.percentile(deltas, [2.5, 97.5])
    return {"delta": ods_of(b) - ods_of(a), "ci95": [float(low), float(high)], "resamples": resamples,
            "images": n, "ods_a": ods_of(a), "ods_b": ods_of(b)}


def multi_seed_bootstrap(ours: list[np.ndarray], rival: np.ndarray, resamples: int = 1000, seed: int = 0) -> dict:
    """E9 verdict statistic: Δ = mean ODS over our seeds − rival ODS, on the same test images.

    Every resample draws the images once (shared by all seeds and the rival) and re-picks
    the ODS threshold of each seed and of the rival, as pre-registered.
    """
    if not ours:
        raise ValueError("need at least one seed")
    if any(o.shape != rival.shape for o in ours):
        raise ValueError("paired bootstrap needs the same images in the same order")
    rng = np.random.default_rng(seed)
    n = rival.shape[0]
    deltas = np.empty(resamples)
    for i in range(resamples):
        idx = rng.integers(0, n, n)
        deltas[i] = np.mean([ods_of(o[idx]) for o in ours]) - ods_of(rival[idx])
    low, high = np.percentile(deltas, [2.5, 97.5])
    seeds = [float(ods_of(o)) for o in ours]
    rival_ods = float(ods_of(rival))
    return {"delta": float(np.mean(seeds) - rival_ods), "ci95": [float(low), float(high)],
            "seed_ods": seeds, "mean_ods": float(np.mean(seeds)),
            "std_ods": float(np.std(seeds, ddof=1)) if len(seeds) > 1 else 0.0,
            "rival_ods": rival_ods, "resamples": resamples, "images": n, "verdict": verdict(low, high)}


def control_bootstrap(controls: list[np.ndarray], candidate: np.ndarray, resamples: int = 1000, seed: int = 0) -> dict:
    """Wave 1: ΔODS = candidate − mean ODS of its control runs (same recipe, several seeds).

    The mirror image of :func:`multi_seed_bootstrap`: the images are drawn once per resample
    and every run re-picks its own ODS threshold. ``control_spread`` is how far the controls
    are from each other, i.e. how much the score moves when nothing changes but the seed.
    """
    flipped = multi_seed_bootstrap(controls, candidate, resamples, seed)
    low, high = flipped["ci95"]
    return {"delta": -flipped["delta"], "ci95": [-high, -low], "ods_candidate": flipped["rival_ods"],
            "ods_controls": flipped["seed_ods"], "control_spread": max(flipped["seed_ods"]) - min(flipped["seed_ods"]),
            "resamples": resamples, "images": flipped["images"]}


def verdict(low: float, high: float) -> str:
    """Pre-registered wording: the 95 % interval entirely above 0, entirely below 0, or straddling it."""
    if low > 0:
        return "supera"
    if high < 0:
        return "pierde"
    return "empate"


def crispness(probability: np.ndarray, nms: np.ndarray) -> float:
    """AC for one image: Σ map after NMS / Σ raw map (1 = already one pixel wide)."""
    total = float(probability.sum())
    return float(nms.sum()) / total if total > 0 else 1.0
