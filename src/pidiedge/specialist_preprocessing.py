"""Versioned, local RGB guidance: no per-image or per-tile normalization."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import math

import cv2
import numpy as np


PREPROCESSING_ID = "neural-edge-specialists-guidance-v2"
MODES = ("sobel", "scharr", "laplacian", "combined", "rgb")
HALO = 8


@dataclass(frozen=True)
class GuideSpec:
    operator: str
    gaussian_sigma: float
    gaussian_kernel: int
    derivative_kernel: int
    derivative_scale: float


# Gaussian smoothing is applied to the guidance branch only, never source RGB.
# Derivative scale normalizes the positive lobe gain of each 3x3 kernel.
SPECS = {
    "sobel": GuideSpec("sobel", 0.6, 5, 3, 1.0 / 4.0),
    "scharr": GuideSpec("scharr", 0.8, 7, -1, 1.0 / 16.0),
    "laplacian": GuideSpec("laplacian", 1.2, 9, 3, 1.0 / 8.0),
}


def raw_response(rgb: np.ndarray, spec: GuideSpec, *, smooth: bool = True) -> np.ndarray:
    value = np.asarray(rgb, dtype=np.float32)
    if smooth:
        value = cv2.GaussianBlur(
            value, (spec.gaussian_kernel,) * 2, spec.gaussian_sigma,
            sigmaY=spec.gaussian_sigma, borderType=cv2.BORDER_REFLECT_101,
        )
    if spec.operator == "laplacian":
        lap = cv2.Laplacian(
            value, cv2.CV_32F, ksize=spec.derivative_kernel,
            scale=spec.derivative_scale, delta=0, borderType=cv2.BORDER_REFLECT_101,
        )
        # Magnitude, not signed zero crossings. The contract states this explicitly.
        return np.sqrt(np.maximum(np.square(lap).mean(axis=2), 0))
    operator = cv2.Scharr if spec.operator == "scharr" else cv2.Sobel
    kwargs = {} if spec.operator == "scharr" else {"ksize": spec.derivative_kernel}
    dx = operator(value, cv2.CV_32F, 1, 0, scale=spec.derivative_scale,
                  delta=0, borderType=cv2.BORDER_REFLECT_101, **kwargs)
    dy = operator(value, cv2.CV_32F, 0, 1, scale=spec.derivative_scale,
                  delta=0, borderType=cv2.BORDER_REFLECT_101, **kwargs)
    return np.sqrt(np.maximum((dx * dx + dy * dy).mean(axis=2), 0))


@lru_cache(maxsize=6)
def reference_gain(operator: str, smooth: bool = True) -> float:
    """Fixed analytical-fixture scale, never estimated from the user's image."""
    step = np.zeros((64, 128, 3), np.float32)
    step[:, 64:] = 1.0
    return max(float(raw_response(step, SPECS[operator], smooth=smooth).max()), 1e-6)


def input_channels(mode: str) -> tuple[str, ...]:
    if mode not in MODES:
        raise ValueError(f"Unknown specialist mode: {mode}")
    names = ("sobel", "scharr", "laplacian") if mode == "combined" else (() if mode == "rgb" else (mode,))
    return ("R", "G", "B", *(f"{name}_rgb" for name in names))


def build_features(image_bgr: np.ndarray, mode: str) -> tuple[np.ndarray, np.ndarray]:
    channels = input_channels(mode)
    if image_bgr.dtype != np.uint8 or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("Expected uint8 BGR HxWx3")
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    names = [name.removesuffix("_rgb") for name in channels[3:]]
    guides = [np.clip(raw_response(rgb, SPECS[name]) / reference_gain(name), 0, 1) for name in names]
    if guides:
        stacked = np.stack(guides, axis=2)
        features = np.concatenate((rgb, stacked), axis=2)
        support = stacked.max(axis=2)
    else:
        features, support = rgb, np.ones(rgb.shape[:2], np.float32)
    return np.ascontiguousarray(features.transpose(2, 0, 1)), support.astype(np.float32)


def contract(mode: str) -> dict[str, object]:
    channels = input_channels(mode)
    names = [name.removesuffix("_rgb") for name in channels[3:]]
    return {
        "preprocessing_id": PREPROCESSING_ID,
        "mode": mode,
        "input_channels": list(channels),
        "color": "RGB", "layout": "NCHW", "range": [0.0, 1.0],
        "source_dtype": "uint8", "border": "REFLECT_101", "delta": 0,
        "normalization": "fixed-unit-achromatic-step-response-v1",
        "rgb_prefiltered": False,
        "guides": {name: {**asdict(SPECS[name]), "response_divisor": reference_gain(name),
                          "representation": "rgb-rms-magnitude"} for name in names},
        "training_feature_halo": HALO,
        "inference_features": "build on full image before neural tiling, or use >=8px feature halo",
    }


def noise_probe() -> dict[str, object]:
    """Deterministic sanity check, NOT a real-image accuracy benchmark."""
    rng = np.random.default_rng(20261017)
    flat = np.full((192, 192, 3), 0.5, np.float32)
    noisy = np.clip(flat + rng.normal(0, 0.015, flat.shape), 0, 1).astype(np.float32)
    result = {}
    for name, spec in SPECS.items():
        raw = raw_response(noisy, spec, smooth=False)[HALO:-HALO, HALO:-HALO] / reference_gain(name, False)
        filtered = raw_response(noisy, spec)[HALO:-HALO, HALO:-HALO] / reference_gain(name)
        raw_rms = float(np.sqrt(np.mean(raw * raw)))
        filtered_rms = float(np.sqrt(np.mean(filtered * filtered)))
        result[name] = {"unfiltered_normalized_rms": raw_rms,
                        "filtered_normalized_rms": filtered_rms,
                        "noise_reduction_fraction": 1.0 - filtered_rms / raw_rms,
                        "unit_step_divisor": reference_gain(name)}
    return {"fixture": "flat RGB 0.5 + Gaussian sigma 0.015; equal unit-step gain",
            "seed": 20261017, "operators": result}


def thin_probability(probability: np.ndarray, image_bgr: np.ndarray) -> np.ndarray:
    """Common RGB-vector NMS for model selection, with no operator support veto."""
    value = cv2.GaussianBlur(image_bgr.astype(np.float32) / 255, (0, 0), 0.8)
    dx = cv2.Sobel(value, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(value, cv2.CV_32F, 0, 1)
    theta = 0.5 * np.arctan2(2 * (dx * dy).sum(2), (dx * dx - dy * dy).sum(2))
    yy, xx = np.indices(probability.shape, dtype=np.float32)
    a = cv2.remap(probability, xx + np.cos(theta), yy + np.sin(theta), cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_REFLECT_101)
    b = cv2.remap(probability, xx - np.cos(theta), yy - np.sin(theta), cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_REFLECT_101)
    return np.where((probability >= a) & (probability > b), probability, 0).astype(np.float32)


def hysteresis(nms: np.ndarray, threshold: float, weak_ratio: float = 0.5) -> np.ndarray:
    weak = (nms > 0) & (nms >= threshold * weak_ratio)
    count, labels = cv2.connectedComponents(weak.astype(np.uint8), connectivity=8)
    keep = np.zeros(count, bool)
    keep[np.unique(labels[(nms > 0) & (nms >= threshold)])] = True
    keep[0] = False
    return keep[labels]
