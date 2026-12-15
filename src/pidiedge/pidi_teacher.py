"""E5 · offline teacher maps from DiffusionEdge for the training images.

DiffusionEdge (Ye et al., AAAI 2024, Apache-2.0) runs once on Colab over the frozen
BIPEDv2/BSDS500 *train* images (never validation or test) with its official BSDS and
BIPED checkpoints. Its maps are stored as 8-bit PNGs in a pack keyed by pair name, with
a manifest of SHA-256s; training attaches them to the pairs as a soft target.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np

PACK_VERSION = "diffusionedge-teacher-v1"
PACK_NAME = f"{PACK_VERSION}.zip"
REPO_URL = "https://github.com/GuHuangAI/DiffusionEdge"
REPO_COMMIT = "b03617e84b79336fd1f4d650105580e026ab26a7"
WEIGHTS_URL = "https://github.com/GuHuangAI/DiffusionEdge/releases/download/v1.1/"
WEIGHTS = {"bsds": "bsds.pt", "biped": "biped.pt", "vae": "first_stage_total_320.pt"}
SAMPLING_STEPS = 1


def write_inputs(pairs: list, folder: Path) -> dict[str, str]:
    """Write each pair's image as ``<name>.png`` (lossless) for DiffusionEdge's demo.py."""
    folder.mkdir(parents=True, exist_ok=True)
    digests = {}
    for pair in pairs:
        data = cv2.imencode(".png", pair.image_bgr)[1].tobytes()
        (folder / f"{pair.name}.png").write_bytes(data)
        digests[pair.name] = hashlib.sha256(data).hexdigest()
    return digests


def _read_map(path: Path, shape: tuple[int, int]) -> tuple[np.ndarray, bool]:
    value = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if value is None:
        raise FileNotFoundError(f"missing teacher map {path}")
    resized = value.shape != shape
    if resized:
        value = cv2.resize(value, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    return value, resized


def pack(sets: dict[str, tuple[list, Path]], out_zip: Path, meta: dict) -> dict:
    """Pack ``{set: (pairs, demo_output_dir)}`` into ``out_zip``; refuses inverted maps."""
    manifest, stats = {}, {}
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_STORED) as z:
        for set_name, (pairs, folder) in sets.items():
            means, soft, resized = [], [], 0
            for pair in pairs:
                value, was_resized = _read_map(Path(folder) / f"{pair.name}.png", pair.truth.shape)
                resized += was_resized
                data = cv2.imencode(".png", value)[1].tobytes()
                z.writestr(f"teacher/{pair.name}.png", data)
                manifest[pair.name] = {"set": set_name, "sha256": hashlib.sha256(data).hexdigest()}
                unit = value / 255.0
                means.append(float(unit.mean()))
                soft.append(float(((unit > 0.05) & (unit < 0.95)).mean()))
            stats[set_name] = {"maps": len(pairs), "mean": round(float(np.mean(means)), 4),
                               "soft_fraction": round(float(np.mean(soft)), 4), "resized": resized}
            if stats[set_name]["mean"] > 0.5:
                raise ValueError(f"{set_name} teacher maps look inverted (mean {stats[set_name]['mean']})")
        report = {"version": PACK_VERSION, **meta, "sets": stats}
        z.writestr("manifest.json", json.dumps({"report": report, "maps": manifest}, indent=1, sort_keys=True))
    return report


def attach(pairs: list, pack_zip: Path) -> list:
    """Return the pairs with ``teacher`` set from the pack, each map checked by SHA-256."""
    with zipfile.ZipFile(pack_zip) as z:
        manifest = json.loads(z.read("manifest.json"))
        if manifest["report"]["version"] != PACK_VERSION:
            raise ValueError("unknown teacher pack version")
        out = []
        for pair in pairs:
            entry = manifest["maps"].get(pair.name)
            if entry is None:
                raise KeyError(f"no teacher map for {pair.name}")
            data = z.read(f"teacher/{pair.name}.png")
            if hashlib.sha256(data).hexdigest() != entry["sha256"]:
                raise ValueError(f"teacher map hash mismatch: {pair.name}")
            value = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
            if value.shape != pair.truth.shape:
                raise ValueError(f"teacher/label size differ: {pair.name}")
            out.append(dataclasses.replace(pair, teacher=(value / 255.0).astype(np.float16)))
    return out


def report_of(pack_zip: Path) -> dict:
    with zipfile.ZipFile(pack_zip) as z:
        return json.loads(z.read("manifest.json"))["report"]


__all__ = ["PACK_NAME", "PACK_VERSION", "REPO_COMMIT", "REPO_URL", "SAMPLING_STEPS", "WEIGHTS", "WEIGHTS_URL",
           "attach", "pack", "report_of", "write_inputs"]
