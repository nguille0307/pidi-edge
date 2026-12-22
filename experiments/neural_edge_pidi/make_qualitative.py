"""Edge maps for the qualitative figure of the paper (raw fused maps, no thresholding or NMS).

    python experiments/neural_edge_pidi/make_qualitative.py <weights folder> <demo photos folder> <output folder>

Needs the official PiDiNet and TEED repositories under datasets/baselines/ (not redistributed). Each rival
runs with its own published test pipeline, as in the benchmark. The photos are the two landscape example
images of the demo; no other image was tried.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import manage  # noqa: E402  (also puts src/ on the path)
from pidiedge.pidi_edge import build_pidi_edge, reparameterize  # noqa: E402
from pidiedge.pidi_train import predict_probability  # noqa: E402

weights, examples, out = map(Path, sys.argv[1:4])
out.mkdir(parents=True, exist_ok=True)


def ours(name):
    state = torch.load(weights / f"{name}.pt", map_location="cpu", weights_only=True)
    model = build_pidi_edge(state["variant"], **state["overrides"])
    model.load_state_dict(state["model"])
    model = reparameterize(model.eval())
    return lambda image: np.round(predict_probability(model, image) * 255).astype(np.uint8)


with torch.no_grad():
    runs = {"nano_bsds": ours("bsds_nano_s0"), "nano_biped": ours("biped_nano_s0")}
    pidinet, _ = manage._rival_runner("pidinet-tiny")
    runs["pidinet_tiny"] = lambda image: pidinet(image, "uded29")
    photos = {n: cv2.imread(str(examples / f"{n}.jpg")) for n in ("coffee", "chelsea")}
    maps = {(n, m): run(p) for n, p in photos.items() for m, run in runs.items()}
    teed, _ = manage._rival_runner("teed")  # loaded last: both rival repositories have a module called utils
    maps |= {(n, "teed"): teed(p, "uded29") for n, p in photos.items()}
for name, photo in photos.items():
    cv2.imwrite(str(out / f"{name}_input.jpg"), photo, [cv2.IMWRITE_JPEG_QUALITY, 88])
for (name, model), edge in maps.items():
    cv2.imwrite(str(out / f"{name}_{model}.png"), 255 - edge, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    print(name, model, edge.shape, int(edge.max()))
