"""PiDi-Edge demo Space: run the released checkpoints on any image (CPU)."""
import json
import time
from functools import lru_cache
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch

from pidi_edge import build_pidi_edge, reparameterize

HERE = Path(__file__).resolve().parent
MODELS: dict[str, str] = json.loads((HERE / "models.json").read_text(encoding="utf-8"))
REPO_URL = "https://github.com/nguille0307/pidi-edge"
RESULTS = (HERE / "README.md").read_text(encoding="utf-8").split("## What to expect", 1)[1].split("Example images", 1)[0]
torch.set_num_threads(max(1, torch.get_num_threads()))


@lru_cache(maxsize=len(MODELS))
def load(key: str) -> tuple[torch.nn.Module, int]:
    """Checkpoint → model in its deploy (reparameterized) form, plus its parameter count."""
    state = torch.load(HERE / "weights" / f"{key}.pt", map_location="cpu", weights_only=False)
    model = build_pidi_edge(state["variant"], **state["overrides"])
    model.load_state_dict(state["model"])
    model = reparameterize(model.eval())
    return model, sum(p.numel() for p in model.parameters())


def thin(probability: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """Non-maximum suppression along the image-gradient normal (same rule as the evaluator)."""
    value = cv2.GaussianBlur(rgb.astype(np.float32) / 255, (0, 0), 0.8)
    dx = cv2.Sobel(value, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(value, cv2.CV_32F, 0, 1)
    theta = 0.5 * np.arctan2(2 * (dx * dy).sum(2), (dx * dx - dy * dy).sum(2))
    yy, xx = np.indices(probability.shape, dtype=np.float32)
    a = cv2.remap(probability, xx + np.cos(theta), yy + np.sin(theta), cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_REFLECT_101)
    b = cv2.remap(probability, xx - np.cos(theta), yy - np.sin(theta), cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_REFLECT_101)
    return np.where((probability >= a) & (probability > b), probability, 0).astype(np.float32)


@torch.inference_mode()
def detect(image: np.ndarray | None, label: str, max_side: int, thinning: bool, threshold: float):
    if image is None:
        raise gr.Error("Upload an image first.")
    rgb = np.ascontiguousarray(image[..., :3])
    scale = max_side / max(rgb.shape[:2])
    if scale < 1:
        rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    model, params = load(MODELS[label])
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float().div_(255.0)[None]
    start = time.perf_counter()
    probability = model(tensor)[0, 0].numpy()
    elapsed = (time.perf_counter() - start) * 1000
    if thinning:
        probability = thin(probability, rgb)
    if threshold > 0:
        probability = (probability >= threshold).astype(np.float32)
    edges = (255 * (1 - probability)).clip(0, 255).astype(np.uint8)  # dark edges on white
    info = (f"**{label}** · {params:,} parameters (deploy form) · input {rgb.shape[1]}×{rgb.shape[0]} · "
            f"{elapsed:.0f} ms on this CPU")
    return edges, info


with gr.Blocks(title="PiDi-Edge") as demo:
    gr.Markdown(
        "# PiDi-Edge\n"
        "Lightweight edge detectors with exactly the architecture and cost of PiDiNet-Tiny / -Small / PiDiNet, "
        "trained with per-dataset recipes. The *BSDS recipe* models follow object contours; the *BIPED recipe* "
        "models mark every visible edge, texture included. Weights are the first training seed of each model "
        f"(not hand-picked). Code, pre-registration and every reported number: [{REPO_URL}]({REPO_URL}) "
        "(private until the work is finished)."
    )
    with gr.Accordion("Which model should I use, and how good is it?", open=False):
        gr.Markdown(RESULTS)
    with gr.Row():
        with gr.Column():
            image = gr.Image(label="Image", type="numpy", image_mode="RGB")
            label = gr.Dropdown(list(MODELS), value=list(MODELS)[0], label="Model")
            max_side = gr.Slider(256, 1600, value=1024, step=32, label="Resize longest side to (px)")
            thinning = gr.Checkbox(value=False, label="Thin edges (non-maximum suppression)")
            threshold = gr.Slider(0, 0.95, value=0, step=0.05, label="Binary threshold (0 = soft map)")
            run = gr.Button("Detect edges", variant="primary")
        with gr.Column():
            edges = gr.Image(label="Edges", type="numpy", format="png")
            info = gr.Markdown()
    inputs = [image, label, max_side, thinning, threshold]
    gr.Examples([[str(p), list(MODELS)[0], 1024, False, 0] for p in sorted((HERE / "examples").glob("*.jpg"))],
                inputs=inputs, outputs=[edges, info], fn=detect, cache_examples=False)
    run.click(detect, inputs, [edges, info])

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft())
