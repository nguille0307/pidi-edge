"""Assemble the static Hugging Face Space: the page plus the released weights exported to ONNX.

Run from the repository root once the released weights are in weights/ (needs onnx and onnxruntime):

    python space_web/build_web.py ../pidi-edge-space

Each checkpoint's SHA-256 is checked against experiments/neural_edge_pidi/test/weights.json, and each
exported model must give the same map as the PyTorch one at two image sizes.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import onnxruntime
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))

from pidiedge.pidi_edge import build_pidi_edge, reparameterize  # noqa: E402


class Exported(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model.forward_export(x)


def export(checkpoint: Path, target: Path) -> float:
    """Write the ONNX file and return its largest difference from PyTorch."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = build_pidi_edge(state["variant"], **state["overrides"])
    model.load_state_dict(state["model"])
    model = reparameterize(model.eval()).eval()
    with torch.inference_mode():
        torch.onnx.export(Exported(model), (torch.rand(1, 3, 320, 320),), str(target), input_names=["x"],
                          output_names=["y"], dynamic_axes={"x": {2: "h", 3: "w"}, "y": {2: "h", 3: "w"}},
                          opset_version=18, dynamo=False)
        session = onnxruntime.InferenceSession(str(target), providers=["CPUExecutionProvider"])
        worst = 0.0
        for height, width in ((304, 456), (512, 256)):
            x = torch.rand(1, 3, height, width, generator=torch.Generator().manual_seed(0))
            worst = max(worst, float(np.abs(session.run(None, {"x": x.numpy()})[0] - model(x).numpy()).max()))
    return worst


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name in ("index.html", "worker.js", "README.md"):
        shutil.copy2(HERE / name, out / name)
    shutil.copytree(ROOT / "space/examples", out / "examples", dirs_exist_ok=True)
    (out / "models").mkdir(exist_ok=True)
    manifest = json.loads((ROOT / "experiments/neural_edge_pidi/test/weights.json").read_text(encoding="utf-8"))
    for key in json.loads((ROOT / "space/models.json").read_text(encoding="utf-8")).values():
        source = ROOT / "weights" / f"{key}.pt"
        if hashlib.sha256(source.read_bytes()).hexdigest() != manifest[key]["sha256"]:
            raise SystemExit(f"{source} does not match test/weights.json")
        difference = export(source, out / "models" / f"{key}.onnx")
        print(f"{key}: largest difference from PyTorch {difference:.1e}")
        if difference > 1e-4:
            raise SystemExit(f"{key}: the exported model does not match")
    # Hugging Face stores binary files as LFS
    (out / ".gitattributes").write_text("*.onnx filter=lfs diff=lfs merge=lfs -text\n"
                                        "*.jpg filter=lfs diff=lfs merge=lfs -text\n", encoding="utf-8")
    print(f"Space ready in {out}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]).resolve())
