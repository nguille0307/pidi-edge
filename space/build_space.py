"""Assemble a deployable Hugging Face Space folder from this repository.

Run from the repository root once the released weights are in weights/:

    python space/build_space.py ../pidi-edge-space

Each checkpoint's SHA-256 is checked against experiments/neural_edge_pidi/test/weights.json.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name in ("app.py", "requirements.txt", "README.md", "models.json"):
        shutil.copy2(HERE / name, out / name)
    shutil.copytree(HERE / "examples", out / "examples", dirs_exist_ok=True)
    shutil.copy2(ROOT / "src/pidiedge/pidi_edge.py", out / "pidi_edge.py")
    manifest = json.loads((ROOT / "experiments/neural_edge_pidi/test/weights.json").read_text(encoding="utf-8"))
    (out / "weights").mkdir(exist_ok=True)
    for key in json.loads((HERE / "models.json").read_text(encoding="utf-8")).values():
        source = ROOT / "weights" / f"{key}.pt"
        if hashlib.sha256(source.read_bytes()).hexdigest() != manifest[key]["sha256"]:
            raise SystemExit(f"{source} does not match test/weights.json")
        shutil.copy2(source, out / "weights" / source.name)
    (out / ".gitattributes").write_text("*.pt filter=lfs diff=lfs merge=lfs -text\n"
                                        "*.jpg filter=lfs diff=lfs merge=lfs -text\n", encoding="utf-8")
    print(f"Space ready in {out}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]).resolve())
