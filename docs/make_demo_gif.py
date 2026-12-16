"""Build a looping GIF from the PNG frames exported by demo.html (?export=1&post=1).

Usage: python make_demo_gif.py FRAMES_DIR OUT.gif [FPS]
"""
import sys
from pathlib import Path

from PIL import Image


def main(folder: str, out: str, fps: int = 8) -> None:
    paths = sorted(Path(folder).glob("*.png"))
    if not paths:
        raise SystemExit("no frames")
    frames = [Image.open(p).convert("RGB") for p in paths]
    sample = frames[:: max(1, len(frames) // 16)]
    montage = Image.new("RGB", (frames[0].width, frames[0].height * len(sample)))
    for i, frame in enumerate(sample):
        montage.paste(frame, (0, i * frame.height))
    palette = montage.quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    quantized = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    quantized[0].save(out, save_all=True, append_images=quantized[1:], duration=int(1000 / fps),
                      loop=0, optimize=True, disposal=1)
    print(f"{len(frames)} frames -> {out} ({Path(out).stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8)
