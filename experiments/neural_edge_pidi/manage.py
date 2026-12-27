"""PiDi-Edge experiment manager.

Each phase adds its own commands; nothing runs before it is designed.

Phase 0 · environment
    python manage.py env              # interpreter, packages, Kaggle CLI and inputs
    python manage.py profile          # params, GMAC and CPU latency vs the Union ResU-Net

Phase 1 · data
    python manage.py data-biped       # freeze the v8/v9 manifests into splits/biped/ (hash-checked)
    python manage.py data-bsds        # BSDS500 consensus labels + manifests into splits/bsds500/
    python manage.py build-distill    # freeze code/ and generate kernels/distill/
    python manage.py smoke-distill    # run the distillation kernel locally on CPU with 2 images
    python manage.py upload-code      # create/version the private Kaggle code dataset
    python manage.py launch distill   # push the distillation kernel to a T4 (refuses duplicates)
    python manage.py status distill
    python manage.py fetch distill    # download + verify outputs into runs/neural_edge_pidi/distill/

Phase 3 preview · CPU pilot (same budget for every variant; not the final training)
    python manage.py pilot-union                 # Union 512 on the 40 BIPED val images + 2 demo photos
    python manage.py pilot-train nano|small|base # 400 steps × 8 crops of 320², AdamW + cosine
    python manage.py pilot-report                # latency, tables and plots into runs/.../pilot_cpu/report/
    python manage.py pilot-train small --name small_mix --bsds-mix 0.5   # option 1 (pre-registered in README)
    python manage.py pilot-bsds-val union small small_mix                # BSDS500 validation (test stays closed)

Phase 3 · GPU training on Kaggle (pre-registered in README)
    python manage.py data-biped2                      # BIPEDv2 manifests: same images, v2 labels
    python manage.py data-uded                        # UDED manifest (cross-dataset pseudo-test)
    python manage.py build-train probe                # plans/probe.json + code/ + kernels/train-probe/
    python manage.py smoke-train                      # dry run of the current build on CPU (tiny steps)
    python manage.py upload-code                      # version the private code dataset
    python manage.py launch train-probe               # refuses if build/smoke/upload do not match
    python manage.py fetch-train probe
    python manage.py build-train diag --steps N --amp           # N and AMP from the probe
    python manage.py score-train diag --train-gap               # official metric on the val sets
    python manage.py build-train final --steps N --amp --crisp  # crisp from the diag

Housekeeping
    python manage.py clean            # list disposable files and sizes (dry run)
    python manage.py clean --yes      # delete them; everything listed can be regenerated or re-downloaded
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNS = ROOT / "runs" / "neural_edge_pidi"
SPLITS = HERE / "splits"
CODE = HERE / "code"
KERNELS = HERE / "kernels"

KAGGLE_INPUTS = {
    "biped": "xavysp/biped",
    "bsds500": "balraj98/berkeley-segmentation-dataset-500-bsds500",
    "div2k": "soumikrakshit/div2k-high-resolution-images",
    "flickr2k": "daehoyang/flickr2k",
}

OWNER = "your-kaggle-username"  # set to your own Kaggle user
CODE_DATASET = f"{OWNER}/neural-edge-pidi-code"
TEACHER_KERNEL = f"{OWNER}/neural-edge-v9-512-combined"
KERNEL_SLUGS = {"distill": f"{OWNER}/neural-edge-pidi-distill"}

BIPED_SOURCE = ROOT / "runs/recovered_from_kaggle_20261109/v8_512_source/scharr_resolution_v7_512_source"
BIPED_SHA256 = {
    "train": "ab41ebc1759a6f15c7d526502bdb287e347273c63e6b5404d571a44fd3abff49",
    "validation": "bc7e658c7c54843e3da1e769796562de8aec71a0b18758d93d17666ca6d53b32",
    "test": "913eb26bd0e3b2e4db5a24cae8ab8f83b1f2d321ea7006fe9b60896e5108916f",
}
BSDS_ROOT = ROOT / "datasets" / "bsds500"
BSDS_LABELS = ROOT / "datasets" / "bsds500_consensus"
UNION_CHECKPOINT = ROOT / (
    "runs/neural_edge_v9_res512/combined/output_20261110T015017Z/artifacts/"
    "neural_edge_v9_combined_512/training/diagnostic_state.pt"
)
# Modules the Kaggle kernels need, copied byte-for-byte into code/.
BUNDLE_MODULES = (
    "__init__.py", "profiles.py", "config.py", "conditioning.py", "model.py",
    "specialist_preprocessing.py", "specialist_model.py", "pidi_edge.py", "pidi_data.py",
)
TRAIN_MODULES = ("edge_metrics.py", "pidi_train.py", "pidi_kaggle.py", "pidi_voc.py", "pidi_teacher.py")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dump(value) -> str:
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def kaggle(*args: str, check: bool = True, timeout: int = 1800) -> subprocess.CompletedProcess:
    exe = shutil.which("kaggle")
    if exe is None:
        raise SystemExit("kaggle CLI not found")
    result = subprocess.run([exe, *args], capture_output=True, text=True, timeout=timeout)
    if check and result.returncode != 0:
        raise SystemExit(f"kaggle {' '.join(args)} failed:\n{result.stdout}\n{result.stderr}")
    return result


def command_env(_args: argparse.Namespace) -> int:
    report: dict[str, object] = {"python": sys.version.split()[0], "platform": platform.platform()}
    for module in ("torch", "numpy", "cv2", "onnx", "onnxruntime", "yaml", "pytest"):
        try:
            report[module] = __import__(module).__version__
        except Exception as error:  # noqa: BLE001 - report every missing package
            report[module] = f"MISSING ({error.__class__.__name__})"
    kaggle = shutil.which("kaggle")
    report["kaggle_cli"] = kaggle is not None
    if kaggle:
        for name, ref in KAGGLE_INPUTS.items():
            result = subprocess.run(
                [kaggle, "datasets", "files", ref, "--page-size", "1"],
                capture_output=True, text=True, timeout=120,
            )
            report[f"kaggle:{name}"] = "ok" if result.returncode == 0 else "unreachable"
    print(json.dumps(report, indent=2))
    return 0 if all("MISSING" not in str(v) for v in report.values()) else 1


def _latency_ms(path: Path, channels: int, size: int, repeats: int) -> float:
    import numpy as np
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    sample = np.random.default_rng(0).random((1, channels, size, size), dtype=np.float32)
    for _ in range(2):
        session.run(None, {name: sample})
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        session.run(None, {name: sample})
        times.append(time.perf_counter() - start)
    return 1000 * float(np.median(times))


def command_profile(args: argparse.Namespace) -> int:
    import onnxruntime as ort
    import torch

    from pidiedge.model import NeuralEdgeResUNet
    from pidiedge.pidi_edge import (
        build_pidi_edge, count_conv_macs, count_parameters, reparameterize,
    )

    class ExportWrapper(torch.nn.Module):
        def __init__(self, model: torch.nn.Module) -> None:
            super().__init__()
            self.model = model

        def forward(self, value: torch.Tensor) -> torch.Tensor:
            return self.model.forward_export(value)

    torch.manual_seed(0)
    candidates: list[tuple[str, torch.nn.Module, int]] = [
        ("union_resunet", NeuralEdgeResUNet((32, 64, 128, 256), residual_blocks=2), 6),
    ]
    for variant in ("nano", "small", "base"):
        candidates.append((f"pidi_{variant}", reparameterize(build_pidi_edge(variant)), 3))

    size = args.size
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, model, channels in candidates:
            model.eval()
            params = count_parameters(model)
            macs = count_conv_macs(model, size, size, channels)
            path = Path(tmp) / f"{name}.onnx"
            sample = torch.rand(1, channels, size, size)
            torch.onnx.export(
                ExportWrapper(model), (sample,), str(path),
                input_names=["input"], output_names=["edge_probability"],
                dynamic_axes={"input": {2: "h", 3: "w"}, "edge_probability": {2: "h", 3: "w"}},
                opset_version=18, dynamo=False,
            )
            latency = _latency_ms(path, channels, size, args.repeats)
            rows.append({
                "model": name, "params": params, "gmac_per_tile": round(macs / 1e9, 2),
                "ms_per_tile": round(latency, 1),
            })
            print(f"{name:15s} params={params:>9,d}  GMAC={macs/1e9:7.2f}  {latency:8.1f} ms/tile")
    base = rows[0]["ms_per_tile"]
    for row in rows:
        row["speedup_vs_union"] = round(base / row["ms_per_tile"], 1)
    report = {
        "tile": size, "repeats": args.repeats, "onnxruntime": ort.__version__,
        "torch": torch.__version__, "platform": platform.platform(),
        "processor": platform.processor(), "weights": "random (latency only)", "rows": rows,
    }
    RUNS.mkdir(parents=True, exist_ok=True)
    out = RUNS / "profile_phase0.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"saved {out}")
    return 0


# ---------------------------------------------------------------- phase 1 · data


def command_data_biped(_args: argparse.Namespace) -> int:
    """Reuse Union's exact manifests so PiDi-Edge is compared on identical data."""
    target = SPLITS / "biped"
    target.mkdir(parents=True, exist_ok=True)
    report = {}
    for split, expected in BIPED_SHA256.items():
        source = BIPED_SOURCE / f"{split}.jsonl"
        if sha(source) != expected:
            raise SystemExit(f"{source.name} is not the frozen v8/v9 manifest")
        shutil.copyfile(source, target / f"{split}.jsonl")
        rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line]
        kinds: dict[str, int] = {}
        for row in rows:
            kinds[row["target_kind"]] = kinds.get(row["target_kind"], 0) + 1
        report[split] = {"sha256": expected, "records": len(rows), "by_kind": kinds}
    (target / "SUMMARY.json").write_text(dump(report), encoding="utf-8")
    print(dump(report))
    return 0


def command_data_bsds(args: argparse.Namespace) -> int:
    from pidiedge import pidi_data as pd

    if not (BSDS_ROOT / "images" / "train").exists():
        raise SystemExit(
            f"BSDS500 not found in {BSDS_ROOT}. Download it with:\n"
            f"  kaggle datasets download {pd.BSDS_REF} -p datasets/bsds500 --unzip"
        )
    manifests = pd.build_bsds_manifests(BSDS_ROOT, BSDS_LABELS, eta=args.eta)
    audit = pd.split_audit(manifests)
    target = SPLITS / "bsds500"
    summary: dict[str, object] = {"eta": args.eta, "consensus_version": pd.CONSENSUS_VERSION, "audit": audit}
    for split, records in manifests.items():
        summary[f"{split}_sha256"] = pd.write_jsonl(target / f"{split}.jsonl", records)
        if split != "test":
            annotators: dict[str, int] = {}
            for record in records:
                annotators[str(record["annotators"])] = annotators.get(str(record["annotators"]), 0) + 1
            summary[split] = {
                "records": len(records),
                "annotators": dict(sorted(annotators.items())),
                "mean_edge_fraction": round(sum(r["edge_fraction"] for r in records) / len(records), 5),
                "mean_ignored_fraction": round(sum(r["ignored_fraction"] for r in records) / len(records), 5),
            }
        else:
            summary[split] = {"records": len(records), "decoded": False}
    (target / "SUMMARY.json").write_text(dump(summary), encoding="utf-8")
    print(dump(summary))
    return 0


DISTILL_RUN = '''"""PiDi-Edge · phase 1 · Union 512 distillation over Flickr2K

Private Kaggle T4 script, no internet. Code comes from the private dataset
{code_dataset}; the teacher is the Union 512 checkpoint in the output of
{teacher_kernel}, accepted only by SHA-256. Generated by manage.py build-distill.

Each Flickr2K photo is resized to a 1280 px long side (Union's training
resolution) and labelled with Union's soft probability, stored as an 8-bit PNG.
"""
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

EXPECTED_CODE_MANIFEST_SHA256 = "{code_sha}"
INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
MIN_IMAGES = 2600


def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_code(root):
    hits = [p.parent for p in root.rglob("CODE_SHA256.json") if sha(p) == EXPECTED_CODE_MANIFEST_SHA256]
    if len(hits) != 1:
        raise RuntimeError(f"Expected exactly one code dataset with the frozen manifest, found {{len(hits)}}")
    code = hits[0]
    for name, expected in json.loads((code / "CODE_SHA256.json").read_text()).items():
        if sha(code / name) != expected:
            raise RuntimeError(f"Code dataset integrity failure: {{name}}")
    return code


def find_teacher(root, expected):
    hits = {{sha(p): p for p in root.rglob("*.pt")}}
    if expected not in hits:
        raise RuntimeError("Union 512 checkpoint not found among the kernel inputs")
    return hits[expected]


def environment(device):
    import cv2, numpy, torch
    info = dict(python=sys.version, platform=platform.platform(), torch=torch.__version__,
                cuda=torch.version.cuda, numpy=numpy.__version__, opencv=cv2.__version__,
                gpu=torch.cuda.get_device_name(0) if device == "cuda" else None, device=device,
                code_manifest_sha256=EXPECTED_CODE_MANIFEST_SHA256, entry_sha256=sha(Path(__file__)))
    try:
        info["pip_freeze"] = subprocess.run([sys.executable, "-m", "pip", "list", "--format=freeze"],
                                            capture_output=True, text=True, timeout=120).stdout.splitlines()
    except Exception as exc:
        info["pip_freeze_error"] = type(exc).__name__
    return info


def main(input_root=INPUT, work=WORK, device="cuda", min_images=MIN_IMAGES):
    code = find_code(input_root)
    payload = work / "source_pidi"
    if payload.exists():
        shutil.rmtree(payload)
    shutil.copytree(code, payload)
    sys.path.insert(0, str(payload))
    import cv2
    import numpy as np
    import torch
    import pidiedge.pidi_data as pd
    if not Path(pd.__file__).resolve().is_relative_to(payload.resolve()):
        raise RuntimeError("pidi_data was not imported from the frozen code")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("This kernel needs the T4 GPU")
    out = work / "distill"
    (out / "targets").mkdir(parents=True, exist_ok=True)
    (out / "environment.json").write_text(json.dumps(environment(device), indent=2))
    teacher = find_teacher(input_root, pd.UNION_CHECKPOINT_SHA256)
    model = pd.load_union_teacher(teacher, device)
    images = sorted(p for p in input_root.rglob("*.png") if p.parent.name == "Flickr2K")
    if len(images) < min_images:
        raise RuntimeError(f"Found {{len(images)}} Flickr2K images, expected at least {{min_images}}")
    records, start = [], time.time()
    for index, path in enumerate(images):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None or image.dtype != np.uint8:
            raise RuntimeError(f"Unreadable image {{path.name}}")
        resized = np.ascontiguousarray(pd.resize_long_side(image))
        probability = pd.teacher_probability(model, resized, device, batch=8)
        relpath = f"targets/{{path.stem}}.png"
        if not cv2.imwrite(str(out / relpath), pd.encode_unit(probability)):
            raise RuntimeError(f"Could not write {{relpath}}")
        records.append(pd.distillation_record(
            f"Flickr2K/{{path.name}}", sha(path), resized.shape[:2],
            hashlib.sha256(resized.tobytes()).hexdigest(), relpath, sha(out / relpath), probability))
        if (index + 1) % 100 == 0 or index + 1 == len(images):
            print(f"{{index + 1}}/{{len(images)}} images, {{time.time() - start:.0f}} s", flush=True)
    manifest_sha = pd.write_jsonl(out / "distill_train.jsonl", records)
    summary = dict(
        images=len(records), seconds=round(time.time() - start, 1), manifest_sha256=manifest_sha,
        teacher_checkpoint_sha256=pd.UNION_CHECKPOINT_SHA256, teacher_version=pd.TEACHER_VERSION,
        long_side=pd.DISTILL_LONG_SIDE,
        mean_probability=round(sum(r["mean_probability"] for r in records) / len(records), 6),
        mean_coverage_at_0_5=round(sum(r["coverage_at_0_5"] for r in records) / len(records), 6),
        mean_coverage_at_0_85=round(sum(r["coverage_at_0_85"] for r in records) / len(records), 6),
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    sums = {{p.relative_to(out).as_posix(): sha(p) for p in sorted(out.rglob("*")) if p.is_file()}}
    (out / "SHA256SUMS.json").write_text(json.dumps(sums, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
'''


def _launched(kind: str) -> bool:
    return (RUNS / kind / "launch_attempt.json").exists()


def command_build_distill(_args: argparse.Namespace) -> int:
    if _launched("distill"):
        raise SystemExit("distill was already launched; refusing to rebuild its frozen code")
    for split in ("train", "validation", "test"):
        for track in ("biped", "bsds500"):
            if not (SPLITS / track / f"{split}.jsonl").exists():
                raise SystemExit(f"run data-{track.replace('500', '')} first (missing {track}/{split}.jsonl)")
    if CODE.exists():
        shutil.rmtree(CODE)
    package = CODE / "pidiedge"
    package.mkdir(parents=True)
    for name in BUNDLE_MODULES:
        shutil.copyfile(ROOT / "src" / "pidiedge" / name, package / name)
    shutil.copytree(SPLITS, CODE / "splits")
    files = sorted(p for p in CODE.rglob("*") if p.is_file())
    manifest = {p.relative_to(CODE).as_posix(): sha(p) for p in files}
    (CODE / "CODE_SHA256.json").write_text(dump(manifest), encoding="utf-8")
    code_sha = sha(CODE / "CODE_SHA256.json")
    (CODE / "dataset-metadata.json").write_text(dump({
        "id": CODE_DATASET, "title": "Neural Edge PiDi code",
        "subtitle": "Frozen PiDi-Edge code, splits and Union teacher loader",
        "licenses": [{"name": "other"}],
    }), encoding="utf-8")
    kernel = KERNELS / "distill"
    kernel.mkdir(parents=True, exist_ok=True)
    run = DISTILL_RUN.format(code_sha=code_sha, code_dataset=CODE_DATASET, teacher_kernel=TEACHER_KERNEL)
    compile(run, "run.py", "exec")
    (kernel / "run.py").write_text(run, encoding="utf-8")
    (kernel / "kernel-metadata.json").write_text(dump({
        "id": KERNEL_SLUGS["distill"], "title": "Neural Edge PiDi distill",
        "code_file": "run.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
        "dataset_sources": [KAGGLE_INPUTS["flickr2k"], CODE_DATASET],
        "kernel_sources": [TEACHER_KERNEL], "competition_sources": [], "model_sources": [],
    }), encoding="utf-8")
    report = {"built_at": now(), "code_manifest_sha256": code_sha, "files": len(manifest),
              "run_py_sha256": sha(kernel / "run.py")}
    (HERE / "build_manifest.json").write_text(dump(report), encoding="utf-8")
    print(dump(report))
    return 0


def _load_kernel(kind: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location(f"pidi_kernel_{kind}", KERNELS / kind / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def command_smoke_distill(_args: argparse.Namespace) -> int:
    """Run the generated kernel on CPU against a fake /kaggle/input with 2 images."""
    import cv2

    if not UNION_CHECKPOINT.exists():
        raise SystemExit("Union checkpoint not recovered locally; cannot smoke the teacher")
    kernel = _load_kernel("distill")
    with tempfile.TemporaryDirectory() as tmp:
        inputs, work = Path(tmp) / "input", Path(tmp) / "working"
        shutil.copytree(CODE, inputs / "neural-edge-pidi-code")
        (inputs / "teacher").mkdir(parents=True)
        shutil.copyfile(UNION_CHECKPOINT, inputs / "teacher" / "diagnostic_state.pt")
        flickr = inputs / "flickr2k" / "Flickr2K"
        flickr.mkdir(parents=True)
        for index, name in enumerate(sorted((BSDS_ROOT / "images" / "train").glob("*.jpg"))[:2]):
            image = cv2.imread(str(name))
            image = cv2.resize(image, (image.shape[1] * 4, image.shape[0] * 4))  # force a real downscale
            cv2.imwrite(str(flickr / f"{index + 1:06d}.png"), image)
        start = time.time()
        kernel.main(input_root=inputs, work=work, device="cpu", min_images=2)
        out = work / "distill"
        sums = json.loads((out / "SHA256SUMS.json").read_text())
        bad = [name for name, value in sums.items() if sha(out / name) != value]
        records = [json.loads(l) for l in (out / "distill_train.jsonl").read_text().splitlines()]
        report = {
            "smoke_at": now(), "seconds": round(time.time() - start, 1), "records": len(records),
            "hash_mismatches": bad, "shapes": [[r["height"], r["width"]] for r in records],
            "teacher_ok": all(r["teacher_checkpoint_sha256"] == records[0]["teacher_checkpoint_sha256"] for r in records),
            "code_manifest_sha256": json.loads((HERE / "build_manifest.json").read_text())["code_manifest_sha256"],
        }
    if bad or len(records) != 2 or max(report["shapes"][0]) != 1280:
        raise SystemExit(f"smoke failed: {report}")
    (HERE / "smoke_distill.json").write_text(dump(report), encoding="utf-8")
    print(dump(report))
    return 0


def command_upload_code(_args: argparse.Namespace) -> int:
    if not (CODE / "CODE_SHA256.json").exists():
        raise SystemExit("run build-distill first")
    built = json.loads((HERE / "build_manifest.json").read_text())
    smoke = HERE / (f"smoke_train_{built['kind']}.json" if "kind" in built else "smoke_distill.json")
    if not smoke.exists() or json.loads(smoke.read_text())["code_manifest_sha256"] != built["code_manifest_sha256"]:
        raise SystemExit(f"{smoke.stem} has not passed on this exact build")
    exists = kaggle("datasets", "status", CODE_DATASET, check=False).returncode == 0
    if exists:
        kaggle("datasets", "version", "-p", str(CODE), "-m", f"code {built['code_manifest_sha256'][:12]}",
               "--dir-mode", "zip")
    else:
        kaggle("datasets", "create", "-p", str(CODE), "--dir-mode", "zip")
    (HERE / "uploaded_code.json").write_text(dump({"uploaded_at": now(), "dataset": CODE_DATASET,
                                                    "code_manifest_sha256": built["code_manifest_sha256"]}),
                                              encoding="utf-8")
    print(f"{'versioned' if exists else 'created'} {CODE_DATASET}")
    return 0


def _gpu_quota() -> tuple[float, str]:
    """Remaining weekly GPU hours of the account and when they are renewed (UTC)."""
    text = kaggle("quota", "--format", "json").stdout
    gpu = next(row for row in json.loads(text[text.index("["):]) if row["resource"] == "GPU")  # a notice may come first
    return float(gpu["remaining"].rstrip("h")), gpu["refreshAt"]


def _check_wave1_launch(kind: str, code_sha: str) -> None:
    """Wave 1 only starts with quota for the whole session and after a rehearsal of this exact build."""
    plan = json.loads((PLANS / f"{kind}.json").read_text(encoding="utf-8"))
    remaining, refresh = _gpu_quota()
    if remaining < plan["min_quota_hours"]:
        raise SystemExit(f"{remaining:.2f} h of GPU quota left and {kind} needs {plan['min_quota_hours']} h; "
                         f"it is renewed at {refresh} UTC")
    if kind == "w1":
        done = sorted((TRAIN_RUNS / "w1check").glob("output_*/verification.json"))
        report = json.loads(done[-1].read_text()) if done else {}
        if not report.get("ready_for_full") or report.get("code_manifest_sha256") != code_sha:
            raise SystemExit("the rehearsal of this exact build has not passed: "
                             "launch train-w1check and then fetch-train w1check")


def command_launch(args: argparse.Namespace) -> int:
    built = json.loads((HERE / "build_manifest.json").read_text())
    if args.kind == "train-w1check" and _launched(args.kind):  # a rehearsal can be repeated after a rebuild
        record = RUNS / args.kind / "launch_attempt.json"
        old = json.loads(record.read_text())["build"]["code_manifest_sha256"]
        if old != built["code_manifest_sha256"]:
            record.rename(record.with_name(f"launch_attempt_{old[:12]}.json"))
    if _launched(args.kind):
        raise SystemExit(f"{args.kind} was already launched; see {RUNS / args.kind}")
    if args.kind.startswith("train-") or args.kind == "voc-pack":
        kind = built.get("kind") if args.kind == "voc-pack" else args.kind.removeprefix("train-").removesuffix("check")
        smoke = HERE / f"smoke_train_{kind}.json"
        if built.get("kind") != kind:
            raise SystemExit(f"the current build is {built.get('kind')!r}; run build-train {kind} first")
        if not smoke.exists() or json.loads(smoke.read_text())["code_manifest_sha256"] != built["code_manifest_sha256"]:
            raise SystemExit(f"smoke-train has not passed on this exact build of {kind}")
        uploaded = HERE / "uploaded_code.json"
        if not uploaded.exists() or json.loads(uploaded.read_text())["code_manifest_sha256"] != built["code_manifest_sha256"]:
            raise SystemExit("upload-code has not pushed this exact build to Kaggle")
        for source in json.loads((KERNELS / args.kind / "kernel-metadata.json").read_text())["kernel_sources"]:
            if "COMPLETE" not in kaggle("kernels", "status", source).stdout:
                raise SystemExit(f"{source} has not finished: its output is an input of {args.kind}")
        if args.kind in ("train-w1", "train-w1check"):
            _check_wave1_launch(args.kind.removeprefix("train-"), built["code_manifest_sha256"])
    result = kaggle("kernels", "push", "-p", str(KERNELS / args.kind))
    if "successfully pushed" not in result.stdout:  # Kaggle can refuse a push and still exit with 0
        raise SystemExit(f"Kaggle did not accept {args.kind}:\n{result.stdout}\n{result.stderr}")
    record = {"launched_at": now(), "slug": KERNEL_SLUGS[args.kind], "stdout": result.stdout.strip(),
              "build": json.loads((HERE / "build_manifest.json").read_text())}
    (RUNS / args.kind).mkdir(parents=True, exist_ok=True)
    (RUNS / args.kind / "launch_attempt.json").write_text(dump(record), encoding="utf-8")
    print(result.stdout)
    return 0


def command_status(args: argparse.Namespace) -> int:
    print(kaggle("kernels", "status", KERNEL_SLUGS[args.kind]).stdout.strip())
    return 0


def command_fetch(args: argparse.Namespace) -> int:
    """Metadata first, gate, then the 2 GB of targets only if the track is accepted.

    `--dir` resumes into an earlier output folder: the Kaggle CLI skips files already there.
    """
    target = Path(args.dir) if args.dir else RUNS / args.kind / f"output_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    target.mkdir(parents=True, exist_ok=True)
    slug = KERNEL_SLUGS[args.kind]
    kaggle("kernels", "output", slug, "-p", str(target), "--file-pattern", r".*\.jsonl?$", timeout=1800)
    from pidiedge import pidi_data as pd

    out = target / "distill"
    sums = json.loads((out / "SHA256SUMS.json").read_text())
    summary = json.loads((out / "summary.json").read_text())
    env = json.loads((out / "environment.json").read_text())
    records = (out / "distill_train.jsonl").read_text().splitlines()
    held_out = set(DEMO_IMAGES.values())  # the 2 demo photos never enter training
    candidates = [r for r in map(json.loads, records) if r["source_sha256"] not in held_out]
    kept, gate = pd.gate_distillation(candidates)
    gate["demo_holdout_removed"] = len(records) - len(candidates)
    gate["gated_manifest_sha256"] = pd.write_jsonl(target / "distill_train_gated.jsonl", kept)
    accepted = bool(gate.get("track_accepted"))
    if accepted:  # resumable: files already on disk are skipped
        kaggle("kernels", "output", slug, "-p", str(target), timeout=6 * 3600)
    else:
        gate["targets_downloaded"] = False
        gate["note"] = "track rejected by the pre-registered gate; targets stay in the Kaggle kernel output"
    (target / "gate.json").write_text(dump(gate), encoding="utf-8")
    print(dump(gate))
    present = [name for name in sums if (out / name).exists()]
    bad = [name for name in present if sha(out / name) != sums[name]]
    checks = {
        "hashes_ok": not bad, "files_checked": len(present), "files_listed": len(sums),
        "records": len(records), "images": summary["images"],
        "gpu": env.get("gpu"), "t4": "T4" in str(env.get("gpu")),
        "code_manifest_ok": env["code_manifest_sha256"] == json.loads((HERE / "build_manifest.json").read_text())["code_manifest_sha256"],
        "teacher_ok": summary["teacher_checkpoint_sha256"].startswith("a7716828"),
        "track_accepted": accepted,
    }
    (target / "verification.json").write_text(dump(checks), encoding="utf-8")
    print(dump(checks))
    return 0 if all(checks[k] for k in ("hashes_ok", "t4", "code_manifest_ok", "teacher_ok")) else 1


# ---------------------------------------------------------------- housekeeping

# Disposable files: each category says why it can be deleted and how to get it back.
# ---------------------------------------------------------------- CPU pilot (phase 3 preview)
PILOT = RUNS / "pilot_cpu"
BIPED_ROOT = ROOT / "datasets" / "biped"
DEMO_ROOT = ROOT / "datasets" / "demo_flickr2k"
# Two Flickr2K photos held out for the visual demo, picked with
# select_by_hash(Flickr2K/000001..002650, 2, salt="pidi-edge-demo-v1"). Union never saw
# Flickr2K (its pseudo-labels came from DIV2K) and `fetch distill` drops them from the
# distillation set, so no PiDi-Edge model trains on them.
DEMO_IMAGES = {
    "002635.png": "c7402cef4951b7764224a22e5228ad76fc53fd461c0b2d5f55d4b87c06f2cd3d",
    "002637.png": "bd84c810e5728c5b1f72f9961253d9f52584e9486e42f4c5351784434d0e19c8",
}
DEMO_LONG_SIDE = 1280
PILOT_VARIANTS = ("nano", "small", "base")


def _records(split: str) -> list[dict]:
    lines = (SPLITS / "biped" / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _bsds_records(split: str) -> list[dict]:
    lines = (SPLITS / "bsds500" / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def command_pilot_bsds_val(args: argparse.Namespace) -> int:
    """Score pilot models (and Union) on the 100 BSDS500 validation images; test stays closed."""
    import numpy as np
    import torch

    from pidiedge import pidi_data as pd
    from pidiedge import pidi_train as pt
    from pidiedge.pidi_edge import build_pidi_edge, reparameterize

    torch.set_num_threads(args.threads)
    pairs = pt.load_bsds_pairs(_bsds_records("validation"), BSDS_ROOT, BSDS_LABELS)
    for name in args.names:
        out = PILOT / name
        if name == "union":
            union = pd.load_union_teacher(UNION_CHECKPOINT)
            run = lambda image: pd.teacher_probability(union, image)
        else:
            state = torch.load(out / "pilot_state.pt", map_location="cpu")
            model = build_pidi_edge(state["variant"], **state.get("overrides", {}))
            model.load_state_dict(state["model"])
            deploy = reparameterize(model).eval()
            run = lambda image, m=deploy: pt.predict_probability(m, image)
        probabilities = [run(p.image_bgr) for p in pairs]
        result = pt.evaluate(probabilities, pairs)
        selected = result["refined"]["selected"]["threshold"]
        coverage = [float(pt.hysteresis(pt.thin_probability(prob, p.image_bgr), selected, pt.WEAK_RATIO).mean())
                    for prob, p in zip(probabilities, pairs)]
        report = {"model": name, "images": len(pairs), "validation": result,
                  "predicted_edge_fraction": float(np.mean(coverage)),
                  "human_edge_fraction": float(np.mean([p.truth.mean() for p in pairs])), "finished": now()}
        out.mkdir(parents=True, exist_ok=True)
        (out / "bsds_validation.json").write_text(dump(report), encoding="utf-8")
        print(name, json.dumps({k: v["selected"]["f1"] for k, v in result.items()}),
              f"edges {report['predicted_edge_fraction']:.3f} vs human {report['human_edge_fraction']:.3f}", flush=True)
    return 0


def _bench_one(job):
    """Worker: NMS + counts for one published map against every BSDS annotator."""
    import cv2

    from pidiedge import pidi_data as pd
    from pidiedge import pidi_eval as pe

    map_path, truth_path = job
    probability = cv2.imread(str(map_path), cv2.IMREAD_GRAYSCALE).astype("float32") / 255.0
    truths = list(pd.read_bsds_boundaries(Path(truth_path)))
    counts = pe.evaluate_image(pe.edges_nms(probability), truths)
    return Path(map_path).stem, counts


def command_bench_validate(args: argparse.Namespace) -> int:
    """Evaluate PiDiNet's published BSDS test maps and compare with its MATLAB numbers."""
    from concurrent.futures import ProcessPoolExecutor

    from pidiedge import pidi_eval as pe

    repo = ROOT / "datasets" / "baselines" / "pidinet"
    maps = repo / "generated_maps" / "table5_pidinet"
    reference = [float(v) for v in (repo / "pidinet_pr_curves/BSDS/PiDiNet_bdry.txt").read_text().split()]
    records = _bsds_records("test")
    jobs = [(maps / f"{r['image_id']}.png", BSDS_ROOT / r["truth_relpath"]) for r in records]
    for record, (_, truth) in zip(records, jobs):
        if sha(truth) != record["truth_sha256"]:
            raise SystemExit(f"BSDS truth hash mismatch: {truth}")
    jobs = jobs[: args.images] if args.images else jobs
    started, counts = time.perf_counter(), []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (name, c) in enumerate(pool.map(_bench_one, jobs), 1):
            counts.append(c)
            if i % 20 == 0:
                print(f"{i}/{len(jobs)} {time.perf_counter() - started:.0f}s", flush=True)
    result = pe.summarize(counts)
    ours = {"ods": result["ods"], "ois": result["ois"], "ap": result["ap"]}
    theirs = {"ods": reference[2], "ois": reference[5], "ap": reference[6]}
    report = {"images": len(jobs), "ours": ours, "matlab": theirs,
              "difference": {k: ours[k] - theirs[k] for k in ours},
              "valid": len(jobs) == 200 and all(abs(ours[k] - theirs[k]) <= 0.005 for k in ours),
              "curve": result["curve"], "seconds": time.perf_counter() - started, "finished": now()}
    out = RUNS / "bench"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"validate_pidinet_bsds_{len(jobs)}.json").write_text(dump(report), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("images", "ours", "matlab", "difference", "valid")}, indent=1))
    return 0


# Official PiDiNet checkpoints (hellozhuo/pidinet, BSDS500 + PASCAL training, "research
# purpose" licence). "-l" variants drop CSAM and CDCM. Code reviewed: plain PyTorch ops.
PIDINET_VARIANTS = {
    "pidinet": ("pidinet_converted", True, "table5_pidinet.pth", 0.807),
    "pidinet-small": ("pidinet_small_converted", True, "table5_pidinet-small.pth", 0.798),
    "pidinet-tiny": ("pidinet_tiny_converted", True, "table5_pidinet-tiny.pth", 0.789),
    "pidinet-l": ("pidinet_converted", False, "table5_pidinet-l.pth", 0.800),
    "pidinet-small-l": ("pidinet_small_converted", False, "table5_pidinet-small-l.pth", 0.793),
    "pidinet-tiny-l": ("pidinet_tiny_converted", False, "table5_pidinet-tiny-l.pth", 0.787),
}


def _load_pidinet(variant: str):
    """Build the converted (plain-conv) official PiDiNet; weights loaded with weights_only."""
    import importlib
    import sys
    from types import SimpleNamespace

    import torch

    repo = ROOT / "datasets" / "baselines" / "pidinet"
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    models = importlib.import_module("models")
    convert = importlib.import_module("models.convert_pidinet").convert_pidinet
    factory, sa_dil, checkpoint, _ = PIDINET_VARIANTS[variant]
    model = getattr(models, factory)(SimpleNamespace(config="carv4", sa=sa_dil, dil=sa_dil))
    state = torch.load(repo / "trained_models" / checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(convert(state, "carv4"))
    return model.eval()


def _pidinet_input(image_bgr):
    import numpy as np
    import torch

    rgb = image_bgr[:, :, ::-1].astype(np.float32) / 255.0
    rgb = (rgb - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))[None]


def _any_conv_macs(model, tensor) -> int:
    """MACs of every module holding a 4-D conv weight (PiDiNet uses its own Conv2d class)."""
    import torch

    total = 0

    def hook(module, _inputs, output):
        nonlocal total
        weight = module.weight
        total += output.numel() * weight.shape[1] * weight.shape[2] * weight.shape[3]

    handles = [m.register_forward_hook(hook) for m in model.modules()
               if type(m).__name__ == "Conv2d" and getattr(m, "weight", None) is not None and m.weight.dim() == 4]
    try:
        with torch.no_grad():
            model(tensor)
    finally:
        for handle in handles:
            handle.remove()
    return total


def _score_maps(maps: Path, records: list[dict], workers: int, label: str) -> dict:
    """ODS/OIS/AP of a folder of <image_id>.png probability maps on BSDS test (all annotators)."""
    from concurrent.futures import ProcessPoolExecutor

    from pidiedge import pidi_eval as pe

    jobs = [(maps / f"{r['image_id']}.png", BSDS_ROOT / r["truth_relpath"]) for r in records]
    started, counts = time.perf_counter(), []
    with ProcessPoolExecutor(workers) as pool:
        for i, (_, c) in enumerate(pool.map(_bench_one, jobs), 1):
            counts.append(c)
            if i % 50 == 0:
                print(f"{label} scored {i}/{len(jobs)} {time.perf_counter() - started:.0f}s", flush=True)
    return pe.summarize(counts)


def command_bench_pidinet(args: argparse.Namespace) -> int:
    """Re-measure official PiDiNet variants: BSDS test ODS/OIS/AP with our validated evaluator,
    plus parameters, GMAC and CPU latency at 1280x720 on this machine."""
    import cv2
    import numpy as np
    import torch

    torch.set_num_threads(args.threads)
    records = _bsds_records("test")
    for record in records:
        if sha(BSDS_ROOT / record["truth_relpath"]) != record["truth_sha256"]:
            raise SystemExit(f"BSDS truth hash mismatch: {record['image_id']}")
    records = records[: args.images] if args.images else records
    reference = np.zeros((720, 1280, 3), np.uint8)
    reference[:] = np.random.default_rng(0).integers(0, 256, reference.shape, dtype=np.uint8)
    out_root = RUNS / "bench" / "pidinet"
    summary = {}
    for variant in args.variants:
        model = _load_pidinet(variant)
        maps = out_root / variant / "maps"
        maps.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        with torch.no_grad():
            for record in records:
                image = cv2.imread(str(BSDS_ROOT / record["source_relpath"]), cv2.IMREAD_COLOR)
                probability = model(_pidinet_input(image))[-1][0, 0].numpy()
                cv2.imwrite(str(maps / f"{record['image_id']}.png"), np.round(probability * 255).astype(np.uint8))
        inference_s = time.perf_counter() - started
        tensor = _pidinet_input(reference)
        with torch.no_grad():
            cpu_ms = 1000 * _median_seconds(lambda: model(tensor), args.repeats)
        row = {"parameters": sum(p.numel() for p in model.parameters()),
               "gmac_1280x720": round(_any_conv_macs(model, tensor) / 1e9, 2),
               "cpu_ms_1280x720": round(cpu_ms), "paper_ods": PIDINET_VARIANTS[variant][3]}
        result = _score_maps(maps, records, args.workers, variant)
        row.update({k: result[k] for k in ("ods", "ois", "ap", "ods_threshold")})
        row.update(images=len(records), inference_s=round(inference_s, 1), finished=now())
        (out_root / variant / "result.json").write_text(dump({**row, "curve": result["curve"]}), encoding="utf-8")
        summary[variant] = row
        print(variant, json.dumps(row), flush=True)
    if "pidinet" in args.variants and not args.images:
        shipped = ROOT / "datasets" / "baselines" / "pidinet" / "generated_maps" / "table5_pidinet"
        diffs = [np.abs(cv2.imread(str(out_root / "pidinet" / "maps" / f"{r['image_id']}.png"), 0).astype(int)
                        - cv2.imread(str(shipped / f"{r['image_id']}.png"), 0).astype(int)).mean() for r in records]
        print(f"pidinet maps vs shipped maps: mean |diff| {np.mean(diffs):.3f} grey levels", flush=True)
    return 0


BIPED2_TEST = ROOT / "datasets" / "biped" / "BIPEDv2" / "BIPEDv2" / "BIPED" / "edges"


def _bench_png(job):
    """Worker: NMS + counts for one map against a single binary PNG truth (BIPEDv2)."""
    import cv2

    from pidiedge import pidi_eval as pe

    map_path, truth_path = job
    probability = cv2.imread(str(map_path), cv2.IMREAD_GRAYSCALE).astype("float32") / 255.0
    truth = cv2.imread(str(truth_path), cv2.IMREAD_GRAYSCALE) >= 128
    return Path(map_path).stem, pe.evaluate_image(pe.edges_nms(probability), [truth])


def _load_teed(checkpoint: str):
    """Official TEED (xavysp/TEED, MIT). Code reviewed: plain PyTorch; its unused helper module
    (kornia/sklearn imports) is replaced by a stub. Weights loaded with weights_only."""
    import importlib
    import sys
    import types

    import torch

    repo = ROOT / "datasets" / "baselines" / "TEED"
    # PiDiNet's repo has a plain utils.py; if it was loaded first, TEED's utils/ package must win.
    for name in [m for m in sys.modules if m == "utils" or m.startswith("utils.")]:
        if not hasattr(sys.modules[name], "__path__") or name == "utils":
            sys.modules.pop(name)
    if str(repo) in sys.path:
        sys.path.remove(str(repo))
    sys.path.insert(0, str(repo))
    package = types.ModuleType("utils")  # TEED's utils/ has no __init__.py: pin it explicitly
    package.__path__ = [str(repo / "utils")]
    sys.modules["utils"] = package
    stub = types.ModuleType("utils.img_processing")
    stub.count_parameters = lambda model: sum(p.numel() for p in model.parameters())
    sys.modules["utils.img_processing"] = stub
    model = importlib.import_module("ted").TED()
    model.load_state_dict(torch.load(repo / "checkpoints" / "BIPED" / checkpoint, map_location="cpu",
                                     weights_only=True))
    return model.eval()


def command_bench_teed(args: argparse.Namespace) -> int:
    """TEED on the 50 BIPEDv2 test images (its home dataset), with TEED's own output
    post-processing (per-image min-max of the fused map), plus params/GMAC/CPU latency."""
    from concurrent.futures import ProcessPoolExecutor

    import cv2
    import numpy as np
    import torch

    from pidiedge import pidi_eval as pe

    torch.set_num_threads(args.threads)
    model = _load_teed(args.checkpoint)
    mean = np.array([103.939, 116.779, 123.68], np.float32)
    to_tensor = lambda bgr: torch.from_numpy(np.ascontiguousarray(
        (bgr.astype(np.float32) - mean).transpose(2, 0, 1)))[None]
    images = sorted((BIPED2_TEST / "imgs" / "test" / "rgbr").glob("*.jpg"))
    images = images[: args.images] if args.images else images
    out = RUNS / "bench" / "teed"
    maps = out / "maps"
    maps.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for path in images:
            fused = torch.sigmoid(model(to_tensor(cv2.imread(str(path), cv2.IMREAD_COLOR)))[-1])[0, 0].numpy()
            fused = (fused - fused.min()) * 255.0 / max(fused.max() - fused.min(), 1e-12)
            cv2.imwrite(str(maps / f"{path.stem}.png"), fused.astype(np.uint8))
    reference = np.random.default_rng(0).integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    tensor = to_tensor(reference)
    with torch.no_grad():
        cpu_ms = 1000 * _median_seconds(lambda: model(tensor), args.repeats)
    jobs = [(maps / f"{p.stem}.png", BIPED2_TEST / "edge_maps" / "test" / "rgbr" / f"{p.stem}.png") for p in images]
    with ProcessPoolExecutor(args.workers) as pool:
        counts = [c for _, c in pool.map(_bench_png, jobs)]
    result = pe.summarize(counts)
    row = {"model": "teed", "checkpoint": args.checkpoint, "images": len(images),
           "parameters": sum(p.numel() for p in model.parameters()),
           "gmac_1280x720": round(_any_conv_macs(model, tensor) / 1e9, 2), "cpu_ms_1280x720": round(cpu_ms),
           **{k: result[k] for k in ("ods", "ois", "ap", "ods_threshold")}, "finished": now()}
    (out / "result.json").write_text(dump({**row, "curve": result["curve"]}), encoding="utf-8")
    print("teed", json.dumps(row), flush=True)
    return 0


def _demo_images() -> dict:
    import cv2

    from pidiedge.pidi_data import resize_long_side

    images = {}
    for name, expected in DEMO_IMAGES.items():
        path = DEMO_ROOT / name
        if not path.exists() or sha(path) != expected:
            raise SystemExit(f"demo image missing or changed: {path}")
        images[Path(name).stem] = resize_long_side(cv2.imread(str(path), cv2.IMREAD_COLOR), DEMO_LONG_SIDE)
    return images


def _save_predictions(path: Path, val: dict, demo: dict) -> None:
    import numpy as np

    arrays = {f"val/{k}": v.astype(np.float16) for k, v in val.items()}
    arrays.update({f"demo/{k}": v.astype(np.float16) for k, v in demo.items()})
    np.savez_compressed(path, **arrays)


def command_pilot_union(args: argparse.Namespace) -> int:
    """Union 512 on the 40 BIPED validation images and the 2 demo photos (tiled, CPU)."""
    import torch

    from pidiedge import pidi_data as pd
    from pidiedge import pidi_train as pt

    torch.set_num_threads(args.threads)
    out = PILOT / "union"
    if (out / "metrics.json").exists():
        raise SystemExit(f"{out} already done")
    out.mkdir(parents=True, exist_ok=True)
    model = pd.load_union_teacher(UNION_CHECKPOINT)
    pairs = pt.load_biped_pairs(_records("validation"), BIPED_ROOT)
    started = time.perf_counter()
    val = {}
    for i, pair in enumerate(pairs, 1):
        val[pair.name] = pd.teacher_probability(model, pair.image_bgr)
        print(f"union val {i}/{len(pairs)}  {time.perf_counter() - started:.0f}s", flush=True)
    demo = {name: pd.teacher_probability(model, image) for name, image in _demo_images().items()}
    _save_predictions(out / "predictions.npz", val, demo)
    result = pt.evaluate([val[p.name] for p in pairs], pairs)
    metrics = {"model": "union", "checkpoint_sha256": pd.UNION_CHECKPOINT_SHA256,
               "validation": result, "val_seconds": time.perf_counter() - started, "finished": now()}
    (out / "metrics.json").write_text(dump(metrics), encoding="utf-8")
    print(json.dumps({k: v["selected"] for k, v in result.items()}))
    return 0


def _arch_overrides(args: argparse.Namespace) -> dict:
    overrides = {}
    if getattr(args, "side_channels", None):
        overrides["side_channels"] = args.side_channels
    if getattr(args, "crisp_channels", None) is not None:
        overrides.update(crisp_head=False) if args.crisp_channels == 0 else overrides.update(
            crisp_channels=args.crisp_channels)
    if getattr(args, "no_color_stem", False):
        overrides["color_stem"] = False
    return overrides


def command_pilot_train(args: argparse.Namespace) -> int:
    """Train one variant from scratch on the 160 BIPED human train images (same budget for all)."""
    import copy

    import torch

    from pidiedge import pidi_train as pt
    from pidiedge.pidi_edge import build_pidi_edge, count_parameters, reparameterize

    torch.set_num_threads(args.threads)
    name = args.name or args.variant
    out = PILOT / name
    if (out / "metrics.json").exists():
        raise SystemExit(f"{out} already done; delete it to retrain")
    out.mkdir(parents=True, exist_ok=True)
    train_pairs = pt.load_biped_pairs(_records("train"), BIPED_ROOT)
    sources = train_pairs
    if args.bsds_mix:
        bsds = pt.load_bsds_pairs(_bsds_records("train"), BSDS_ROOT, BSDS_LABELS)
        sources = [(train_pairs, 1.0 - args.bsds_mix), (bsds, args.bsds_mix)]
    val_pairs = pt.load_biped_pairs(_records("validation"), BIPED_ROOT)
    overrides = _arch_overrides(args)
    model = build_pidi_edge(args.variant, **overrides)
    checkpoints = []
    log = (out / "log.jsonl").open("w", encoding="utf-8")

    def on_step(row: dict) -> None:
        log.write(json.dumps(row) + "\n")
        log.flush()
        if row["step"] % 25 == 0:
            print(f"{args.variant} step {row['step']}/{args.steps} loss {row['loss']:.4f} "
                  f"{row['seconds']:.0f}s", flush=True)

    def validate(step: int) -> None:
        probabilities = [pt.predict_probability(model, p.image_bgr) for p in val_pairs]
        selected = pt.evaluate(probabilities, val_pairs, modes=("refined",))["refined"]["selected"]
        checkpoints.append({"step": step, **selected})
        print(f"{args.variant} val@{step} F1 {selected['f1']:.4f}", flush=True)

    history = pt.train(model, sources, steps=args.steps, crop=args.crop, batch=args.batch,
                       lr=args.lr, seed=args.seed, on_step=on_step,
                       checkpoint_every=args.val_every, on_checkpoint=validate)
    log.close()
    deploy = reparameterize(copy.deepcopy(model)).eval()
    val = {p.name: pt.predict_probability(deploy, p.image_bgr) for p in val_pairs}
    result = pt.evaluate([val[p.name] for p in val_pairs], val_pairs)
    demo = {name: pt.predict_probability(deploy, image) for name, image in _demo_images().items()}
    _save_predictions(out / "predictions.npz", val, demo)
    torch.save({"model": model.state_dict(), "variant": args.variant, "overrides": overrides,
                "input": pt.INPUT_CONTRACT},
               out / "pilot_state.pt")
    metrics = {
        "model": args.variant, "overrides": overrides, "name": name, "parameters": count_parameters(model),
        "input": pt.INPUT_CONTRACT,
        "budget": {k: getattr(args, k) for k in ("steps", "crop", "batch", "lr", "seed", "threads", "bsds_mix")},
        "train_images": len(train_pairs), "train_seconds": history[-1]["seconds"],
        "final_loss": sum(r["loss"] for r in history[-25:]) / min(25, len(history)),
        "checkpoints": checkpoints, "validation": result, "finished": now(),
    }
    (out / "metrics.json").write_text(dump(metrics), encoding="utf-8")
    print(json.dumps({k: v["selected"] for k, v in result.items()}))
    return 0


def _median_seconds(fn, repeats: int) -> float:
    fn()  # warm-up
    times = []
    for _ in range(repeats):
        started = time.perf_counter()
        fn()
        times.append(time.perf_counter() - started)
    return sorted(times)[len(times) // 2]


def _colored_edges(image_bgr, mask, width: int = 3):
    import cv2
    import numpy as np

    if width > 1:
        mask = cv2.dilate(mask.astype(np.uint8), np.ones((width, width), np.uint8)) > 0
    out = np.zeros_like(image_bgr)
    out[mask] = image_bgr[mask]
    return out


def command_pilot_report(args: argparse.Namespace) -> int:
    """Latency (sequential, all threads), tables and demo panels for the CPU pilot."""
    import copy

    import cv2
    import numpy as np
    import torch

    from pidiedge import pidi_data as pd
    from pidiedge import pidi_train as pt
    from pidiedge.edge_metrics import boundary_score
    from pidiedge.pidi_edge import build_pidi_edge, count_conv_macs, reparameterize
    from pidiedge.specialist_preprocessing import hysteresis, thin_probability

    torch.set_num_threads(args.threads)
    names = ("union", *PILOT_VARIANTS)
    metrics, predictions = {}, {}
    for name in names:
        path = PILOT / name / "metrics.json"
        if not path.exists():
            raise SystemExit(f"missing {path}; run pilot-union / pilot-train first")
        metrics[name] = json.loads(path.read_text(encoding="utf-8"))
        with np.load(PILOT / name / "predictions.npz") as data:
            predictions[name] = {key: data[key].astype(np.float32) for key in data.files}
    out = PILOT / "report"
    (out / "img").mkdir(parents=True, exist_ok=True)
    val_pairs = pt.load_biped_pairs(_records("validation"), BIPED_ROOT)
    demos = _demo_images()
    reference = val_pairs[0].image_bgr  # 1280×720, the KernelFT-typical size

    runners, rows = {}, {}
    union = pd.load_union_teacher(UNION_CHECKPOINT)
    runners["union"] = lambda image: pd.teacher_probability(union, image)
    profile = {r["model"]: r for r in json.loads((RUNS / "profile_phase0.json").read_text())["rows"]}
    tiles = len(pd.tile_starts(reference.shape[0])) * len(pd.tile_starts(reference.shape[1]))
    rows["union"] = {"parameters": profile["union_resunet"]["params"],
                     "gmac_1280x720": round(profile["union_resunet"]["gmac_per_tile"] * tiles, 1)}
    for variant in PILOT_VARIANTS:
        state = torch.load(PILOT / variant / "pilot_state.pt", map_location="cpu")
        model = build_pidi_edge(state["variant"], **state.get("overrides", {}))
        model.load_state_dict(state["model"])
        deploy = reparameterize(copy.deepcopy(model)).eval()
        runners[variant] = (lambda m: lambda image: pt.predict_probability(m, image))(deploy)
        rows[variant] = {"parameters": metrics[variant]["parameters"],
                         "gmac_1280x720": round(count_conv_macs(deploy, *reference.shape[:2], 3) / 1e9, 2)}
    for name in names:
        rows[name]["cpu_ms_1280x720"] = round(1000 * _median_seconds(lambda: runners[name](reference), args.repeats))
        val = metrics[name]["validation"]
        rows[name].update({mode: {**val[mode]["selected"], "ois_f1": val[mode]["ois_f1"]} for mode in val})
        print(name, rows[name], flush=True)

    demo_rows = {}
    for demo, image in demos.items():
        cv2.imwrite(str(out / "img" / f"{demo}_original.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        masks = {}
        for name in names:
            probability = predictions[name][f"demo/{demo}"]
            threshold = rows[name]["refined"]["threshold"]
            masks[name] = hysteresis(thin_probability(probability, image), threshold, pt.WEAK_RATIO)
            cv2.imwrite(str(out / "img" / f"{demo}_{name}_prob.jpg"),
                        np.clip(probability * 255, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 90])
            cv2.imwrite(str(out / "img" / f"{demo}_{name}_color.jpg"), _colored_edges(image, masks[name]),
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
        demo_rows[demo] = {"size": list(image.shape[:2]), "models": {}}
        for name in names:
            agreement = boundary_score(masks[name], masks["union"], tolerance=pt.TOLERANCE)
            demo_rows[demo]["models"][name] = {
                "cpu_ms": round(1000 * _median_seconds(lambda: runners[name](image), max(1, args.repeats // 2))),
                "edge_pixels_pct": round(100 * float(masks[name].mean()), 2),
                "agreement_with_union_f1": round(agreement.f1, 3),
            }
        print(demo, demo_rows[demo], flush=True)

    curves = {name: metrics[name]["validation"]["refined"]["curve"] for name in names}
    training = {}
    for variant in PILOT_VARIANTS:
        log = [json.loads(line) for line in (PILOT / variant / "log.jsonl").read_text().splitlines()]
        training[variant] = {"loss": [[r["step"], r["loss"]] for r in log],
                             "checkpoints": metrics[variant]["checkpoints"],
                             "seconds": metrics[variant]["train_seconds"], "budget": metrics[variant]["budget"]}
    per_image = {name: metrics[name]["validation"]["refined"]["per_image_f1"] for name in names}
    report = {"created": now(), "threads": args.threads, "validation_images": len(val_pairs),
              "rows": rows, "demo": demo_rows, "pr_curves": curves, "training": training,
              "per_image_f1": per_image, "images": [p.name for p in val_pairs]}
    (out / "report.json").write_text(dump(report), encoding="utf-8")
    print(f"report written to {out}")
    return 0


CLEAN_CATEGORIES = {
    "downloads": ("Kaggle downloads; restore with `kaggle datasets download`",
                  lambda: [ROOT / "datasets" / "bsds500", ROOT / "datasets" / "biped"]),
    "derived": ("BSDS consensus PNGs; restore with `data-bsds` (hashes are in the manifests)",
                lambda: [BSDS_LABELS]),
    "outputs": ("distilled PNG targets already verified; they stay in the Kaggle kernel output",
                lambda: sorted(RUNS.glob("*/output_*/distill/targets"))),
    "pilot": ("CPU pilot predictions (float16); regenerate with the pilot-* commands",
              lambda: sorted(PILOT.glob("*/predictions.npz"))),
    "caches": ("Python and pytest caches",
               lambda: [*HERE.rglob("__pycache__"), ROOT / ".pytest_cache"]),
}
CLEAN_ALLOWED_ROOTS = (ROOT / "datasets", RUNS, HERE, ROOT / ".pytest_cache")


def _size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def command_clean(args: argparse.Namespace) -> int:
    """Dry run by default. Never touches splits/, code/, kernels/, reports or git-tracked files."""
    chosen = args.only or sorted(CLEAN_CATEGORIES)
    plan = []
    for name in chosen:
        reason, paths = CLEAN_CATEGORIES[name]
        for path in paths():
            if not path.exists():
                continue
            resolved = path.resolve()
            if not any(resolved == r.resolve() or resolved.is_relative_to(r.resolve()) for r in CLEAN_ALLOWED_ROOTS):
                raise SystemExit(f"refusing to delete outside the allowed roots: {resolved}")
            plan.append((name, reason, path, _size(path)))
    if not plan:
        print("nothing to clean")
        return 0
    for name, reason, path, size in plan:
        print(f"{name:9s} {size / 1e6:9.1f} MB  {path.relative_to(ROOT)}  ({reason})")
    print(f"total {sum(p[3] for p in plan) / 1e6:.1f} MB")
    if not args.yes:
        print("dry run: nothing deleted. Re-run with --yes to delete.")
        return 0
    for _name, _reason, path, _size_ in plan:
        shutil.rmtree(path) if path.is_dir() else path.unlink()
    print("deleted")
    return 0


# ---------------------------------------------------------------- phase 3 · GPU training on Kaggle
# Recipe frozen on 2026-12-11 from the CPU pilots (README: lean accepted, colour stem out).
# The crisp head, AMP and the step budget are decided by the probe/diag kernels with the
# pre-registered rules in README ("Prerregistro · entrenamiento en Kaggle").
RECIPE = {
    "data": {"biped": "BIPEDv2 human train (160)", "bsds500": "consensus eta 0.3 train (200)", "bsds_mix": 0.5},
    "optim": {"batch": 8, "crop": 320, "lr": 2e-3, "weight_decay": 1e-4, "warmup": "5 %", "schedule": "cosine"},
    "loss": "RCF weighted BCE on 6 maps + 0.3 Tanimoto",
    "overrides": {
        "nano": {"side_channels": 8, "color_stem": False},
        "small": {"side_channels": 12, "color_stem": False},
        "base": {"side_channels": 24, "color_stem": False},
    },
}
PLANS = HERE / "plans"
TRAIN_KINDS = ("probe", "diag", "final", "w1", "w1check")
KERNEL_SLUGS.update({f"train-{k}": f"{OWNER}/neural-edge-pidi-train-{k}" for k in TRAIN_KINDS})
KERNEL_SLUGS["voc-pack"] = f"{OWNER}/neural-edge-pidi-voc-pack"
TRAIN_RUNS = RUNS / "train"
BIPED2_PREFIX = "/kaggle/input/datasets/xavysp/biped/BIPEDv2/BIPEDv2/BIPED/edges/"
BIPED1_PREFIX = "/kaggle/input/datasets/xavysp/biped/BIPED/BIPED/edges/"

TRAIN_RUN = '''"""PiDi-Edge · phase 3 · GPU training, plan "{plan}"

Private Kaggle T4 script, no internet. Code, splits, BSDS consensus labels and the
plan come from the private dataset {code_dataset}, accepted only by the SHA-256 of
its manifest. BIPEDv2 and BSDS500 come from their public Kaggle datasets and every
file is checked against the frozen manifests. No validation or test image is read.
Generated by manage.py build-train.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

EXPECTED_CODE_MANIFEST_SHA256 = "{code_sha}"
PLAN = "{plan}"
INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")


def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_code(root):
    hits = [p.parent for p in root.rglob("CODE_SHA256.json") if sha(p) == EXPECTED_CODE_MANIFEST_SHA256]
    if len(hits) != 1:
        raise RuntimeError(f"Expected exactly one code dataset with the frozen manifest, found {{len(hits)}}")
    code = hits[0]
    for name, expected in json.loads((code / "CODE_SHA256.json").read_text()).items():
        if sha(code / name) != expected:
            raise RuntimeError(f"Code dataset integrity failure: {{name}}")
    return code


def main(input_root=INPUT, work=WORK, device="cuda", step_scale=1.0):
    code = find_code(input_root)
    payload = work / "source_pidi"
    if payload.exists():
        shutil.rmtree(payload)
    shutil.copytree(code, payload)
    sys.path.insert(0, str(payload))
    for name in [m for m in sys.modules if m.split(".")[0] == "pidiedge"]:
        del sys.modules[name]  # only matters in the local dry run, where the package is installed
    import pidiedge.pidi_kaggle as pk
    if not Path(pk.__file__).resolve().is_relative_to(payload.resolve()):
        raise RuntimeError("pidi_kaggle was not imported from the frozen code")
    plan = json.loads((payload / "plans" / f"{{PLAN}}.json").read_text())
    voc_pack = pk.find_voc_pack(input_root) if any(run.get("voc_mix") for run in plan["runs"]) else None
    if plan.get("lanes"):  # one process per GPU
        summary = pk.run_lanes(payload, input_root, work, PLAN, EXPECTED_CODE_MANIFEST_SHA256, device, step_scale,
                               voc_pack)
    else:
        summary = pk.main(payload, input_root, work, PLAN, EXPECTED_CODE_MANIFEST_SHA256, device, step_scale,
                          voc_pack)
    shutil.rmtree(payload)
    return summary


if __name__ == "__main__":
    main()
'''


VOC_RUN = '''"""PiDi-Edge · PASCAL VOC Context pack (CPU, internet on, no GPU quota).

Downloads VOC 2010 trainval (Oxford) and the PASCAL-Context annotations (Stanford), checks
the published SHA-1 of the annotations and the SHA-256 of the VOC archive the control run
used, derives the edge maps, checks each one against the frozen split and leaves only the
pack and its report in the output. Generated by manage.py build-train.
"""
import urllib.request
{find_code}


EXPECTED_VOC_TAR_SHA256 = "{voc_tar_sha}"


def main(input_root=INPUT, work=WORK, downloads=Path("/tmp/voc_dl")):
    code = find_code(input_root)
    sys.path.insert(0, str(code))
    from pidiedge import pidi_voc as pv
    downloads.mkdir(parents=True, exist_ok=True)
    for url in (pv.CONTEXT_URL, pv.VOC_URL):
        target = downloads / url.rsplit("/", 1)[1]
        with urllib.request.urlopen(url, timeout=120) as response, open(target, "wb") as handle:
            shutil.copyfileobj(response, handle, 1 << 20)
        print(target.name, target.stat().st_size, flush=True)
    voc_tar = downloads / pv.VOC_URL.rsplit("/", 1)[1]
    if sha(voc_tar) != EXPECTED_VOC_TAR_SHA256:
        raise RuntimeError("this is not the VOC 2010 archive the control run used")
    records = [json.loads(line) for line in
               (code / "splits" / "voc_context" / "train.jsonl").read_text().splitlines() if line.strip()]
    report = pv.prepare(records, voc_tar, downloads / pv.CONTEXT_URL.rsplit("/", 1)[1], work / pv.PACK_NAME)
    (work / "voc_pack_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
'''


def _control_voc_tar() -> str:
    """SHA-256 of the VOC 2010 archive behind r_bsds_voc21_40k, the wave-1 control."""
    summary = json.loads(sorted((TRAIN_RUNS / "r1").glob("output_*/r1/summary.json"))[-1].read_text())
    return summary["voc_pack"]["voc_tar_sha256"]


def _voc_run(code_sha: str) -> str:
    """run.py of the voc-pack kernel: it shares the code lookup of TRAIN_RUN."""
    shared = TRAIN_RUN.format(code_sha=code_sha, code_dataset=CODE_DATASET, plan="voc-pack")
    shared = shared[shared.index("import hashlib"):shared.index("def main(")].replace('PLAN = "voc-pack"\n', "")
    return VOC_RUN.format(find_code=shared.strip(), voc_tar_sha=_control_voc_tar())


def command_data_biped2(_args: argparse.Namespace) -> int:
    """BIPEDv2 manifests: the same 160/40/50 human images as v1, with the v2 labels.

    Images are byte-identical between the two versions; 199 of 200 train labels and all
    50 test labels differ. The papers (DexiNed, LDC, TEED) use v2.
    """
    from pidiedge import pidi_data as pd

    target = SPLITS / "biped2"
    target.mkdir(parents=True, exist_ok=True)
    report = {}
    for split in ("train", "validation", "test"):
        rows = []
        for record in _records(split):
            if record["target_kind"] != "human":
                continue
            row = dict(record)
            for key in ("source_path", "target_path"):
                if not row[key].startswith(BIPED1_PREFIX):
                    raise SystemExit(f"unexpected BIPED path {row[key]}")
                row[key] = BIPED2_PREFIX + row[key][len(BIPED1_PREFIX):]
            image = BIPED_ROOT / row["source_path"].split("xavysp/biped/", 1)[1]
            label = BIPED_ROOT / row["target_path"].split("xavysp/biped/", 1)[1]
            if sha(image) != record["source_sha256"]:
                raise SystemExit(f"BIPEDv2 image differs from v1: {image.name}")
            row["target_sha256"] = sha(label)
            row["target_generator_version"] = "biped-human-v2-labels"
            if split == "test":  # hashed, never decoded until the final benchmark
                row["held_out"] = True
            rows.append(row)
        changed = sum(r["target_sha256"] != o["target_sha256"]
                      for r, o in zip(rows, [x for x in _records(split) if x["target_kind"] == "human"]))
        report[split] = {"records": len(rows), "labels_changed_vs_v1": changed,
                         "sha256": pd.write_jsonl(target / f"{split}.jsonl", rows)}
    (target / "SUMMARY.json").write_text(dump(report), encoding="utf-8")
    print(dump(report))
    return 0


UDED_ROOT = ROOT / "datasets" / "uded"
# UDED images that are also in our BSDS/BIPED splits (exact match, checked 2026-12-11 by
# template matching against all 500 BSDS and 250 BIPEDv2 images). None is in our train
# set; they are kept out of the development pseudo-test so it never touches a val/test image.
UDED_OVERLAP = {"03-35028": "bsds500 test 35028", "10-196062": "bsds500 test 196062",
                "22-335094": "bsds500 test 335094", "30-167062": "bsds500 validation 167062",
                "13-BIPED-1C": "biped test RGB_029"}
# PASCAL-Context images inside UDED: exclude them if VOC is ever added to training (E2).
UDED_PASCAL = ("20-2009_003829", "24-2010_002838", "25-2008_002622")


def command_data_voc(args: argparse.Namespace) -> int:
    """Freeze splits/voc_context/train.jsonl from the official PASCAL-Context annotations (E2)."""
    from pidiedge import pidi_voc

    records = pidi_voc.split_records(Path(args.context_tar))
    excluded = set(pidi_voc.EXCLUDED)
    if {r["image_id"] for r in records} & excluded or {n.split("-", 1)[1] for n in UDED_PASCAL} != excluded:
        raise SystemExit("UDED exclusion list out of sync")
    target = SPLITS / "voc_context"
    target.mkdir(parents=True, exist_ok=True)
    (target / "train.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in records),
                                        encoding="utf-8")
    small = sum(min(r["height"], r["width"]) < pidi_voc.MIN_SIDE for r in records)
    print(dump({"images": len(records), "excluded": pidi_voc.EXCLUDED, "padded_below_min_side": small,
                "edge_fraction_mean": round(sum(r["edge_fraction"] for r in records) / len(records), 5),
                "split_sha256": sha(target / "train.jsonl")}))
    return 0


def command_data_uded(_args: argparse.Namespace) -> int:
    """UDED (TEED, ICCVW 2023; MIT): 30 hand-annotated images, the cross-dataset pseudo-test.

    ``dev`` marks the 25 images used during development; the 5 that overlap our
    BSDS/BIPED val/test splits are only scored in the final benchmark (full UDED-30).
    """
    from pidiedge import pidi_data as pd

    pairs = json.loads((UDED_ROOT / "test_pair.lst").read_text(encoding="utf-8"))
    rows = []
    for image_rel, gt_rel in pairs:
        name = Path(image_rel).stem
        rows.append({"dataset": "uded", "name": name, "image_relpath": image_rel, "gt_relpath": gt_rel,
                     "image_sha256": sha(UDED_ROOT / image_rel), "gt_sha256": sha(UDED_ROOT / gt_rel),
                     "dev": name not in UDED_OVERLAP, "overlap": UDED_OVERLAP.get(name),
                     "pascal_context": name in UDED_PASCAL, "license": "MIT (github.com/xavysp/UDED)"})
    missing = set(UDED_OVERLAP) - {r["name"] for r in rows}
    if len(rows) != 30 or missing:
        raise SystemExit(f"unexpected UDED content: {len(rows)} pairs, missing {missing}")
    target = SPLITS / "uded"
    target.mkdir(parents=True, exist_ok=True)
    report = {"records": len(rows), "dev": sum(r["dev"] for r in rows),
              "sha256": pd.write_jsonl(target / "all.jsonl", rows)}
    (target / "SUMMARY.json").write_text(dump(report), encoding="utf-8")
    print(dump(report))
    return 0


PREREG_MIN_GAIN = 0.003  # pre-registered 2026-12-11 (README, "Prerregistro · plan de mejora")
PREREG_MAX_DROP = 0.003


def _recipe_sha() -> str:
    return hashlib.sha256(json.dumps(RECIPE, sort_keys=True).encode()).hexdigest()


def _spec(name: str, variant: str, steps: int, seed: int, amp: bool, crisp: bool, checkpoints: int) -> dict:
    overrides = dict(RECIPE["overrides"][variant])
    if not crisp:
        overrides["crisp_head"] = False
    optim = RECIPE["optim"]
    return {"name": name, "variant": variant, "overrides": overrides, "steps": steps, "seed": seed,
            "amp": amp, "batch": optim["batch"], "crop": optim["crop"], "lr": optim["lr"],
            "bsds_mix": RECIPE["data"]["bsds_mix"],
            "checkpoint_every": steps // checkpoints if checkpoints else 0}


W1_SLIM = {"color_stem": False, "crisp_head": False, "width": 32, "widths": [32, 64, 96, 96],
           "side_channels": 8, "pool_first_side": True}


W1_CONTROLS = {"c_bsds": "r_bsds_voc21_40k", "c_biped": "r_biped_40k"}
W1_CHECK_STEPS = 300
W1_SESSION_HOURS = 10.0  # longest lane we accept to launch; Kaggle stops a session at 12 h


def _wave1_plan(args: argparse.Namespace) -> dict:
    """Wave 1 (pre-registered 2026-12-21, README "Ola 1"): each run = its control + one change."""
    controls = {r["name"]: r for kind in ("audit", "r1")
                for r in json.loads((PLANS / f"{kind}.json").read_text(encoding="utf-8"))["runs"]}
    bsds = "r_bsds_voc21_40k"
    changes = {
        "w1_port_wd0": ("audit_pidinet_recipe_40k", {"weight_decay": 0.0}),
        # PiDiNet's list: 28,800 augmented BSDS images and 20,206 VOC images (original + flip), shuffled together
        "w1_voc_official": (bsds, {"bsds_mix": 28800 / 49006, "voc_mix": 20206 / 49006, "voc_augment": "flip",
                                   "mix_per_sample": True}),
        "w1_reflect": (bsds, {"augment": "full_reflect"}),
        "w1_selfdistill": (bsds, {"ema_decay": 0.9995, "self_distill": 0.8, "self_distill_mode": "replace",
                                  "checkpoint_weights": "raw"}),
        "w1_slim": ("r_biped_40k", {"overrides": W1_SLIM}),
    }
    runs = [{**controls[control], **change, "name": name} for name, (control, change) in changes.items()]
    # Amendment of 2026-12-24: the controls are trained again next to the candidates, with two seeds.
    runs += [{**controls[control], "name": f"{name}_s{seed}", "seed": seed}
             for name, control in W1_CONTROLS.items() for seed in (0, 1)]
    if any(run["steps"] != args.steps for run in runs):
        raise SystemExit("wave 1 runs as long as its controls (--steps 40000)")
    return {"runs": runs, "max_hours": args.max_hours, "controls": {n: c for n, (c, _) in changes.items()},
            # a control first in each lane: without it nothing can be decided
            "lanes": [["c_bsds_s0", "w1_voc_official", "w1_selfdistill", "w1_port_wd0"],
                      ["c_biped_s0", "w1_slim", "w1_reflect", "c_bsds_s1", "c_biped_s1"]],
            "min_gpus": 2, "min_quota_hours": 10.0, "voc_tar_sha256": _control_voc_tar()}


def _wave1_check_plan(plan: dict) -> dict:
    """Rehearsal on Kaggle: the same nine runs for 300 steps, to check speed, memory, inputs and outputs."""
    runs = [{**run, "steps": W1_CHECK_STEPS, "checkpoint_every": W1_CHECK_STEPS} for run in plan["runs"]]
    return {**plan, "kind": "w1check", "runs": runs, "max_hours": 1.0, "min_quota_hours": 1.0, "rehearsal_of": "w1"}


def _plan(kind: str, args: argparse.Namespace) -> dict:
    if kind == "probe":  # throughput and AMP stability: 300 steps each, no checkpoints
        runs = [_spec(f"{v}_{'amp' if amp else 'fp32'}", v, 300, 0, amp, True, 0)
                for v in ("nano", "small", "base") for amp in (False, True)]
        runs.append(_spec("small_nocrisp_amp", "small", 300, 0, True, False, 0))
        return {"runs": runs, "max_hours": 1.0}
    if not args.steps or args.amp is None:
        raise SystemExit(f"{kind} needs --steps and --amp/--no-amp (decided from the probe)")
    if kind == "w1":
        return _wave1_plan(args)
    s = args.steps
    if kind == "diag":
        runs = [
            _spec("small", "small", s, 0, args.amp, True, 4),
            _spec("small_nocrisp", "small", s, 0, args.amp, False, 4),
            _spec("nano", "nano", s, 0, args.amp, True, 4),
            _spec("small_quarter", "small", s // 4, 0, args.amp, True, 1),
        ]  # most important first: a time-budget skip drops the least informative run
        return {"runs": runs, "max_hours": args.max_hours}
    if args.crisp is None:
        raise SystemExit("final needs --crisp/--no-crisp (decided from the diag)")
    runs = [_spec(f"{v}_s{seed}", v, s, seed, args.amp, args.crisp, 1)
            for v in ("nano", "small", "base") for seed in (0, 1, 2)]
    return {"runs": runs, "max_hours": args.max_hours}


def _freeze_code() -> tuple[dict, str]:
    """Rebuild code/: modules, splits, every plan and the BSDS consensus labels, hashed."""
    if CODE.exists():
        shutil.rmtree(CODE)
    package = CODE / "pidiedge"
    package.mkdir(parents=True)
    for name in BUNDLE_MODULES + TRAIN_MODULES:
        shutil.copyfile(ROOT / "src" / "pidiedge" / name, package / name)
    shutil.copytree(SPLITS, CODE / "splits")
    shutil.copytree(PLANS, CODE / "plans")
    for split in ("train", "validation"):  # consensus labels the kernel trains on (test is never decoded)
        shutil.copytree(BSDS_LABELS / split, CODE / "labels" / "bsds500_consensus" / split)
    files = sorted(p for p in CODE.rglob("*") if p.is_file())
    manifest = {p.relative_to(CODE).as_posix(): sha(p) for p in files}
    (CODE / "CODE_SHA256.json").write_text(dump(manifest), encoding="utf-8")
    return manifest, sha(CODE / "CODE_SHA256.json")


def command_build_train(args: argparse.Namespace) -> int:
    """Write plans/<kind>.json, rebuild code/ (modules + splits + BSDS labels + all plans)
    and generate kernels/train-<kind>/."""
    kind = args.kind
    if _launched(f"train-{kind}"):
        raise SystemExit(f"train-{kind} was already launched; refusing to rebuild it")
    if kind == "w1check":
        raise SystemExit("the rehearsal is built together with the plan: run build-train w1")
    if not (SPLITS / "biped2" / "train.jsonl").exists():
        raise SystemExit("run data-biped2 first")
    plan = {"version": "pidi-kaggle-plan-v1", "kind": kind, "recipe": RECIPE, "recipe_sha256": _recipe_sha(),
            "built_at": now(), **_plan(kind, args)}
    PLANS.mkdir(exist_ok=True)
    (PLANS / f"{kind}.json").write_text(dump(plan), encoding="utf-8")
    if kind == "w1":  # both plans go in the same frozen code, so the rehearsal runs what will be launched
        (PLANS / "w1check.json").write_text(dump(_wave1_check_plan(plan)), encoding="utf-8")
    manifest, code_sha = _freeze_code()
    (CODE / "dataset-metadata.json").write_text(dump({
        "id": CODE_DATASET, "title": "Neural Edge PiDi code",
        "subtitle": "Frozen PiDi-Edge code, splits, BSDS labels and training plans",
        "licenses": [{"name": "other"}],
    }), encoding="utf-8")
    kernel = KERNELS / f"train-{kind}"
    kernel.mkdir(parents=True, exist_ok=True)
    run = TRAIN_RUN.format(code_sha=code_sha, code_dataset=CODE_DATASET, plan=kind)
    compile(run, "run.py", "exec")
    (kernel / "run.py").write_text(run, encoding="utf-8")
    metadata = {
        "id": KERNEL_SLUGS[f"train-{kind}"], "title": f"Neural Edge PiDi train {kind}",
        "code_file": "run.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
        "dataset_sources": [KAGGLE_INPUTS["biped"], KAGGLE_INPUTS["bsds500"], CODE_DATASET],
        "kernel_sources": [], "competition_sources": [], "model_sources": [],
    }
    if plan.get("lanes"):
        metadata["machine_shape"] = "NvidiaTeslaT4"  # Kaggle's two-T4 machine
    if any(run_.get("voc_mix") for run_ in plan["runs"]):  # the images never leave Kaggle: a CPU kernel packs them
        metadata["kernel_sources"] = [KERNEL_SLUGS["voc-pack"]]
        cpu = {k: v for k, v in metadata.items() if k != "machine_shape"}
        prep = KERNELS / "voc-pack"
        prep.mkdir(parents=True, exist_ok=True)
        voc_run = _voc_run(code_sha)
        compile(voc_run, "run.py", "exec")
        (prep / "run.py").write_text(voc_run, encoding="utf-8")
        (prep / "kernel-metadata.json").write_text(dump({
            **cpu, "id": KERNEL_SLUGS["voc-pack"], "title": "Neural Edge PiDi voc pack",
            "enable_gpu": False, "enable_internet": True, "dataset_sources": [CODE_DATASET], "kernel_sources": [],
        }), encoding="utf-8")
    (kernel / "kernel-metadata.json").write_text(dump(metadata), encoding="utf-8")
    if kind == "w1":
        twin = KERNELS / "train-w1check"
        twin.mkdir(parents=True, exist_ok=True)
        (twin / "run.py").write_text(TRAIN_RUN.format(code_sha=code_sha, code_dataset=CODE_DATASET, plan="w1check"),
                                     encoding="utf-8")
        (twin / "kernel-metadata.json").write_text(dump({
            **metadata, "id": KERNEL_SLUGS["train-w1check"], "title": "Neural Edge PiDi train w1check"}), encoding="utf-8")
    report = {"built_at": now(), "kind": kind, "code_manifest_sha256": code_sha, "files": len(manifest),
              "plan_sha256": sha(PLANS / f"{kind}.json"), "recipe_sha256": _recipe_sha(),
              "run_py_sha256": sha(kernel / "run.py"), "runs": [r["name"] for r in plan["runs"]]}
    (HERE / "build_manifest.json").write_text(dump(report), encoding="utf-8")
    print(dump(report))
    return 0


def _voc_standin(code: Path, folder: Path, count: int = 24) -> str:
    """Smoke only: swap the VOC split of a *copy* of code/ for synthetic images and pack them.

    The real pack needs VOC images, which stay off this machine. Returns the copy's manifest hash.
    """
    import zipfile

    import cv2
    import numpy as np

    from pidiedge import pidi_voc as pv

    rng, records, entries, files = np.random.default_rng(0), [], [], {}
    for i in range(count):
        edges = np.zeros((375 if i % 2 else 281, 500), bool)  # some are shorter than the 320 crop, as in VOC
        edges[100 + i], edges[:, 200 + i] = True, True
        image = cv2.imencode(".jpg", rng.integers(0, 255, (*edges.shape, 3)).astype(np.uint8))[1].tobytes()
        png = cv2.imencode(".png", edges.astype(np.uint8) * 255)[1].tobytes()
        name = f"standin_{i:03d}"
        records.append({"image_id": name, "height": edges.shape[0], "width": edges.shape[1],
                        "edge_bits_sha256": pv.edge_bits_sha256(edges)})
        entries.append({"image_id": name, "image_sha256": hashlib.sha256(image).hexdigest()})
        files |= {f"images/{name}.jpg": image, f"edges/{name}.png": png}
    folder.mkdir(parents=True)
    with zipfile.ZipFile(folder / pv.PACK_NAME, "w") as pack:
        for name, data in files.items():
            pack.writestr(name, data)
        pack.writestr("manifest.json", json.dumps({
            "version": pv.PACK_VERSION, "context_sha1": pv.CONTEXT_SHA1, "images": count,
            "voc_tar_sha256": "stand-in", "entries": entries}))
    split = code / "splits" / "voc_context" / "train.jsonl"
    split.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    manifest = json.loads((code / "CODE_SHA256.json").read_text())
    manifest["splits/voc_context/train.jsonl"] = sha(split)
    (code / "CODE_SHA256.json").write_text(dump(manifest), encoding="utf-8")
    return sha(code / "CODE_SHA256.json")


def command_smoke_train(args: argparse.Namespace) -> int:
    """Dry run of the generated kernel on CPU: fake /kaggle/input with the same folder layout,
    every run shrunk to a few steps. Checks hashes, checkpoints and the output manifest."""
    import torch

    from pidiedge.pidi_edge import build_pidi_edge

    built = json.loads((HERE / "build_manifest.json").read_text())
    kind = args.plan or built["kind"]
    kernel = _load_kernel(f"train-{kind}")
    with tempfile.TemporaryDirectory() as tmp:
        inputs, work = Path(tmp) / "input", Path(tmp) / "working"
        shutil.copytree(CODE, inputs / "datasets" / OWNER / "neural-edge-pidi-code")
        expected_pairs = {"biped2": 160, "bsds500": 200}
        if _uses_voc(kind):
            kernel.EXPECTED_CODE_MANIFEST_SHA256 = _voc_standin(
                inputs / "datasets" / OWNER / "neural-edge-pidi-code", inputs / "notebooks" / "voc-pack")
            expected_pairs["voc_context"] = 24
        biped = inputs / "datasets" / "xavysp" / "biped"
        for split in ("train",):
            for record in _records_v2(split):
                for key in ("source_path", "target_path"):
                    rel = record[key].split("xavysp/biped/", 1)[1]
                    (biped / rel).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(BIPED_ROOT / rel, biped / rel)
        bsds = inputs / "datasets" / "balraj98" / "bsds500"
        shutil.copytree(BSDS_ROOT / "images" / "train", bsds / "images" / "train")
        shutil.copytree(BSDS_ROOT / "ground_truth" / "train", bsds / "ground_truth" / "train")
        started = time.time()
        summary = kernel.main(input_root=inputs, work=work, device="cpu", step_scale=args.step_scale)
        out = work / kind
        sums = json.loads((out / "SHA256SUMS.json").read_text())
        bad = [name for name, value in sums.items() if sha(out / name) != value]
        errors = [r for r in summary["runs"] if "error" in r or "skipped" in r]
        checkpoints = sorted(p.relative_to(out).as_posix() for p in out.rglob("state_*.pt"))
        for path in out.rglob("state_*.pt"):  # every checkpoint must rebuild exactly
            state = torch.load(path, map_location="cpu", weights_only=False)
            build_pidi_edge(state["variant"], **state["overrides"]).load_state_dict(state["model"])
        if args.keep:  # keep the tiny checkpoints to dry-run score-train on them
            keep = TRAIN_RUNS / "smoke" / kind / "output_smoke"
            if keep.exists():
                shutil.rmtree(keep)
            shutil.copytree(out, keep / kind)
        report = {"smoke_at": now(), "kind": kind, "seconds": round(time.time() - started, 1),
                  "step_scale": args.step_scale, "train_pairs": summary["train_pairs"],
                  "runs": [{k: r.get(k) for k in ("name", "steps", "final_loss", "error")} for r in summary["runs"]],
                  "checkpoints": checkpoints, "hash_mismatches": bad, "source_removed": not (work / "source_pidi").exists(),
                  "code_manifest_sha256": built["code_manifest_sha256"],
                  "voc": "synthetic stand-in images" if _uses_voc(kind) else None}
    if bad or errors or summary["train_pairs"] != expected_pairs:
        raise SystemExit(f"smoke failed: {dump(report)}")
    (HERE / f"smoke_train_{kind}.json").write_text(dump(report), encoding="utf-8")
    print(dump(report))
    return 0


def _records_v2(split: str) -> list[dict]:
    lines = (SPLITS / "biped2" / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _project_full_session(summary: dict, full: dict, checks: dict) -> dict:
    """From the rehearsal's speed: how long each lane of the full plan would take, and whether to launch it."""
    speed = {r["name"]: r["steps_per_second"] for r in summary["runs"] if r.get("steps_per_second")}
    steps = {r["name"]: r["steps"] for r in full["runs"]}
    complete = set(speed) == set(steps) and not checks["runs_failed"]
    start = summary.get("data_seconds", 0.0) / 3600
    lanes = [round(start + sum(steps[n] / speed[n] for n in lane) / 3600, 2) for lane in full["lanes"]] \
        if complete else None
    good = all(checks[k] for k in ("hashes_ok", "t4", "code_manifest_ok", "step_scale_1"))
    return {"projected_lane_hours": lanes, "gpus": summary.get("gpus"),
            "ready_for_full": bool(good and lanes and max(lanes) <= W1_SESSION_HOURS
                                   and (summary.get("gpus") or 0) >= full["min_gpus"])}


def command_fetch_train(args: argparse.Namespace) -> int:
    """Download a training kernel's output into runs/neural_edge_pidi/train/<kind>/ and verify it."""
    kind = args.kind
    target = TRAIN_RUNS / kind / f"output_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    target.mkdir(parents=True, exist_ok=True)
    kaggle("kernels", "output", KERNEL_SLUGS[f"train-{kind}"], "-p", str(target), timeout=3 * 3600)
    out = target / kind
    sums = json.loads((out / "SHA256SUMS.json").read_text())
    summary = json.loads((out / "summary.json").read_text())
    env = json.loads((out / "environment.json").read_text())
    launched = json.loads((RUNS / f"train-{kind}" / "launch_attempt.json").read_text())
    bad = [name for name, value in sums.items() if not (out / name).exists() or sha(out / name) != value]
    checks = {"hashes_ok": not bad, "files": len(sums), "gpu": env.get("gpu"), "t4": "T4" in str(env.get("gpu")),
              "code_manifest_ok": env["code_manifest_sha256"] == launched["build"]["code_manifest_sha256"],
              "step_scale_1": summary["step_scale"] == 1.0,
              "runs_ok": [r["name"] for r in summary["runs"] if "error" not in r and "skipped" not in r],
              "runs_failed": [r["name"] for r in summary["runs"] if "error" in r or "skipped" in r],
              "total_hours": summary.get("total_hours"), "code_manifest_sha256": env["code_manifest_sha256"]}
    if kind == "w1check":
        checks |= _project_full_session(summary, json.loads((PLANS / "w1.json").read_text(encoding="utf-8")), checks)
    (target / "verification.json").write_text(dump(checks), encoding="utf-8")
    print(dump(checks))
    for row in summary["runs"]:
        print(json.dumps({k: row.get(k) for k in ("name", "steps_per_second", "seconds", "final_loss",
                                                  "peak_memory_mb", "error")}))
    return 0 if checks["hashes_ok"] and checks["t4"] and checks["code_manifest_ok"] else 1


def _score_job(job):
    """Worker: official counts for one uint8 probability map against its truths.

    Returns SEval counts (NMS + thinning, the headline metric), the AC crispness of
    the map and, when asked, CEval counts (raw map, no NMS, no thinning).
    """
    from pidiedge import pidi_data as pd
    from pidiedge import pidi_eval as pe

    probability_u8, truth_kind, truth_path, ceval = job
    if truth_kind == "png":
        import cv2

        truths = [cv2.imread(str(truth_path), cv2.IMREAD_GRAYSCALE) >= 128]
    else:
        truths = list(pd.read_bsds_boundaries(Path(truth_path)))
    probability = probability_u8.astype("float32") / 255.0
    nms = pe.edges_nms(probability)
    return {"seval": pe.evaluate_image(nms, truths), "ac": pe.crispness(probability, nms),
            "ceval": pe.evaluate_image(probability, truths, thin_prediction=False) if ceval else None}


def _score_sets(images: int, train_gap: bool) -> dict:
    """Validation sets (and optional train subsets for the train/val gap), hash-checked."""
    import cv2

    sets = {}
    biped_val = _records_v2("validation")
    bsds_val = _bsds_records("validation")
    chosen = {"biped2_val": [("png", r) for r in biped_val], "bsds_val": [("mat", r) for r in bsds_val]}
    uded = SPLITS / "uded" / "all.jsonl"
    if uded.exists():  # the 25 development images; the 5 overlapping ones wait for the final benchmark
        chosen["uded_dev"] = [("uded", r) for r in _jsonl(uded) if r["dev"]]
    if train_gap:
        chosen["biped2_train40"] = [("png", r) for r in _records_v2("train")[:40]]
        chosen["bsds_train40"] = [("mat", r) for r in _bsds_records("train")[:40]]
    for name, rows in chosen.items():
        rows = rows[:images] if images else rows
        items = []
        for kind, r in rows:
            if kind == "uded":
                image_path, truth_path = UDED_ROOT / r["image_relpath"], UDED_ROOT / r["gt_relpath"]
                ok = sha(image_path) == r["image_sha256"] and sha(truth_path) == r["gt_sha256"]
                kind = "png"
            elif kind == "png":
                image_path = BIPED_ROOT / r["source_path"].split("xavysp/biped/", 1)[1]
                truth_path = BIPED_ROOT / r["target_path"].split("xavysp/biped/", 1)[1]
                ok = sha(image_path) == r["source_sha256"] and sha(truth_path) == r["target_sha256"]
            else:
                image_path, truth_path = BSDS_ROOT / r["source_relpath"], BSDS_ROOT / r["truth_relpath"]
                ok = sha(image_path) == r["source_sha256"] and sha(truth_path) == r["truth_sha256"]
            if not ok:
                raise SystemExit(f"hash mismatch in {name}: {image_path.name}")
            items.append((cv2.imread(str(image_path), cv2.IMREAD_COLOR), kind, truth_path))
        sets[name] = items
    return sets


def command_score_train(args: argparse.Namespace) -> int:
    """Official scores on BIPEDv2 val, BSDS val and UDED-dev for every checkpoint of a run.

    SEval ODS/OIS/AP (headline) and AC for every set; CEval with ``--ceval``. The test
    sets stay closed. ``--train-gap`` also scores 40 train images per dataset, so
    over-fitting (data-limited) can be told apart from under-training. Per-image counts
    are kept in ``counts/`` for the paired bootstrap of ``compare-train``. Sets already
    scored for a checkpoint are not scored again.
    """
    from concurrent.futures import ProcessPoolExecutor

    import numpy as np
    import torch

    from pidiedge import pidi_eval as pe
    from pidiedge import pidi_train as pt
    from pidiedge.pidi_edge import build_pidi_edge, reparameterize

    torch.set_num_threads(args.threads)
    if (PLANS / f"{args.kind}.json").exists() and "validation" in _plan_splits(args.kind):
        raise SystemExit(f"{args.kind} trained on the validation images: its val scores mean nothing (E9 → tests)")
    root = Path(args.dir) if args.dir else sorted((TRAIN_RUNS / args.kind).glob("output_*"))[-1]
    out = root / args.kind
    sets = _score_sets(args.images, args.train_gap)
    scores_path = root / "scores.json"
    counts_dir = root / "counts"
    scores = json.loads(scores_path.read_text()) if scores_path.exists() else {}
    checkpoints = sorted(out.glob("runs/*/state_*.pt"))
    if args.runs:
        checkpoints = [c for c in checkpoints if c.parent.name in args.runs]
    if args.last_only:
        last = {}
        for c in checkpoints:
            last[c.parent.name] = c
        checkpoints = list(last.values())
    with ProcessPoolExecutor(args.workers) as pool:
        for path in checkpoints:
            key = f"{path.parent.name}/{path.stem}"
            row = dict(scores.get(key, {})) if not args.images else {}
            todo = {name: items for name, items in sets.items()
                    if args.force or name not in row or (args.ceval and "ceval" not in row[name])}
            if not todo:
                continue
            state = torch.load(path, map_location="cpu", weights_only=False)
            model = build_pidi_edge(state["variant"], **state["overrides"])
            model.load_state_dict(state["model"])
            deploy = reparameterize(model).eval()
            row.update({"run": path.parent.name, "step": state["step"], "variant": state["variant"],
                        "overrides": state["overrides"]})
            for name, items in todo.items():
                maps = [np.round(pt.predict_probability(deploy, image) * 255).astype(np.uint8) for image, _, _ in items]
                jobs = [(m, kind, truth, args.ceval) for m, (_, kind, truth) in zip(maps, items)]
                results = list(pool.map(_score_job, jobs))
                seval = [r["seval"] for r in results]
                summary = pe.summarize(seval)
                entry = {k: summary[k] for k in ("ods", "ois", "ap")}
                entry["ods_threshold"] = summary["ods_threshold"]
                entry["ac"] = float(np.mean([r["ac"] for r in results]))
                arrays = {"seval": pe.stack_counts(seval)}
                if args.ceval:
                    ceval = [r["ceval"] for r in results]
                    entry["ceval"] = {k: pe.summarize(ceval)[k] for k in ("ods", "ois", "ap")}
                    arrays["ceval"] = pe.stack_counts(ceval)
                row[name] = entry
                if not args.images:
                    counts_dir.mkdir(exist_ok=True)
                    np.savez_compressed(counts_dir / f"{path.parent.name}__{path.stem}__{name}.npz", **arrays)
            scores[key] = row
            print(key, json.dumps({k: {m: round(v[m], 4) for m in ("ods", "ois", "ap", "ac") if m in v}
                                   for k, v in row.items() if isinstance(v, dict) and "ods" in v}), flush=True)
            if not args.images:
                scores_path.write_text(dump(scores), encoding="utf-8")
    return 0


def _counts(spec: str, set_name: str, metric: str = "seval"):
    """``<output dir>::<run>/<state stem>`` → the saved per-image counts of one set."""
    import numpy as np

    folder, _, key = spec.partition("::")
    run, stem = key.split("/")
    path = Path(folder) / "counts" / f"{run}__{stem}__{set_name}.npz"
    if not path.exists():
        raise SystemExit(f"no saved counts for {spec} on {set_name}: run score-train first")
    return np.load(path)[metric]


def command_compare_train(args: argparse.Namespace) -> int:
    """Pre-registered decision: candidate vs baseline with a paired bootstrap per set.

    ``--rule screen`` (default): ΔODS on the target set ≥ +0.003 with a 95 % interval above
    0, and no guard set (the other val, UDED-dev) drops by more than 0.003.
    ``--rule row`` (R1, wave 1): the same gain; a per-dataset recipe has no guard sets.
    ``--rule noninferior`` (wave 1, slim Small): the interval on the target stays above
    −0.003 and UDED-dev does not drop by more than 0.003. Speed is checked apart.
    """
    from pidiedge import pidi_eval as pe

    report = {"baseline": args.baseline, "candidate": args.candidate, "target": args.target, "sets": {}}
    for name in ("bsds_val", "biped2_val", "uded_dev"):
        try:
            a, b = _counts(args.baseline, name), _counts(args.candidate, name)
        except SystemExit as exc:
            report["sets"][name] = {"missing": str(exc)}
            continue
        report["sets"][name] = pe.paired_bootstrap(a, b, args.resamples, seed=0)
    target = report["sets"][args.target]
    guards = {k: v for k, v in report["sets"].items() if k != args.target}
    if "missing" in target or any("missing" in g for g in guards.values()):
        report["decision"] = "incomplete: score every set for both checkpoints first"
    else:
        if args.rule == "noninferior":
            gain = target["ci95"][0] > -PREREG_MAX_DROP
            safe = guards["uded_dev"]["delta"] >= -PREREG_MAX_DROP
        else:
            gain = target["delta"] >= PREREG_MIN_GAIN and target["ci95"][0] > 0
            safe = args.rule == "row" or all(g["delta"] >= -PREREG_MAX_DROP for g in guards.values())
        report["rule"] = args.rule
        report["decision"] = "adopt" if gain and safe else "reject"
        report["reasons"] = {"target_gain_ok": gain, "guards_ok": safe}
    print(dump(report))
    if args.save:
        Path(args.save).write_text(dump(report), encoding="utf-8")
    return 0


# ------------------------------------------------------------- wave 1: speed and decision
W1_COLAB_CONTROLS = {"c_bsds": ("r1", "r_bsds_voc21_40k"), "c_biped": ("r1", "r_biped_40k")}  # the Colab runs
W1_MARGIN = 0.005      # amendment of 2026-12-24, rule N
W1_PORT_MIN_ODS = 0.745


def _latest(kind: str) -> Path:
    found = sorted((TRAIN_RUNS / kind).glob("output_*"))
    if not found:
        raise SystemExit(f"no output of {kind}: run fetch-train first")
    return found[-1]


def command_speed_w1(args: argparse.Namespace) -> int:
    """Trained slim Small against its control in ONNX Runtime: 1280×720, 1 and 6 threads, interleaved."""
    import numpy as np
    import onnxruntime as ort
    import torch

    from pidiedge.pidi_edge import build_pidi_edge, reparameterize

    class Exported(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, x):
            return self.model.forward_export(x)

    root = Path(args.dir) if args.dir else _latest("w1")
    x = np.random.default_rng(0).random((1, 3, 720, 1280), np.float32)
    report = {"created": now(), "cpu": platform.processor(), "onnxruntime": ort.__version__, "torch": torch.__version__,
              "input": [720, 1280], "warmup": args.warmup, "rounds": args.rounds, "models": {}}
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("c_biped_s0", "w1_slim"):
            path = sorted((root / args.kind / "runs" / name).glob("state_*.pt"))[-1]
            state = torch.load(path, map_location="cpu", weights_only=False)
            model = build_pidi_edge(state["variant"], **state["overrides"])
            model.load_state_dict(state["model"])
            model = reparameterize(model.eval()).eval()
            target = Path(tmp) / f"{name}.onnx"
            with torch.inference_mode():
                torch.onnx.export(Exported(model), (torch.rand(1, 3, 320, 320),), str(target), input_names=["x"],
                                  output_names=["y"], dynamic_axes={"x": {2: "h", 3: "w"}, "y": {2: "h", 3: "w"}},
                                  opset_version=18, dynamo=False)
                expected = model(torch.from_numpy(x)).numpy()
            session = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
            gap = float(np.abs(session.run(None, {"x": x})[0] - expected).max())
            if gap > 1e-4:
                raise SystemExit(f"{name}: the ONNX model differs from PyTorch by {gap:.1e}")
            report["models"][name] = {"checkpoint": path.name, "sha256": sha(path), "max_gap_to_pytorch": gap,
                                      "parameters": sum(p.numel() for p in model.parameters())}
        for threads in (1, 6):
            sessions = {}
            for name in report["models"]:
                options = ort.SessionOptions()
                options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
                sessions[name] = ort.InferenceSession(str(Path(tmp) / f"{name}.onnx"), options,
                                                      providers=["CPUExecutionProvider"])
            times = {name: [] for name in sessions}
            for turn in range(args.warmup + args.rounds):
                for name in (list(sessions) if turn % 2 else list(sessions)[::-1]):  # neither model always goes first
                    started = time.perf_counter()
                    sessions[name].run(None, {"x": x})
                    if turn >= args.warmup:
                        times[name].append(1000 * (time.perf_counter() - started))
            for name, values in times.items():
                q1, median, q3 = (round(float(v), 1) for v in np.percentile(values, [25, 50, 75]))
                report["models"][name][f"ms_{threads}t"] = {"median": median, "q1": q1, "q3": q3}
            del sessions
    models = report["models"]
    report["slim_is_faster"] = all(models["w1_slim"][k]["median"] < models["c_biped_s0"][k]["median"]
                                   for k in ("ms_1t", "ms_6t"))
    (root / "speed_w1.json").write_text(dump(report), encoding="utf-8")
    print(dump(report))
    return 0


def _w1_decisions(load, speed: dict | None, resamples: int = 1000) -> dict:
    """Every pre-registered verdict of wave 1. ``load(run, set)`` returns the saved per-image counts."""
    from pidiedge import pidi_eval as pe

    bsds, biped = ("c_bsds_s0", "c_bsds_s1"), ("c_biped_s0", "c_biped_s1")
    sets = ("bsds_val", "biped2_val", "uded_dev")

    def against(controls, run):
        return {s: pe.control_bootstrap([load(c, s) for c in controls], load(run, s), resamples) for s in sets}

    # What the score moves when nothing changes: another seed, and the Colab run of the same recipe and seed.
    noise = {family: {"seed_1_minus_seed_0": pe.paired_bootstrap(load(pair[0], s), load(pair[1], s), resamples),
                      "kaggle_minus_colab": pe.paired_bootstrap(load(W1_COLAB_CONTROLS[family][1], s), load(pair[0], s),
                                                                resamples)}
             for family, pair, s in (("c_bsds", bsds, "bsds_val"), ("c_biped", biped, "biped2_val"))}
    steady = {family: abs(rows["seed_1_minus_seed_0"]["delta"]) <= PREREG_MIN_GAIN for family, rows in noise.items()}
    verdicts = {}
    for run in ("w1_voc_official", "w1_reflect", "w1_selfdistill"):  # rule M
        rows = against(bsds, run)
        target = rows["bsds_val"]
        passed = target["delta"] >= PREREG_MIN_GAIN and target["ci95"][0] > 0
        verdicts[run] = {"rule": "M", "passes": bool(passed), "sets": rows,
                         "note": None if passed or steady["c_bsds"] else "undecided: the controls differ by more than the gain"}
    rows = against(biped, "w1_slim")  # rule N
    accurate = rows["biped2_val"]["ci95"][0] > -W1_MARGIN and rows["uded_dev"]["delta"] >= -W1_MARGIN
    verdicts["w1_slim"] = {
        "rule": "N", "sets": rows, "accuracy_ok": bool(accurate), "speed_ok": speed and speed["slim_is_faster"],
        "passes": None if speed is None else bool(accurate and speed["slim_is_faster"]),
        "passes_the_first_version_of_the_rule": bool(rows["biped2_val"]["ci95"][0] > -PREREG_MAX_DROP
                                                     and rows["uded_dev"]["delta"] >= -PREREG_MAX_DROP)}
    ods = float(pe.ods_of(load("w1_port_wd0", "bsds_val")))
    verdicts["w1_port_wd0"] = {"rule": "check", "ods": ods, "passes": ods >= W1_PORT_MIN_ODS}
    return {"noise": noise, "controls_are_steady": steady, "verdicts": verdicts,
            "adopted": [], "next": "whatever passes is repeated with seeds 1 and 2 (wave 4); one seed adopts nothing"}


def command_decide_w1(args: argparse.Namespace) -> int:
    """Apply the wave-1 rules to the scored output, all at once, and write the report."""
    root = Path(args.dir) if args.dir else _latest("w1")
    checks = json.loads((root / "verification.json").read_text())
    if not (checks["hashes_ok"] and checks["t4"] and checks["code_manifest_ok"] and checks["step_scale_1"]):
        raise SystemExit("the output did not pass fetch-train: nothing is decided on it")
    if checks["runs_failed"]:
        raise SystemExit(f"unfinished runs, nothing is decided: {checks['runs_failed']}")
    colab = {run: _latest(kind) for kind, run in W1_COLAB_CONTROLS.values()}

    def load(run, name):
        return _counts(f"{colab.get(run, root)}::{run}/state_040000", name)

    speed_path = root / "speed_w1.json"
    speed = json.loads(speed_path.read_text()) if speed_path.exists() else None
    report = {"created": now(), "output": root.name, "code_manifest_sha256": checks["code_manifest_sha256"],
              "rules": "README.md, section 'Ola 1' (2026-12-21, amended 2026-12-24)", "speed": speed,
              **_w1_decisions(load, speed, args.resamples)}
    (root / "decision_w1.json").write_text(dump(report), encoding="utf-8")
    for run, row in report["verdicts"].items():
        target = row.get("sets", {}).get("biped2_val" if run == "w1_slim" else "bsds_val")
        detail = f"{target['delta']:+.4f} [{target['ci95'][0]:+.4f}, {target['ci95'][1]:+.4f}]" if target else f"{row['ods']:.4f}"
        print(f"{run}: {detail} passes={row['passes']} {row.get('note') or ''}")
    print(dump({"controls_are_steady": report["controls_are_steady"], "report": str(root / "decision_w1.json")}))
    return 0


# ------------------------------------------------------------- wave 1: the whole launch, step by step
W1_NOT_BEFORE = datetime(2026, 12, 25, 21, 0, tzinfo=timezone.utc)  # agreed start time


def _say(text: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {text}"
    print(line, flush=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    with open(RUNS / "run_w1.log", "a", encoding="utf-8") as log:
        log.write(line + "\n")


def _wait_kernel(kind: str, hours: float, every: float) -> None:
    """Wait for a Kaggle kernel; a failed query is repeated, a failed kernel stops everything."""
    limit, last = time.time() + 3600 * hours, None
    while time.time() < limit:
        text = kaggle("kernels", "status", KERNEL_SLUGS[kind], check=False).stdout
        status = text.split("KernelWorkerStatus.")[-1].split('"')[0].strip() if "KernelWorkerStatus." in text else "unknown"
        if status != last:
            _say(f"{kind}: {status}")
            last = status
        if status == "COMPLETE":
            return
        if status.startswith(("ERROR", "CANCEL")):
            raise SystemExit(f"{kind} ended as {status}: read its log on Kaggle before going on")
        time.sleep(every)
    raise SystemExit(f"{kind} did not finish in {hours} h")


def _wait_code_dataset(code_sha: str, minutes: float = 30, every: float = 30) -> None:
    """A new dataset version takes a while to be served; a kernel started before would mount the old code."""
    limit = time.time() + 60 * minutes
    while time.time() < limit:
        with tempfile.TemporaryDirectory() as tmp:
            kaggle("datasets", "download", CODE_DATASET, "-f", "CODE_SHA256.json", "-p", tmp, "-o", "-q", check=False)
            served = Path(tmp) / "CODE_SHA256.json"
            if served.exists() and sha(served) == code_sha:
                return
        time.sleep(every)
    raise SystemExit("Kaggle is still not serving the uploaded code")


def _only_one_run_w1():
    """Hold a lock file while run-w1 works; the system releases it if the process dies."""
    RUNS.mkdir(parents=True, exist_ok=True)
    handle = open(RUNS / "run_w1.lock", "a+")
    try:
        if sys.platform == "win32":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise SystemExit("run-w1 is already working in another process: see run_w1.log") from None
    return handle


def command_run_w1(args: argparse.Namespace) -> int:
    """Everything from the upload to the verdicts. Each finished step is skipped, so it can be started again."""
    with _only_one_run_w1():
        return _run_w1(args)


def _run_w1(args: argparse.Namespace) -> int:
    if datetime.now(timezone.utc) < W1_NOT_BEFORE:
        raise SystemExit(f"not before {W1_NOT_BEFORE.astimezone():%Y-%m-%d %H:%M} (local time)")
    built = json.loads((HERE / "build_manifest.json").read_text())
    code_sha = built["code_manifest_sha256"]
    if built.get("kind") != "w1" or sha(CODE / "CODE_SHA256.json") != code_sha:
        raise SystemExit("the current build is not wave 1")
    changed = [n for n, v in json.loads((CODE / "CODE_SHA256.json").read_text()).items() if sha(CODE / n) != v]
    if changed:
        raise SystemExit(f"code/ changed after the build: {changed[:3]}")

    def launch(kind):
        command_launch(argparse.Namespace(kind=kind))
        _say(f"{kind}: launched")

    decided = sorted((TRAIN_RUNS / "w1").glob("output_*/decision_w1.json"))
    if decided:
        print(f"wave 1 is already decided: {decided[-1]}")
        return 0

    def fetched(kind):
        done = sorted((TRAIN_RUNS / kind).glob("output_*/verification.json"))
        return json.loads(done[-1].read_text()) if done else None

    uploaded = HERE / "uploaded_code.json"
    if not uploaded.exists() or json.loads(uploaded.read_text())["code_manifest_sha256"] != code_sha:
        _say(f"uploading the code {code_sha[:12]}")
        command_upload_code(args)
    _wait_code_dataset(code_sha)
    _say("Kaggle serves this exact code")
    if not _launched("voc-pack"):
        launch("voc-pack")
    _wait_kernel("voc-pack", 3, args.every)

    check = fetched("w1check")
    if not check or check["code_manifest_sha256"] != code_sha:
        record = RUNS / "train-w1check" / "launch_attempt.json"
        if not record.exists() or json.loads(record.read_text())["build"]["code_manifest_sha256"] != code_sha:
            _say(f"GPU quota before the rehearsal: {_gpu_quota()[0]:.2f} h")
            launch("train-w1check")
        _wait_kernel("train-w1check", 2, args.every)
        command_fetch_train(argparse.Namespace(kind="w1check"))
        check = fetched("w1check")
        _say(f"GPU quota after the rehearsal: {_gpu_quota()[0]:.2f} h (session: {check['total_hours']} h)")
    _say(f"rehearsal: ready={check['ready_for_full']}, lanes {check['projected_lane_hours']} h, GPUs {check['gpus']}")
    if not check["ready_for_full"]:
        raise SystemExit("the rehearsal did not pass: the full training is not launched")
    if args.only_check:
        return 0

    if not _launched("train-w1"):
        need = json.loads((PLANS / "w1.json").read_text(encoding="utf-8"))["min_quota_hours"]
        limit = time.time() + 3600 * args.quota_wait_hours
        while (quota := _gpu_quota())[0] < need:
            if time.time() > limit:
                raise SystemExit(f"still {quota[0]:.2f} h of quota; it should have been renewed at {quota[1]} UTC")
            _say(f"{quota[0]:.2f} h of quota left, {need} h needed; renewed at {quota[1]} UTC")
            time.sleep(args.quota_every)
        _say(f"GPU quota before training: {quota[0]:.2f} h")
        launch("train-w1")
    _wait_kernel("train-w1", 13, args.every)
    if not fetched("w1") and command_fetch_train(argparse.Namespace(kind="w1")):
        raise SystemExit("the downloaded output did not verify")
    _say(f"GPU quota after training: {_gpu_quota()[0]:.2f} h")
    for step in (["score-train", "w1", "--last-only"], ["speed-w1"], ["decide-w1"]):
        _say(" ".join(step))
        subprocess.run([sys.executable, "-P", str(HERE / "manage.py"), *step], check=True)
    _say("wave 1 finished: see decision_w1.json")
    return 0


# ------------------------------------------------------------------------ Colab (E1+)
COLAB = HERE / "colab"
COLAB_KINDS = ("e1", "e1b", "e2", "e3", "audit", "r1", "s1", "s2", "e9a", "e9b")
# E2 outcome → per-batch (bsds_mix, voc_mix); BIPEDv2 takes the rest.
E2_MIXES = {"none": (0.5, 0.0), "small_voc11": (0.25, 0.25), "small_voc12": (1 / 3, 1 / 6)}


def _plan_splits(kind: str) -> tuple[str, ...]:
    """The splits plans/<kind>.json trains on: ("train",), or ("train", "validation") in E9."""
    plan = json.loads((PLANS / f"{kind}.json").read_text(encoding="utf-8"))
    return tuple(plan.get("train_splits", ["train"]))


def _uses_voc(kind: str) -> bool:
    """Whether plans/<kind>.json has a run that reads the VOC Context pack."""
    plan = json.loads((PLANS / f"{kind}.json").read_text(encoding="utf-8"))
    return any(run.get("voc_mix") for run in plan["runs"])
COLAB_RUN = """\"\"\"PiDi-Edge · Colab training, plan "{plan}" (generated by manage.py build-colab).

Resumable: outputs live on Google Drive; running this again after a disconnect skips
finished runs and continues the interrupted one from its last saved step. The code is
accepted only if its manifest has the frozen SHA-256; BIPEDv2/BSDS500 files are checked
against the frozen manifests. No test image is read; validation images only if the plan trains on them (E9).
\"\"\"
import hashlib
import json
import shutil
import sys
from pathlib import Path

EXPECTED_CODE_MANIFEST_SHA256 = "{code_sha}"
PLAN = "{plan}"


def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _frozen_package(code, payload):
    \"\"\"Check the code against its frozen manifest, copy it to ``payload`` and import from there.\"\"\"
    code, payload = Path(code), Path(payload)
    if sha(code / "CODE_SHA256.json") != EXPECTED_CODE_MANIFEST_SHA256:
        raise RuntimeError("code manifest does not match this notebook's build")
    for name, expected in json.loads((code / "CODE_SHA256.json").read_text()).items():
        if sha(code / name) != expected:
            raise RuntimeError(f"code integrity failure: {{name}}")
    if payload.exists():
        shutil.rmtree(payload)
    shutil.copytree(code, payload)
    sys.path.insert(0, str(payload))
    for name in [m for m in sys.modules if m.split(".")[0] == "pidiedge"]:
        del sys.modules[name]
    import pidiedge.pidi_kaggle as pk
    if not Path(pk.__file__).resolve().is_relative_to(payload.resolve()):
        raise RuntimeError("pidi_kaggle was not imported from the frozen code")
    return pk


def main(code, input_root, work, device="cuda", step_scale=1.0, payload=Path("/content/source_pidi"),
         voc_pack=None, teacher_pack=None):
    pk = _frozen_package(code, payload)
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    return pk.main(Path(payload), Path(input_root), work, PLAN, EXPECTED_CODE_MANIFEST_SHA256, device, step_scale,
                   voc_pack=voc_pack, teacher_pack=teacher_pack)


def teacher_inputs(code, input_root, folder, payload=Path("/content/source_pidi")):
    \"\"\"E5: write the frozen train images (BSDS500, BIPEDv2) for DiffusionEdge's demo.py.\"\"\"
    pk = _frozen_package(code, payload)
    from pidiedge import pidi_teacher
    biped, bsds = pk.load_training_data(Path(payload), Path(input_root))
    folder = Path(folder)
    return {{"bsds": len(pidi_teacher.write_inputs(bsds, folder / "bsds")),
            "biped": len(pidi_teacher.write_inputs(biped, folder / "biped"))}}


def pack_teacher(code, input_root, outputs, out_zip, meta, payload=Path("/content/source_pidi")):
    \"\"\"E5: pack DiffusionEdge's maps (``outputs``: folder with bsds/ and biped/) for training.\"\"\"
    pk = _frozen_package(code, payload)
    from pidiedge import pidi_teacher
    biped, bsds = pk.load_training_data(Path(payload), Path(input_root))
    outputs = Path(outputs)
    report = pidi_teacher.pack({{"bsds": (bsds, outputs / "bsds"), "biped": (biped, outputs / "biped")}},
                               Path(out_zip), meta)
    print(json.dumps(report, indent=2))
    return report


def prepare_voc(code, voc_tar, context_tar, out_zip, payload=Path("/content/source_pidi")):
    \"\"\"Build the VOC Context pack (E2) from the official archives, checked against the frozen split.\"\"\"
    _frozen_package(code, payload)
    from pidiedge import pidi_voc
    records = [json.loads(line) for line in
               (Path(payload) / "splits" / "voc_context" / "train.jsonl").read_text().splitlines() if line.strip()]
    report = pidi_voc.prepare(records, Path(voc_tar), Path(context_tar), Path(out_zip))
    print(json.dumps(report, indent=2))
    return report
"""


def _colab_plan(kind: str, args: argparse.Namespace) -> dict:
    """E1 (pre-registered 2026-12-11): the diag's adopted baseline with augment="full"."""
    if kind == "e1":
        spec = _spec("small_full", "small", args.steps, 0, True, False, 4)
        spec.update({"augment": "full", "resume_every": args.resume_every, "prefetch": True})
        return {"runs": [spec], "max_hours": args.max_hours}
    if kind == "e1b":  # pre-registered 2026-12-12: the same baseline, augmentation without shrinking
        runs = []
        for name, augment in (("small_rot16", "rot16"), ("small_rot16_up", "rot16_up")):
            spec = _spec(name, "small", args.steps, 0, True, False, 4)
            spec.update({"augment": augment, "resume_every": args.resume_every, "prefetch": True})
            runs.append(spec)
        return {"runs": runs, "max_hours": args.max_hours}
    if kind == "e2":  # pre-registered 2026-12-11 (E2 row); VOC:BSDS ratios fixed 2026-12-12, before any VOC run
        runs = []
        for name, bsds_mix, voc_mix in (("small_voc11", 0.25, 0.25), ("small_voc12", 1 / 3, 1 / 6)):
            spec = _spec(name, "small", args.steps, 0, True, False, 4)
            spec.update({"bsds_mix": bsds_mix, "voc_mix": voc_mix, "resume_every": args.resume_every,
                         "prefetch": True})
            runs.append(spec)
        return {"runs": runs, "max_hours": args.max_hours}
    if kind == "e3":  # pre-registered 2026-12-11 (E3 row) + 2026-12-12 (full arm); recipe = E2 outcome
        if args.e2_winner is None:
            raise SystemExit("e3 needs --e2-winner (none, small_voc11 or small_voc12)")
        bsds_mix, voc_mix = E2_MIXES[args.e2_winner]
        runs = []
        for name, factor, augment in (("small_ema_10k", 1, "rot90"), ("small_ema_30k", 3, "rot90"),
                                      ("small_ema_30k_full", 3, "full"), ("small_ema_60k", 6, "rot90")):
            spec = _spec(name, "small", args.steps * factor, 0, True, False, 4)
            spec.update({"bsds_mix": bsds_mix, "augment": augment, "ema_decay": 0.999,
                         "resume_every": args.resume_every, "prefetch": True})
            if voc_mix:
                spec["voc_mix"] = voc_mix
            runs.append(spec)
        return {"runs": runs, "max_hours": args.max_hours, "e2_winner": args.e2_winner}
    if kind == "audit":  # recipe audit (diagnostic, 2026-12-12): can our Small reach PiDiNet's BSDS-only 0.752?
        runs = []
        for name, steps, augment, tanimoto, optimizer, lr in (
                ("audit_bsds_rot90_10k", args.steps, "rot90", 0.3, "adamw_cosine", 2e-3),
                ("audit_pidinet_recipe_40k", 4 * args.steps, "full", 0.0, "adam_step", 5e-3),
                ("audit_ours_bsds_full_40k", 4 * args.steps, "full", 0.3, "adamw_cosine", 2e-3)):
            spec = _spec(name, "small", steps, 0, True, False, 4)
            spec.update({"bsds_mix": 1.0, "augment": augment, "tanimoto_weight": tanimoto, "optimizer": optimizer,
                         "lr": lr, "resume_every": args.resume_every, "prefetch": True})
            runs.append(spec)
        return {"runs": runs, "max_hours": args.max_hours}
    if kind == "r1":  # per-dataset recipes, pre-registered 2026-12-12 (README "Recetas por dataset")
        runs = []
        for name, bsds_mix, voc_mix, augment in (
                ("r_bsds_voc11_40k", 0.5, 0.5, "full"),
                ("r_bsds_voc21_40k", 2 / 3, 1 / 3, "full"),
                ("r_biped_40k", 0.0, 0.0, "rot90")):
            spec = _spec(name, "small", 4 * args.steps, 0, True, False, 4)
            spec.update({"bsds_mix": bsds_mix, "augment": augment, "resume_every": args.resume_every,
                         "prefetch": True})
            if voc_mix:
                spec["voc_mix"] = voc_mix
            runs.append(spec)
        return {"runs": runs, "max_hours": args.max_hours}
    if kind == "s1":  # E4-E8 screen, batch A, pre-registered 2026-12-13: one variant per idea, mixed 10k recipe
        runs = []
        for name, extra, overrides in (
                ("s_e4_selfdistill", {"ema_decay": 0.999, "self_distill": 0.8}, {}),
                ("s_e6_focal", {"loss": "focal_hybrid"}, {}),
                ("s_e6_annotator", {"random_annotator": True}, {}),
                ("s_e7_deepdilation", {}, {"dilation_from": 2}),
                ("s_e8_color", {}, {"color_stem": True})):
            spec = _spec(name, "small", args.steps, 0, True, False, 4)
            spec["overrides"].update(overrides)
            spec.update({"augment": "rot90", "resume_every": args.resume_every, "prefetch": True, **extra})
            runs.append(spec)
        return {"runs": runs, "max_hours": args.max_hours}
    if kind == "s2":  # E4-E8 screen, batch B, pre-registered 2026-12-13: same recipe and rule as S1
        runs = []
        for name, extra in (("s_e6_labellift", {"label_lift": True}),
                            ("s_e5_diffusionedge", {"teacher_weight": 0.4})):
            spec = _spec(name, "small", args.steps, 0, True, False, 4)
            spec.update({"augment": "rot90", "resume_every": args.resume_every, "prefetch": True, **extra})
            runs.append(spec)
        return {"runs": runs, "max_hours": args.max_hours}
    if kind in E9_ROWS:  # final confirmation, pre-registered 2026-12-13 (README "E9 · confirmación final")
        runs = []
        for row in E9_ROWS[kind]:
            bsds_mix, voc_mix, augment = E9_RECIPES[row]
            for seed in range(max(E9_SEEDS[row].values())):  # every size's seed 0 first, then seed 1, ...
                for variant, count in E9_SEEDS[row].items():
                    if seed >= count:
                        continue
                    spec = _spec(f"e9_{row}_{variant}_s{seed}", variant, 4 * args.steps, seed, True, False, 1)
                    spec.update({"bsds_mix": bsds_mix, "augment": augment, "resume_every": args.resume_every,
                                 "prefetch": True})
                    if voc_mix:
                        spec["voc_mix"] = voc_mix
                    runs.append(spec)
        return {"runs": runs, "max_hours": args.max_hours, "train_splits": list(E9_TRAIN_SPLITS)}
    raise SystemExit(f"unknown Colab plan {kind}")


# E9 (pre-registered 2026-12-13). Rows: the R1 recipes (BSDS: 2/3 BSDS + 1/3 VOC, full aug; BIPED: BIPEDv2
# only, rot90) and the general mixed model (50/50, rot90) for the demo and the UDED cross-dataset test.
# All 40k steps, no crisp head, final checkpoint only, trained on train+validation (the baselines' protocol).
E9_TRAIN_SPLITS = ("train", "validation")
E9_RECIPES = {"bsds": (2 / 3, 1 / 3, "full"), "biped": (0.0, 0.0, "rot90"), "general": (0.5, 0.0, "rot90")}
E9_SEEDS = {"bsds": {"small": 3, "nano": 3, "base": 2}, "biped": {"small": 3, "nano": 3, "base": 2},
            "general": {"small": 1, "nano": 1}}
E9_ROWS = {"e9a": ("bsds",), "e9b": ("biped", "general")}


VOC_PACK = "voc-context-edges-v1.zip"  # pidi_voc.PACK_NAME


TEACHER_PACK = "diffusionedge-teacher-v1.zip"  # pidi_teacher.PACK_NAME


def _uses_teacher(kind: str) -> bool:
    plan = json.loads((PLANS / f"{kind}.json").read_text(encoding="utf-8"))
    return any(run.get("teacher_weight") for run in plan["runs"])


def _teacher_cells(kind: str, zip_name: str, code, md) -> list:
    from pidiedge import pidi_teacher as te
    return [md(f"""
**E5 · DiffusionEdge teacher maps.** Built once on this GPU (~30–45 min) and kept in
`MyDrive/neural_edge_pidi/data/{TEACHER_PACK}`; later sessions reuse it. It clones
DiffusionEdge at commit `{te.REPO_COMMIT[:12]}`, downloads its official BSDS/BIPED
checkpoints (Apache-2.0, ~2.7 GB) and runs `demo.py` on the frozen **train** images only.
If anything here fails, E5 is skipped and the other runs still train.
"""), code(f"""
import hashlib, os, shutil, subprocess, sys, zipfile
from pathlib import Path
TEACHER_PACK = Path('/content/{TEACHER_PACK}')
DRIVE_TEACHER = Path('/content/drive/MyDrive/neural_edge_pidi/data/{TEACHER_PACK}')
if DRIVE_TEACHER.exists() and not TEACHER_PACK.exists():
    shutil.copy(DRIVE_TEACHER, TEACHER_PACK)

def sh(cmd, cwd=None, env=None):
    print('$', cmd, flush=True)
    r = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True,
                       env=dict(os.environ, **(env or {{}})))
    print(r.stdout[-2000:], flush=True)
    print(r.stderr[-1500:] if not r.returncode else r.stderr[:1500] + ' [...] ' + r.stderr[-1500:], flush=True)
    if r.returncode:
        raise RuntimeError('failed: ' + cmd)

def file_sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

try:
    if not TEACHER_PACK.exists():
        CODE = Path('/content/pidi_code_{kind}')
        if CODE.exists():
            shutil.rmtree(CODE)
        with zipfile.ZipFile(Path('/content/drive/MyDrive/neural_edge_pidi') / '{zip_name}') as z:
            z.extractall(CODE)
        sys.path.insert(0, str(CODE))
        import colab_run
        print(colab_run.teacher_inputs(CODE / 'code', INPUT_ROOT, '/content/te_in'))
        DE = Path('/content/DiffusionEdge')
        if not DE.exists():
            sh('git clone -q {te.REPO_URL} ' + str(DE))
        sh('git checkout -q {te.REPO_COMMIT}', cwd=DE)
        # demo.py needs these on top of Colab's torch/torchvision/accelerate/scipy/yaml; taming (LPIPS in
        # its autoencoder) goes in without deps so nothing in the training stack is up- or downgraded.
        sh('pip install -q einops ema-pytorch fvcore omegaconf')
        sh('pip install -q --no-deps taming-transformers-rom1504')
        sh('python -c "import albumentations" || pip install -q albumentations')
        sh('python -c "import taming.modules.losses.vqperceptual, ema_pytorch, fvcore, accelerate, einops"')
        (DE / 'checkpoints').mkdir(exist_ok=True)
        weights = {{}}
        for name in {sorted(te.WEIGHTS.values())!r}:
            target = DE / 'checkpoints' / name
            if not target.exists():
                sh('wget -q -O ' + str(target) + ' {te.WEIGHTS_URL}' + name)
            weights[name] = file_sha(target)
        # The released checkpoints keep the full weights only under 'ema' (bsds.pt's 'model' holds just
        # scale_factor), and the official demo (configs/default.yaml) samples with use_ema: True. The
        # per-set *_sample.yaml carry each checkpoint's objective (BIPED: pred_KC) but say use_ema: False,
        # so they are copied with only that line switched.
        Path('/content/te_cfg').mkdir(exist_ok=True)
        configs = {{}}
        for set_name, sample in (('bsds', 'BSDS_sample.yaml'), ('biped', 'BIPED_sample.yaml')):
            text = (DE / 'configs' / sample).read_text()
            if text.count('use_ema: False') != 1:
                raise RuntimeError(sample + ': expected exactly one "use_ema: False"')
            configs[set_name] = Path('/content/te_cfg') / sample
            configs[set_name].write_text(text.replace('use_ema: False', 'use_ema: True'))
        for set_name, weight in (('bsds', 'bsds.pt'), ('biped', 'biped.pt')):
            cfg = configs[set_name]
            Path('/content/te_out', set_name).mkdir(parents=True, exist_ok=True)
            # torch >= 2.6 loads weights_only by default; these are the official checkpoints (full pickles).
            sh(f'python demo.py --cfg {{cfg}} --input_dir /content/te_in/{{set_name}} '
               f'--pre_weight checkpoints/{{weight}} --out_dir /content/te_out/{{set_name}} '
               f'--sampling_timesteps {te.SAMPLING_STEPS} --bs 8', cwd=DE,
               env={{'TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD': '1'}})
        colab_run.pack_teacher(CODE / 'code', INPUT_ROOT, '/content/te_out', TEACHER_PACK,
                               {{'repo': '{te.REPO_URL}', 'commit': '{te.REPO_COMMIT}',
                                'weights_sha256': weights, 'sampling_steps': {te.SAMPLING_STEPS},
                                'configs': 'configs/<SET>_sample.yaml with use_ema: True (EMA weights)'}})
        DRIVE_TEACHER.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(TEACHER_PACK, DRIVE_TEACHER)
    print('teacher pack:', TEACHER_PACK, TEACHER_PACK.stat().st_size // 2**20, 'MiB')
except Exception as exc:
    print('TEACHER FAILED (E5 is skipped; the other runs still train):', repr(exc))
""")]


def _notebook(kind: str, zip_name: str, code_sha: str) -> dict:
    voc_arg = ", voc_pack=VOC_PACK" if _uses_voc(kind) else ""
    if _uses_teacher(kind):
        voc_arg += ", teacher_pack=TEACHER_PACK if TEACHER_PACK.exists() else None"
    def code(text):
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                "source": text.strip("\n").splitlines(keepends=True)}

    def md(text):
        return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}

    cells = [
        md(f"""
# Neural Edge PiDi · Colab · plan `{kind}`

1. *Runtime → Change runtime type → T4 GPU*.
2. Put **`{zip_name}`** in `MyDrive/neural_edge_pidi/` (once per build).
3. *Runtime → Run all*. If the session ends, open the notebook again and *Run all*:
   finished runs are skipped and the interrupted one resumes from its last saved step.

Code manifest SHA-256: `{code_sha}`
"""),
        code("""
from google.colab import drive
drive.mount('/content/drive')
!nvidia-smi --query-gpu=name,memory.total --format=csv
"""),
        md("""
**Data.** BIPEDv2 and BSDS500 come from their public Kaggle datasets via `kagglehub`.
If the download asks for credentials, add `KAGGLE_USERNAME` and `KAGGLE_KEY` in Colab's
*Secrets* panel (key icon on the left) and enable notebook access; they are never printed.
"""),
        code("""
import os
os.environ['KAGGLEHUB_CACHE'] = '/content/input'
try:
    from google.colab import userdata
    for name in ('KAGGLE_USERNAME', 'KAGGLE_KEY'):
        try:
            os.environ[name] = userdata.get(name)
        except Exception:
            pass
except ImportError:
    pass
import kagglehub
# kagglehub may serve a dataset from Colab's own cache instead of KAGGLEHUB_CACHE,
# so the runner gets the common parent of the paths it actually returned.
DATA_PATHS = [kagglehub.dataset_download(slug)
              for slug in ('xavysp/biped', 'balraj98/berkeley-segmentation-dataset-500-bsds500')]
INPUT_ROOT = os.path.commonpath(DATA_PATHS)
print(DATA_PATHS, '->', INPUT_ROOT)
"""),
        *([md(f"""
**VOC Context.** Needs `MyDrive/neural_edge_pidi/data/{VOC_PACK}`, built once by
`prep_voc.ipynb` (CPU runtime). It is copied to the local disk before training.
"""), code(f"""
import shutil
from pathlib import Path
VOC_PACK = Path('/content/{VOC_PACK}')
if not VOC_PACK.exists():
    shutil.copy(Path('/content/drive/MyDrive/neural_edge_pidi/data/{VOC_PACK}'), VOC_PACK)
print(VOC_PACK, VOC_PACK.stat().st_size // 2**20, 'MiB')
""")] if _uses_voc(kind) else []),
        *(_teacher_cells(kind, zip_name, code, md) if _uses_teacher(kind) else []),
        code(f"""
import zipfile, shutil
from pathlib import Path
DRIVE = Path('/content/drive/MyDrive/neural_edge_pidi')
CODE = Path('/content/pidi_code_{kind}')
if CODE.exists():
    shutil.rmtree(CODE)
with zipfile.ZipFile(DRIVE / '{zip_name}') as z:
    z.extractall(CODE)
import sys
sys.path.insert(0, str(CODE))
import colab_run
summary = colab_run.main(CODE / 'code', INPUT_ROOT, DRIVE / 'runs'{voc_arg})
"""),
        md("""
**Optional export.** If `KAGGLE_USERNAME`/`KAGGLE_KEY` are in Colab's *Secrets*, the finished
output is also uploaded as a **private** Kaggle dataset, so it can be fetched with the Kaggle CLI.
"""),
        code(f"""
import json, os, shutil, subprocess
finished = all('error' not in r and 'skipped' not in r for r in summary['runs'])
if finished and os.environ.get('KAGGLE_USERNAME') and os.environ.get('KAGGLE_KEY'):
    export = Path('/content/kaggle_export')
    if export.exists():
        shutil.rmtree(export)
    shutil.copytree(DRIVE / 'runs' / '{kind}', export / '{kind}')
    slug = os.environ['KAGGLE_USERNAME'] + '/neural-edge-pidi-{kind}-out'
    (export / 'dataset-metadata.json').write_text(json.dumps(
        {{'title': 'neural-edge-pidi-{kind}-out', 'id': slug, 'licenses': [{{'name': 'CC0-1.0'}}]}}))
    result = subprocess.run(['kaggle', 'datasets', 'create', '-p', str(export), '--dir-mode', 'zip'],
                            capture_output=True, text=True)
    if result.returncode != 0:  # already exists (a re-run): add a version instead
        result = subprocess.run(['kaggle', 'datasets', 'version', '-p', str(export), '-m', 'rerun',
                                 '--dir-mode', 'zip'], capture_output=True, text=True)
    print('kaggle export:', slug, result.returncode, result.stdout[-1500:], result.stderr[-1500:])
else:
    print('kaggle export skipped (finished=%s, secrets=%s)' % (finished, bool(os.environ.get('KAGGLE_KEY'))))
"""),
        md(f"""
When every run shows as finished, download `MyDrive/neural_edge_pidi/runs/{kind}/` and,
on the local machine, run `manage.py fetch-colab {kind} <that folder>` and then `score-train`.

The last cell disconnects the runtime: Colab charges compute units while a runtime is
connected, even when it is idle.
"""),
        code("""
from google.colab import runtime
runtime.unassign()
"""),
    ]
    return {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                         "kernelspec": {"name": "python3", "display_name": "Python 3"}},
            "nbformat": 4, "nbformat_minor": 0}


def _prep_voc_notebook(kind: str, zip_name: str, code_sha: str) -> dict:
    """CPU notebook: build the VOC Context pack once and keep it on Drive (no GPU needed)."""
    nb = _notebook(kind, zip_name, code_sha)
    code, md = (lambda t: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                           "source": t.strip("\n").splitlines(keepends=True)},
                lambda t: {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(keepends=True)})
    nb["cells"] = [
        md(f"""
# Neural Edge PiDi · build the VOC Context pack (once)

1. *Runtime → Change runtime type → **CPU*** (no GPU needed; it does not use GPU quota).
2. Put **`{zip_name}`** in `MyDrive/neural_edge_pidi/`.
3. *Runtime → Run all*. It downloads PASCAL VOC 2010 (1.3 GB, official Oxford server) and the
   PASCAL-Context annotations (31 MB, Stanford), checks them, derives the edge maps, and saves
   `MyDrive/neural_edge_pidi/data/{VOC_PACK}` (~1 GB). If that file already exists, it stops.

Code manifest SHA-256: `{code_sha}`
"""),
        code("""
from google.colab import drive
drive.mount('/content/drive')
"""),
        code(f"""
from pathlib import Path
DRIVE = Path('/content/drive/MyDrive/neural_edge_pidi')
TARGET = DRIVE / 'data' / '{VOC_PACK}'
print('already built:' if TARGET.exists() else 'to build:', TARGET)
"""),
        code("""
if not TARGET.exists():
    !mkdir -p /content/voc_dl
    !wget -c -q --show-progress -O /content/voc_dl/trainval.tar.gz https://cs.stanford.edu/~roozbeh/pascal-context/trainval.tar.gz
    !wget -c -q --show-progress -O /content/voc_dl/VOCtrainval_03-May-2010.tar http://host.robots.ox.ac.uk/pascal/VOC/voc2010/VOCtrainval_03-May-2010.tar
"""),
        code(f"""
import shutil, sys, zipfile
if not TARGET.exists():
    CODE = Path('/content/pidi_code_{kind}')
    if CODE.exists():
        shutil.rmtree(CODE)
    with zipfile.ZipFile(DRIVE / '{zip_name}') as z:
        z.extractall(CODE)
    sys.path.insert(0, str(CODE))
    import colab_run
    report = colab_run.prepare_voc(CODE / 'code', '/content/voc_dl/VOCtrainval_03-May-2010.tar',
                                   '/content/voc_dl/trainval.tar.gz', '/content/{VOC_PACK}')
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy('/content/{VOC_PACK}', TARGET)
    (TARGET.parent / 'voc-context-edges-v1.report.json').write_text(__import__('json').dumps(report, indent=2))
print('done:', TARGET, TARGET.stat().st_size // 2**20, 'MiB')
"""),
        code("""
from google.colab import runtime
runtime.unassign()
"""),
    ]
    nb["metadata"].pop("accelerator", None)
    return nb


def command_build_colab(args: argparse.Namespace) -> int:
    """Write plans/<kind>.json, freeze code/ and build colab/<kind>/ (zip + notebook)."""
    import zipfile

    kind = args.kind
    plan = {"version": "pidi-kaggle-plan-v1", "kind": kind, "platform": "colab", "recipe": RECIPE,
            "recipe_sha256": _recipe_sha(), "built_at": now(), **_colab_plan(kind, args)}
    PLANS.mkdir(exist_ok=True)
    (PLANS / f"{kind}.json").write_text(dump(plan), encoding="utf-8")
    manifest, code_sha = _freeze_code()
    run = COLAB_RUN.format(code_sha=code_sha, plan=kind)
    compile(run, "colab_run.py", "exec")
    target = COLAB / kind
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    zip_name = f"neural_edge_pidi_{kind}_{code_sha[:12]}.zip"
    with zipfile.ZipFile(target / zip_name, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("colab_run.py", run)
        for path in sorted(p for p in CODE.rglob("*") if p.is_file()):
            z.write(path, "code/" + path.relative_to(CODE).as_posix())
    (target / f"run_{kind}.ipynb").write_text(json.dumps(_notebook(kind, zip_name, code_sha), indent=1),
                                              encoding="utf-8")
    if _uses_voc(kind):
        (target / "prep_voc.ipynb").write_text(json.dumps(_prep_voc_notebook(kind, zip_name, code_sha), indent=1),
                                               encoding="utf-8")
    report = {"built_at": now(), "kind": kind, "platform": "colab", "code_manifest_sha256": code_sha,
              "files": len(manifest), "plan_sha256": sha(PLANS / f"{kind}.json"), "zip": zip_name,
              "zip_sha256": sha(target / zip_name), "runs": [r["name"] for r in plan["runs"]]}
    (target / "build_manifest.json").write_text(dump(report), encoding="utf-8")
    print(dump(report))
    return 0


def command_smoke_colab(args: argparse.Namespace) -> int:
    """Dry run of the Colab zip on CPU with local data, killed once and resumed."""
    import importlib.util
    import zipfile

    import torch

    kind = args.kind
    built = json.loads((COLAB / kind / "build_manifest.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        with zipfile.ZipFile(COLAB / kind / built["zip"]) as z:
            z.extractall(tmp / "zip")
        inputs = tmp / "input"
        biped = inputs / "datasets" / "xavysp" / "biped" / "versions" / "1"
        splits = _plan_splits(kind)
        for record in [r for split in splits for r in _records_v2(split)]:
            for key in ("source_path", "target_path"):
                rel = record[key].split("xavysp/biped/", 1)[1]
                (biped / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(BIPED_ROOT / rel, biped / rel)
        bsds = inputs / "datasets" / "balraj98" / "bsds500" / "versions" / "1"
        for split in splits:  # BSDS folders: train, val (the test folder is never copied)
            folder = {"train": "train", "validation": "val"}[split]
            shutil.copytree(BSDS_ROOT / "images" / folder, bsds / "images" / folder)
            shutil.copytree(BSDS_ROOT / "ground_truth" / folder, bsds / "ground_truth" / folder)
        spec = importlib.util.spec_from_file_location("colab_run_smoke", tmp / "zip" / "colab_run.py")
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        work, started = tmp / "drive_runs", time.time()
        voc_pack, voc_report = None, None
        if _uses_voc(kind):  # real PASCAL-Context labels; grey stand-in images (VOC stays off this machine)
            import tarfile

            import cv2
            import numpy as np

            if not args.context_tar:
                raise SystemExit("--context-tar is required for VOC plans")
            fake = tmp / "voc_standin.tar"
            with tarfile.open(fake, "w") as tar:
                for record in _jsonl(SPLITS / "voc_context" / "train.jsonl"):
                    data = cv2.imencode(".jpg", np.full((record["height"], record["width"], 3), 128, np.uint8))[1]
                    info = tarfile.TarInfo(f"VOCdevkit/VOC2010/JPEGImages/{record['image_id']}.jpg")
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data.tobytes()))
            voc_pack = tmp / VOC_PACK
            voc_report = runner.prepare_voc(tmp / "zip" / "code", fake, Path(args.context_tar), voc_pack,
                                            payload=tmp / "payload")
        teacher_pack, teacher_report = None, None
        if _uses_teacher(kind):  # stand-in maps (Canny of each image): DiffusionEdge only runs on Colab
            import cv2

            runner.teacher_inputs(tmp / "zip" / "code", inputs, tmp / "te_in", payload=tmp / "payload")
            for path in (tmp / "te_in").rglob("*.png"):
                target = tmp / "te_out" / path.parent.name / path.name
                target.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(target), cv2.Canny(cv2.imread(str(path)), 100, 200))
            teacher_pack = tmp / TEACHER_PACK
            teacher_report = runner.pack_teacher(tmp / "zip" / "code", inputs, tmp / "te_out", teacher_pack,
                                                 {"stand_in": "canny"}, payload=tmp / "payload")
        first = runner.main(tmp / "zip" / "code", inputs, work, device="cpu", step_scale=args.step_scale,
                            payload=tmp / "payload", voc_pack=voc_pack, teacher_pack=teacher_pack)
        out = work / kind
        # A second launch (a new Colab session) must reuse the finished run, not train it again.
        # Kill-and-resume mid-run is covered by tests/test_pidi_kaggle.py.
        second = runner.main(tmp / "zip" / "code", inputs, work, device="cpu", step_scale=args.step_scale,
                             payload=tmp / "payload", voc_pack=voc_pack, teacher_pack=teacher_pack)
        checkpoints = sorted(p.relative_to(out).as_posix() for p in out.rglob("state_*.pt"))
        for path in out.rglob("state_*.pt"):
            from pidiedge.pidi_edge import build_pidi_edge
            state = torch.load(path, map_location="cpu", weights_only=False)
            build_pidi_edge(state["variant"], **state["overrides"]).load_state_dict(state["model"])
        errors = [r for r in first["runs"] + second["runs"] if "error" in r or "skipped" in r]
        reused = all(r.get("reused") for r in second["runs"])
        report = {"smoke_at": now(), "kind": kind, "seconds": round(time.time() - started, 1),
                  "step_scale": args.step_scale, "train_pairs": first["train_pairs"],
                  "runs": [{k: r.get(k) for k in ("name", "steps", "final_loss", "steps_per_second", "error")}
                           for r in first["runs"]],
                  "second_launch_reused_finished_runs": reused, "checkpoints": checkpoints,
                  "code_manifest_sha256": built["code_manifest_sha256"], "voc_pack": voc_report,
                  "teacher_pack": teacher_report}
    expected_pairs = ({"biped2": 200, "bsds500": 300} if "validation" in _plan_splits(kind) else
                      {"biped2": 160, "bsds500": 200}) | ({"voc_context": 10100} if _uses_voc(kind) else {})
    if errors or not reused or first["train_pairs"] != expected_pairs:
        raise SystemExit(f"smoke failed: {dump(report)}")
    (COLAB / kind / "smoke.json").write_text(dump(report), encoding="utf-8")
    print(dump(report))
    return 0


def command_fetch_colab(args: argparse.Namespace) -> int:
    """Copy a Colab output folder (downloaded from Drive) into runs/…/train/<kind>/ and verify it."""
    source = Path(args.folder)
    if (source / args.kind).is_dir():
        source = source / args.kind
    summary = json.loads((source / "summary.json").read_text())
    built = json.loads((COLAB / args.kind / "build_manifest.json").read_text())
    if summary["code_manifest_sha256"] != built["code_manifest_sha256"]:
        raise SystemExit("this output was produced by a different build")
    unfinished = [r["name"] for r in summary["runs"] if not (source / "runs" / r["name"] / "result.json").exists()]
    if (source / "SHA256SUMS.json").exists():
        sums = json.loads((source / "SHA256SUMS.json").read_text())
        bad = [name for name, value in sums.items() if sha(source / name) != value]
        if bad:
            raise SystemExit(f"hash mismatch (incomplete download?): {bad}")
    elif args.partial:  # the session ended mid-plan: no final hash list; import the finished runs only
        sums = {}
        summary["runs"] = [r for r in summary["runs"] if r["name"] not in unfinished]
        print(f"partial import; unfinished runs left out: {unfinished}")
        unfinished = []
    else:
        raise SystemExit("no SHA256SUMS.json (the plan did not finish); use --partial to import finished runs")
    if unfinished:
        raise SystemExit(f"runs not finished yet: {unfinished}")
    target = TRAIN_RUNS / args.kind / f"output_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    shutil.copytree(source, target / args.kind,
                    ignore=(lambda d, names: [n for n in names if args.partial and Path(d).name == "runs"
                                             and not (Path(d, n) / "result.json").exists()]))
    if args.partial:
        (target / args.kind / "summary.json").write_text(dump(summary), encoding="utf-8")
    environment = json.loads((target / args.kind / "environment.json").read_text())
    report = {"fetched_at": now(), "kind": args.kind, "target": target.relative_to(ROOT).as_posix(),
              "gpu": environment.get("gpu"), "code_manifest_ok": True, "hashes_ok": True, "files": len(sums),
              "runs": [json.loads((target / args.kind / "runs" / r["name"] / "result.json").read_text())
                       for r in summary["runs"]]}
    for row in report["runs"]:
        row.pop("plan_entry", None)
    (target / "verification.json").write_text(dump(report), encoding="utf-8")
    print(dump(report))
    return 0


# ------------------------------------------------------------------- E9 · tests (once)
TEST_DIR = HERE / "test"  # committed: rival map hashes, the lock, results, latency
TEST_RUNS = RUNS / "test"  # maps and per-image counts (not committed)
TEST_SETS = {"test": ("bsds_test", "biped2_test", "uded29"), "rehearsal": ("bsds_val", "biped2_val", "uded_dev")}
REHEARSAL_SET = {"bsds_test": "bsds_val", "biped2_test": "biped2_val", "uded29": "uded_dev"}
UDED_EXCLUDED = ("30-167062",)  # BSDS val image: train data for us (E9) and for PiDiNet
RIVALS = ("pidinet-tiny", "pidinet-small", "pidinet", "teed")
# What each model is scored on (README "Alcance de la puntuación"): its claim set plus UDED-29.
SCORED_SETS = {"bsds": ("bsds_test", "uded29"), "biped": ("biped2_test", "uded29"), "general": ("uded29",),
               "pidinet-tiny": ("bsds_test", "uded29"), "pidinet-small": ("bsds_test", "uded29"),
               "pidinet": ("bsds_test", "uded29"), "teed": ("biped2_test", "uded29")}
TEED_CHECKPOINT = "5/5_model.pth"
# README "E9 · confirmación final": id → (our row, our size, rival, test set)
CLAIMS = {
    "A1": ("bsds", "nano", "pidinet-tiny", "bsds_test"),
    "A2": ("bsds", "small", "pidinet-small", "bsds_test"),
    "A3": ("bsds", "base", "pidinet", "bsds_test"),
    "A4": ("biped", "nano", "teed", "biped2_test"),
}
SECONDARY_CLAIMS = {  # reported, no verdict wording (not cost-matched)
    "S1": ("biped", "small", "teed", "biped2_test"),
    "S2": ("biped", "base", "teed", "biped2_test"),
}
FROZEN_FOR_TEST = (
    "experiments/neural_edge_pidi/manage.py", "experiments/neural_edge_pidi/README.md",
    "experiments/neural_edge_pidi/test/rival_maps_test.json",
    "src/pidiedge/pidi_eval.py", "src/pidiedge/pidi_edge.py",
    "src/pidiedge/pidi_train.py", "src/pidiedge/pidi_data.py",
)


def _test_items(set_name: str) -> list[dict]:
    """One evaluation set from the frozen manifests: [{id, image, kind, truth, sha}] (nothing read yet).

    Test sets: BSDS test (200), BIPEDv2 test (50), UDED-29 (UDED-30 minus 167062). The
    rehearsal uses the validation counterparts and UDED-dev (25).
    """
    split = "test" if set_name in ("bsds_test", "biped2_test", "uded29") else "validation"
    if set_name.startswith("bsds_"):
        return [{"id": r["image_id"], "image": BSDS_ROOT / r["source_relpath"], "kind": "mat",
                 "truth": BSDS_ROOT / r["truth_relpath"], "sha": (r["source_sha256"], r["truth_sha256"])}
                for r in _bsds_records(split)]
    if set_name.startswith("biped2_"):
        items = []
        for r in _records_v2(split):
            image = BIPED_ROOT / r["source_path"].split("xavysp/biped/", 1)[1]
            items.append({"id": image.stem, "image": image, "kind": "png",
                          "truth": BIPED_ROOT / r["target_path"].split("xavysp/biped/", 1)[1],
                          "sha": (r["source_sha256"], r["target_sha256"])})
        return items
    if set_name not in ("uded29", "uded_dev"):
        raise ValueError(f"unknown evaluation set {set_name}")
    rows = _jsonl(SPLITS / "uded" / "all.jsonl")
    rows = [r for r in rows if r["name"] not in UDED_EXCLUDED] if set_name == "uded29" else [r for r in rows if r["dev"]]
    return [{"id": r["name"], "image": UDED_ROOT / r["image_relpath"], "kind": "png",
             "truth": UDED_ROOT / r["gt_relpath"], "sha": (r["image_sha256"], r["gt_sha256"])} for r in rows]


def _check_items(set_name: str, items: list[dict]) -> None:
    for item in items:
        if sha(item["image"]) != item["sha"][0] or sha(item["truth"]) != item["sha"][1]:
            raise SystemExit(f"hash mismatch in {set_name}: {item['id']}")


TEED_MEANS = {  # TEED dataset_info: BGR mean per test dataset
    "bsds": (104.007, 116.669, 122.679), "biped2": (103.939, 116.779, 123.68), "uded": (104.007, 116.669, 122.679),
}


def _teed_test_map(model, image_bgr, mean) -> "np.ndarray":
    """TEED's own test pipeline (dataset.py TestDataset.transform + save_image_batch_to_disk):
    ×1.5 if a side < 512, up to a multiple of 8, mean subtraction, sigmoid of the fused output,
    per-image min-max to uint8 (truncation), resized back to the input size. BIPEDv2 test
    (1280×720) goes through unchanged, as in bench-teed."""
    import cv2
    import numpy as np
    import torch

    height, width = image_bgr.shape[:2]
    image = image_bgr
    if height < 512 or width < 512:
        image = cv2.resize(image, (0, 0), fx=1.5, fy=1.5)
    if image.shape[0] % 8 or image.shape[1] % 8:
        image = cv2.resize(image, ((image.shape[1] // 8 + 1) * 8, (image.shape[0] // 8 + 1) * 8))
    tensor = torch.from_numpy(np.ascontiguousarray((image.astype(np.float32) - np.array(mean, np.float32))
                                                   .transpose(2, 0, 1)))[None]
    fused = torch.sigmoid(model(tensor)[-1])[0, 0].numpy()
    fused = ((fused - fused.min()) * 255.0 / (fused.max() - fused.min() + 1e-12)).astype(np.uint8)
    if fused.shape != (height, width):
        fused = cv2.resize(fused, (width, height))
    return fused


def _rival_runner(rival: str):
    """((image_bgr, set name) → uint8 map, weights file), each rival with its published test pipeline."""
    import numpy as np

    if rival == "teed":
        model = _load_teed(TEED_CHECKPOINT)

        def run(image_bgr, set_name):
            return _teed_test_map(model, image_bgr, TEED_MEANS[set_name.split("_")[0].removesuffix("29")])

        return run, ROOT / "datasets" / "baselines" / "TEED" / "checkpoints" / "BIPED" / TEED_CHECKPOINT
    model = _load_pidinet(rival)

    def run(image_bgr, _set_name):  # identical to bench-pidinet: whole image, single scale
        return np.round(model(_pidinet_input(image_bgr))[-1][0, 0].numpy() * 255).astype(np.uint8)

    return run, ROOT / "datasets" / "baselines" / "pidinet" / "trained_models" / PIDINET_VARIANTS[rival][2]


def command_rival_maps(args: argparse.Namespace) -> int:
    """Official rival checkpoints on every evaluation set; map hashes go to test/rival_maps_<mode>.json.

    In test mode this must run, and its manifest be committed, before score-test opens the
    tests for our models (pre-registration). Rival maps are not scored here.
    """
    import cv2
    import torch

    torch.set_num_threads(args.threads)
    if args.mode == "test" and (TEST_DIR / "OPENED.json").exists():
        raise SystemExit("the tests are already open: the rival maps are frozen")
    manifest = {"created": now(), "mode": args.mode, "teed_checkpoint": TEED_CHECKPOINT,
                "uded_excluded": list(UDED_EXCLUDED), "weights_sha256": {}, "maps": {}}
    sets = {name: _test_items(name) for name in TEST_SETS[args.mode]}
    for name, items in sets.items():
        _check_items(name, items)
    for rival in RIVALS:
        run, weights = _rival_runner(rival)
        manifest["weights_sha256"][rival] = sha(weights)
        for name, items in sets.items():
            folder = TEST_RUNS / args.mode / "rivals" / rival / name
            folder.mkdir(parents=True, exist_ok=True)
            hashes, started = {}, time.perf_counter()
            with torch.no_grad():
                for item in items:
                    image = cv2.imread(str(item["image"]), cv2.IMREAD_COLOR)
                    probability = run(image, name)
                    if probability.shape != image.shape[:2]:
                        raise SystemExit(f"{rival} changed the size of {item['id']}: {probability.shape}")
                    path = folder / f"{item['id']}.png"
                    cv2.imwrite(str(path), probability)
                    hashes[item["id"]] = sha(path)
            manifest["maps"].setdefault(rival, {})[name] = hashes
            print(f"{rival} {name}: {len(hashes)} maps {time.perf_counter() - started:.0f}s", flush=True)
    TEST_DIR.mkdir(exist_ok=True)
    (TEST_DIR / f"rival_maps_{args.mode}.json").write_text(dump(manifest), encoding="utf-8")
    return 0


def _git(*args: str) -> str:
    return subprocess.run(["git", "-c", f"safe.directory={ROOT.as_posix()}", *args], cwd=ROOT,
                          capture_output=True, text=True, check=True).stdout.strip()


def _open_lock(lock: Path, commit: str, resume: bool) -> dict:
    """The tests open once. ``resume`` only finishes an interrupted scoring with the same commit."""
    if lock.exists():
        opened = json.loads(lock.read_text(encoding="utf-8"))
        if not resume:
            raise SystemExit(f"the tests were already opened at {opened['opened_at']} (commit {opened['commit'][:12]}); "
                             "--resume can only finish that same scoring")
        if opened["commit"] != commit:
            raise SystemExit("--resume refused: the code changed after the tests were opened")
        return opened
    if resume:
        raise SystemExit("nothing to resume: the tests were never opened")
    opened = {"opened_at": now(), "commit": commit}
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text(dump(opened), encoding="utf-8")
    return opened


def _e9_checkpoints() -> dict:
    """(row, size) → [(seed, final state)] for every run in plans/e9a.json and e9b.json, verified."""
    found: dict = {}
    for kind in ("e9a", "e9b"):
        outputs = sorted((TRAIN_RUNS / kind).glob("output_*"))
        if not outputs:
            raise SystemExit(f"{kind} has not been fetched yet")
        check = json.loads((outputs[-1] / "verification.json").read_text(encoding="utf-8"))
        if not (check["hashes_ok"] and check["code_manifest_ok"]):
            raise SystemExit(f"{kind}: the fetched output did not verify")
        for run in json.loads((PLANS / f"{kind}.json").read_text(encoding="utf-8"))["runs"]:
            state = outputs[-1] / kind / "runs" / run["name"] / f"state_{run['steps']:06d}.pt"
            if not state.exists():
                raise SystemExit(f"missing final checkpoint {state}")
            _, row, size, seed = run["name"].split("_")
            found.setdefault((row, size), []).append((int(seed[1:]), state))
    return found


def _parse_ours(values: list[str]) -> dict:
    """Rehearsal only: ``row/size=path[,path...]`` → (row, size) → [(seed index, state)]."""
    found = {}
    for value in values:
        key, _, paths = value.partition("=")
        row, size = key.split("/")
        found[(row, size)] = [(i, Path(p)) for i, p in enumerate(paths.split(","))]
    return found


def _claim_report(claims: dict, mode: str, ours: dict, stacked: dict, resamples: int) -> dict:
    from pidiedge import pidi_eval as pe

    report = {}
    for claim, (row, size, rival, set_name) in claims.items():
        set_name = set_name if mode == "test" else REHEARSAL_SET[set_name]
        if (row, size) not in ours:
            report[claim] = {"missing": f"no {row}/{size} checkpoints"}
            continue
        keys = [f"{row}_{size}_s{seed}" for seed, _ in ours[(row, size)]]
        result = pe.multi_seed_bootstrap([stacked[(k, set_name)] for k in keys], stacked[(rival, set_name)],
                                         resamples, seed=0)
        report[claim] = {"ours": f"{row}/{size}", "seeds": keys, "rival": rival, "set": set_name, **result}
    return report


def command_score_test(args: argparse.Namespace) -> int:
    """E9: score our final checkpoints and the frozen rival maps once, then the pre-registered verdicts.

    ``--mode test`` refuses to run unless the scoring code and the rival-map manifest are
    committed, writes test/OPENED.json before reading any test label for our models, and
    never runs twice (``--resume`` only finishes an interrupted scoring with the same
    commit). ``--mode rehearsal`` runs the same pipeline on the validation sets with any
    checkpoints (``--ours``), to check it before the tests are opened.
    """
    from concurrent.futures import ProcessPoolExecutor

    import cv2
    import numpy as np
    import torch

    from pidiedge import pidi_eval as pe
    from pidiedge import pidi_train as pt
    from pidiedge.pidi_edge import build_pidi_edge, reparameterize

    torch.set_num_threads(args.threads)
    mode, out = args.mode, TEST_RUNS / args.mode
    commit = _git("rev-parse", "HEAD")
    if mode == "test":
        if args.ours:
            raise SystemExit("--ours is for the rehearsal; the test scores the E9 checkpoints")
        missing = [f for f in FROZEN_FOR_TEST if not _git("ls-files", "--", f)]
        dirty = _git("status", "--porcelain", "--", *FROZEN_FOR_TEST)
        if missing or dirty:
            raise SystemExit(f"commit the scoring code and the rival maps first: {missing or dirty}")
        ours = _e9_checkpoints()
        opened = _open_lock(TEST_DIR / "OPENED.json", commit, args.resume)
    else:
        if not args.ours:
            raise SystemExit("the rehearsal needs --ours row/size=state.pt[,state.pt]")
        ours, opened = _parse_ours(args.ours), None
    manifest = json.loads((TEST_DIR / f"rival_maps_{mode}.json").read_text(encoding="utf-8"))
    counts_dir = out / "counts"
    counts_dir.mkdir(parents=True, exist_ok=True)
    scores_path = out / "scores.json"
    scores = json.loads(scores_path.read_text(encoding="utf-8")) if scores_path.exists() and args.resume else {}
    sets = {}
    for name in TEST_SETS[mode]:
        items = _test_items(name)
        _check_items(name, items)
        for item in items:
            item["shape"] = cv2.imread(str(item["image"]), cv2.IMREAD_COLOR).shape[:2]
        sets[name] = items
    stacked = {}

    def score(key: str, name: str, maps: list, pool) -> None:
        path = counts_dir / f"{key}__{name}.npz"
        if key in scores and name in scores[key] and path.exists():
            stacked[(key, name)] = np.load(path)["seval"]
            return
        items = sets[name]
        for m, item in zip(maps, items):
            if m.shape != item["shape"]:
                raise SystemExit(f"{key}: map size differs from {item['id']}")
        results = list(pool.map(_score_job, [(m, item["kind"], item["truth"], False) for m, item in zip(maps, items)]))
        seval = [r["seval"] for r in results]
        summary = pe.summarize(seval)
        entry = {k: float(summary[k]) for k in ("ods", "ois", "ap", "ods_threshold")}
        entry["ac"] = float(np.mean([r["ac"] for r in results]))
        stacked[(key, name)] = pe.stack_counts(seval)
        np.savez_compressed(path, seval=stacked[(key, name)])
        scores.setdefault(key, {})[name] = entry
        scores_path.write_text(dump(scores), encoding="utf-8")
        print(f"{key:24s} {name:12s} ODS {entry['ods']:.4f} OIS {entry['ois']:.4f} AP {entry['ap']:.4f}", flush=True)

    def scored(who: str) -> dict:
        names = SCORED_SETS[who] if mode == "test" else [REHEARSAL_SET[n] for n in SCORED_SETS[who]]
        return {name: sets[name] for name in names}

    started = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        for rival in RIVALS:
            for name, items in scored(rival).items():
                folder = TEST_RUNS / mode / "rivals" / rival / name
                expected = manifest["maps"][rival][name]
                if set(expected) != {item["id"] for item in items}:
                    raise SystemExit(f"rival manifest does not cover {rival}/{name}")
                for item in items:
                    if sha(folder / f"{item['id']}.png") != expected[item["id"]]:
                        raise SystemExit(f"rival map changed since it was frozen: {rival}/{name}/{item['id']}")
                score(rival, name, [cv2.imread(str(folder / f"{i['id']}.png"), cv2.IMREAD_GRAYSCALE) for i in items], pool)
        for (row, size), states in ours.items():
            for seed, state_path in states:
                key = f"{row}_{size}_s{seed}"
                state = torch.load(state_path, map_location="cpu", weights_only=False)
                if mode == "test" and state["variant"] != size:
                    raise SystemExit(f"{state_path} is a {state['variant']}, not a {size}")
                model = build_pidi_edge(state["variant"], **state["overrides"])
                model.load_state_dict(state["model"])
                deploy = reparameterize(model).eval()
                with torch.no_grad():
                    for name, items in scored(row).items():
                        maps = [np.round(pt.predict_probability(deploy, cv2.imread(str(i["image"]), cv2.IMREAD_COLOR))
                                         * 255).astype(np.uint8) for i in items]
                        score(key, name, maps, pool)
    report = {"mode": mode, "commit": commit, "opened": opened, "finished": now(),
              "minutes": round((time.perf_counter() - started) / 60, 1), "resamples": args.resamples,
              "sets": {name: len(items) for name, items in sets.items()},
              "checkpoints": {f"{r}/{s}": [str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
                                           for _, p in v] for (r, s), v in ours.items()},
              "scores": scores,
              "claims": _claim_report(CLAIMS, mode, ours, stacked, args.resamples),
              "secondary": _claim_report(SECONDARY_CLAIMS, mode, ours, stacked, args.resamples)}
    (out / "results.json").write_text(dump(report), encoding="utf-8")
    if mode == "test":
        (TEST_DIR / "results.json").write_text(dump(report), encoding="utf-8")
    for group in ("claims", "secondary"):
        for claim, r in report[group].items():
            if "missing" in r:
                print(claim, r["missing"])
                continue
            seeds = " ".join(f"{v:.4f}" for v in r["seed_ods"])
            print(f"{claim} {r['ours']:12s} [{seeds}] mean {r['mean_ods']:.4f} vs {r['rival']} {r['rival_ods']:.4f} "
                  f"on {r['set']}: delta {r['delta']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] -> {r['verdict']}")
    return 0


def command_latency(args: argparse.Namespace) -> int:
    """One CPU harness for every model: 1280×720, reparameterized/converted convs, forward +
    sigmoid, warm-up then interleaved rounds (median and quartiles), 1 thread and ``--threads``."""
    import numpy as np
    import torch

    from pidiedge import pidi_train as pt
    from pidiedge.pidi_edge import build_pidi_edge, reparameterize

    reference = np.random.default_rng(0).integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    models = {}
    plan = {r["variant"]: r["overrides"] for r in json.loads((PLANS / "e9a.json").read_text(encoding="utf-8"))["runs"]}
    for size in ("nano", "small", "base"):
        deploy = reparameterize(build_pidi_edge(size, **plan[size])).eval()
        tensor = pt.to_tensor(reference)[None]
        models[f"pidi-edge-{size}"] = (deploy, lambda m=deploy, t=tensor: m.forward_logits(t)[0].sigmoid(), tensor)
    for rival in RIVALS[:3]:
        model = _load_pidinet(rival)
        tensor = _pidinet_input(reference)
        models[rival] = (model, lambda m=model, t=tensor: m(t)[-1], tensor)
    teed = _load_teed(TEED_CHECKPOINT)
    mean = np.array([103.939, 116.779, 123.68], np.float32)
    tensor = torch.from_numpy(np.ascontiguousarray((reference.astype(np.float32) - mean).transpose(2, 0, 1)))[None]
    models["teed"] = (teed, lambda m=teed, t=tensor: torch.sigmoid(m(t)[-1]), tensor)
    report = {"created": now(), "cpu": platform.processor(), "machine": platform.machine(),
              "torch": torch.__version__, "default_threads": torch.get_num_threads(), "input": [720, 1280],
              "warmup": args.warmup, "rounds": args.rounds, "models": {}}
    with torch.inference_mode():
        for name, (model, _fn, tensor) in models.items():
            report["models"][name] = {"parameters": sum(p.numel() for p in model.parameters()),
                                      "gmac_1280x720": round(_any_conv_macs(model, tensor) / 1e9, 2)}
        for threads in (1, args.threads):
            torch.set_num_threads(threads)
            for _ in range(args.warmup):
                for _model, fn, _t in models.values():
                    fn()
            times = {name: [] for name in models}
            for _ in range(args.rounds):  # interleaved, so drift and heat hit every model alike
                for name, (_model, fn, _t) in models.items():
                    started = time.perf_counter()
                    fn()
                    times[name].append(1000 * (time.perf_counter() - started))
            for name, values in times.items():
                q1, median, q3 = np.percentile(values, [25, 50, 75])
                report["models"][name][f"ms_{threads}t"] = {"median": round(float(median), 1),
                                                            "q1": round(float(q1), 1), "q3": round(float(q3), 1)}
            print(f"{threads} thread(s): " + ", ".join(f"{n} {report['models'][n][f'ms_{threads}t']['median']:.0f} ms"
                                                       for n in models), flush=True)
    TEST_DIR.mkdir(exist_ok=True)
    (TEST_DIR / "latency.json").write_text(dump(report), encoding="utf-8")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("env").set_defaults(func=command_env)
    profile = sub.add_parser("profile")
    profile.add_argument("--size", type=int, default=512)
    profile.add_argument("--repeats", type=int, default=10)
    profile.set_defaults(func=command_profile)
    sub.add_parser("data-biped").set_defaults(func=command_data_biped)
    bsds = sub.add_parser("data-bsds")
    bsds.add_argument("--eta", type=float, default=0.3)
    bsds.set_defaults(func=command_data_bsds)
    sub.add_parser("build-distill").set_defaults(func=command_build_distill)
    sub.add_parser("smoke-distill").set_defaults(func=command_smoke_distill)
    sub.add_parser("upload-code").set_defaults(func=command_upload_code)
    for name, func in (("launch", command_launch), ("status", command_status), ("fetch", command_fetch)):
        command = sub.add_parser(name)
        command.add_argument("kind", choices=sorted(KERNEL_SLUGS))
        if name == "fetch":
            command.add_argument("--dir", help="resume into an earlier runs/.../output_* folder")
        command.set_defaults(func=func)
    sub.add_parser("data-biped2", help="BIPEDv2 manifests (same images, v2 labels)").set_defaults(
        func=command_data_biped2)
    dv_ = sub.add_parser("data-voc", help="VOC Context split from the official PASCAL-Context annotations (E2)")
    dv_.add_argument("--context-tar", required=True, help="PASCAL-Context trainval.tar.gz")
    dv_.set_defaults(func=command_data_voc)
    sub.add_parser("data-uded", help="UDED manifest (pseudo-test; 25 dev images + 5 overlapping val/test)").set_defaults(
        func=command_data_uded)
    bt_ = sub.add_parser("build-train", help="freeze code/ + plans/<kind>.json and generate kernels/train-<kind>/")
    bt_.add_argument("kind", choices=TRAIN_KINDS)
    bt_.add_argument("--steps", type=int)
    bt_.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    bt_.add_argument("--crisp", action=argparse.BooleanOptionalAction, default=None)
    bt_.add_argument("--max-hours", type=float, default=9.0)
    bt_.set_defaults(func=command_build_train)
    st = sub.add_parser("smoke-train", help="dry-run the current train kernel on CPU")
    st.add_argument("--step-scale", type=float, default=0.01)
    st.add_argument("--keep", action="store_true", help="copy the output to runs/.../train/smoke/")
    st.add_argument("--plan", choices=("w1check",), help="the other plan of the same build (default: the one built)")
    st.set_defaults(func=command_smoke_train)
    ft = sub.add_parser("fetch-train", help="download + verify a training kernel's output")
    ft.add_argument("kind", choices=TRAIN_KINDS)
    ft.set_defaults(func=command_fetch_train)
    sc = sub.add_parser("score-train", help="official ODS/OIS/AP on the val sets for fetched checkpoints")
    sc.add_argument("kind", help="plan name: probe, diag, final, e1, ...")
    sc.add_argument("--dir", help="output_* folder (default: the latest)")
    sc.add_argument("--runs", nargs="*")
    sc.add_argument("--last-only", action="store_true")
    sc.add_argument("--train-gap", action="store_true")
    sc.add_argument("--images", type=int, default=0, help="first N per set only (smoke; not saved)")
    sc.add_argument("--ceval", action="store_true", help="also CEval (raw map, no NMS/thinning; slower)")
    sc.add_argument("--force", action="store_true", help="score every set again (e.g. to save per-image counts)")
    sc.add_argument("--workers", type=int, default=12)
    sc.add_argument("--threads", type=int, default=12)
    sc.set_defaults(func=command_score_train)
    bc = sub.add_parser("build-colab", help="freeze code/ + plans/<kind>.json and build colab/<kind>/ (zip + notebook)")
    bc.add_argument("kind", choices=COLAB_KINDS)
    bc.add_argument("--steps", type=int, required=True)
    bc.add_argument("--resume-every", type=int, default=250)
    bc.add_argument("--max-hours", type=float, default=11.5)
    bc.add_argument("--e2-winner", choices=tuple(E2_MIXES), help="E2 decision (e3 only)")
    bc.set_defaults(func=command_build_colab)
    smc = sub.add_parser("smoke-colab", help="CPU dry run of the Colab zip (runs twice: the second must reuse)")
    smc.add_argument("kind", choices=COLAB_KINDS)
    smc.add_argument("--context-tar", help="PASCAL-Context trainval.tar.gz (VOC plans only)")
    smc.add_argument("--step-scale", type=float, default=0.005)
    smc.set_defaults(func=command_smoke_colab)
    fc = sub.add_parser("fetch-colab", help="import a finished Colab output folder downloaded from Drive")
    fc.add_argument("kind", choices=COLAB_KINDS)
    fc.add_argument("--partial", action="store_true", help="import the finished runs of an interrupted plan")
    fc.add_argument("folder")
    fc.set_defaults(func=command_fetch_colab)
    sp_ = sub.add_parser("speed-w1", help="wave 1: trained slim Small vs its control in ONNX Runtime")
    sp_.add_argument("--dir", help="output_* folder (default: the latest of w1)")
    sp_.add_argument("--kind", default="w1", choices=("w1", "w1check"))
    sp_.add_argument("--rounds", type=int, default=30)
    sp_.add_argument("--warmup", type=int, default=3)
    sp_.set_defaults(func=command_speed_w1)
    rw_ = sub.add_parser("run-w1", help="wave 1 from the upload to the verdicts; start it again to resume")
    rw_.add_argument("--every", type=float, default=60, help="seconds between status queries")
    rw_.add_argument("--only-check", action="store_true", help="stop after the rehearsal on Kaggle")
    rw_.add_argument("--quota-every", type=float, default=300)
    rw_.add_argument("--quota-wait-hours", type=float, default=8)
    rw_.set_defaults(func=command_run_w1)
    de_ = sub.add_parser("decide-w1", help="wave 1: every pre-registered verdict at once")
    de_.add_argument("--dir", help="output_* folder (default: the latest of w1)")
    de_.add_argument("--resamples", type=int, default=1000)
    de_.set_defaults(func=command_decide_w1)
    cmp_ = sub.add_parser("compare-train", help="pre-registered paired-bootstrap decision between two checkpoints")
    cmp_.add_argument("baseline", help="<output dir>::<run>/<state stem>")
    cmp_.add_argument("candidate", help="<output dir>::<run>/<state stem>")
    cmp_.add_argument("--target", choices=("bsds_val", "biped2_val"), required=True)
    cmp_.add_argument("--rule", choices=("screen", "row", "noninferior"), default="screen")
    cmp_.add_argument("--resamples", type=int, default=1000)
    cmp_.add_argument("--save", help="write the report to this JSON file")
    cmp_.set_defaults(func=command_compare_train)
    union = sub.add_parser("pilot-union", help="Union 512 on BIPED val + demo photos (CPU)")
    union.add_argument("--threads", type=int, default=4)
    union.set_defaults(func=command_pilot_union)
    pilot = sub.add_parser("pilot-train", help="train one variant with the shared CPU budget")
    pilot.add_argument("variant", choices=PILOT_VARIANTS)
    pilot.add_argument("--steps", type=int, default=400)
    pilot.add_argument("--crop", type=int, default=320)
    pilot.add_argument("--batch", type=int, default=8)
    pilot.add_argument("--lr", type=float, default=2e-3)
    pilot.add_argument("--seed", type=int, default=0)
    pilot.add_argument("--val-every", type=int, default=100)
    pilot.add_argument("--threads", type=int, default=4)
    pilot.add_argument("--name", help="output folder name (default: the variant)")
    pilot.add_argument("--side-channels", type=int, help="override the variant's CDCM side width")
    pilot.add_argument("--crisp-channels", type=int, help="override the crisp-head width (0 = no crisp head)")
    pilot.add_argument("--no-color-stem", action="store_true", help="plain RGB cd stem instead of opponent colour")
    pilot.add_argument("--bsds-mix", type=float, default=0.0, help="share of batches from BSDS500 train")
    pilot.set_defaults(func=command_pilot_train)
    bval = sub.add_parser("pilot-bsds-val", help="score pilot models on BSDS500 validation")
    bval.add_argument("names", nargs="+")
    bval.add_argument("--threads", type=int, default=12)
    bval.set_defaults(func=command_pilot_bsds_val)
    bench = sub.add_parser("bench-validate", help="reproduce PiDiNet's published BSDS numbers")
    bench.add_argument("--images", type=int, default=0, help="first N images only (smoke)")
    bench.add_argument("--workers", type=int, default=12)
    bench.set_defaults(func=command_bench_validate)
    bp = sub.add_parser("bench-pidinet", help="re-measure official PiDiNet variants on BSDS test")
    bp.add_argument("variants", nargs="*", default=list(PIDINET_VARIANTS))
    bp.add_argument("--images", type=int, default=0, help="first N images only (smoke)")
    bp.add_argument("--workers", type=int, default=12)
    bp.add_argument("--threads", type=int, default=12)
    bp.add_argument("--repeats", type=int, default=5)
    bp.set_defaults(func=command_bench_pidinet)
    bt = sub.add_parser("bench-teed", help="re-measure official TEED on BIPEDv2 test")
    bt.add_argument("--checkpoint", default="5/5_model.pth")
    bt.add_argument("--images", type=int, default=0)
    bt.add_argument("--workers", type=int, default=12)
    bt.add_argument("--threads", type=int, default=12)
    bt.add_argument("--repeats", type=int, default=5)
    bt.set_defaults(func=command_bench_teed)
    report = sub.add_parser("pilot-report", help="latency, tables and demo panels for the pilot")
    report.add_argument("--threads", type=int, default=12)
    report.add_argument("--repeats", type=int, default=4)
    report.set_defaults(func=command_pilot_report)
    rm_ = sub.add_parser("rival-maps", help="E9: official rival maps on the test (or rehearsal) sets + hash manifest")
    rm_.add_argument("--mode", choices=tuple(TEST_SETS), default="test")
    rm_.add_argument("--threads", type=int, default=6)
    rm_.set_defaults(func=command_rival_maps)
    stt = sub.add_parser("score-test", help="E9: open the tests ONCE, score everything, pre-registered verdicts")
    stt.add_argument("--mode", choices=tuple(TEST_SETS), default="test")
    stt.add_argument("--ours", nargs="*", help="rehearsal only: row/size=state.pt[,state.pt]")
    stt.add_argument("--resume", action="store_true", help="finish an interrupted scoring (same commit only)")
    stt.add_argument("--resamples", type=int, default=1000)
    stt.add_argument("--workers", type=int, default=6)
    stt.add_argument("--threads", type=int, default=6)
    stt.set_defaults(func=command_score_test)
    lat = sub.add_parser("latency", help="E9: one CPU latency harness for every model (1280x720)")
    lat.add_argument("--threads", type=int, default=6, help="the 'all threads' setting (physical cores)")
    lat.add_argument("--warmup", type=int, default=3)
    lat.add_argument("--rounds", type=int, default=20)
    lat.set_defaults(func=command_latency)
    clean = sub.add_parser("clean", help="delete disposable files (dry run unless --yes)")
    clean.add_argument("--only", nargs="+", choices=sorted(CLEAN_CATEGORIES))
    clean.add_argument("--yes", action="store_true")
    clean.set_defaults(func=command_clean)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
