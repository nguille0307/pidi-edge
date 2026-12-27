"""PiDi-Edge training on a Kaggle GPU, driven by a frozen JSON plan.

The kernel's ``run.py`` only checks the code dataset's hash and calls :func:`main`.
Everything a run does is in the plan (``code/plans/<kind>.json``), so the plan is
part of the hashed code and cannot change after the build.

Inside the kernel:
* data is located under ``/kaggle/input`` and every file is checked by SHA-256 against
  the frozen manifests (BIPEDv2 human pairs + BSDS500 consensus labels);
* each run trains with :func:`pidi_train.train` and saves checkpoints in the same format
  as the CPU pilot (``variant`` + ``overrides`` + ``state_dict``);
* no validation or test image is read: scoring happens locally afterwards with the
  validated evaluator, so the kernel cannot leak anything about held-out data.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

import torch

from . import pidi_train as pt
from .pidi_edge import build_pidi_edge, count_parameters

BIPED2_MARKER = Path("BIPEDv2") / "BIPEDv2" / "BIPED" / "edges"
PLAN_VERSION = "pidi-kaggle-plan-v1"


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def find_biped_root(input_root: Path) -> Path:
    """The folder that plays the role of ``/kaggle/input/datasets/xavysp/biped/``."""
    hits = sorted({p.parents[3] for p in input_root.rglob("edges") if p.as_posix().endswith(BIPED2_MARKER.as_posix())})
    if len(hits) != 1:
        raise RuntimeError(f"expected one BIPEDv2 copy under {input_root}, found {len(hits)}")
    return hits[0]


def find_bsds_root(input_root: Path) -> Path:
    hits = sorted(p.parent for p in input_root.rglob("ground_truth")
                  if (p.parent / "images" / "train").is_dir() and (p / "train").is_dir())
    if len(hits) != 1:
        raise RuntimeError(f"expected one BSDS500 copy under {input_root}, found {len(hits)}")
    return hits[0]


TRAIN_SPLITS = ("train", "validation")  # the only splits a plan may train on; test never


def load_training_data(code: Path, input_root: Path, annotators: bool = False,
                       keep_gray: bool = False, splits: tuple[str, ...] = ("train",)) -> tuple[list, list]:
    """BIPEDv2 human pairs and BSDS500 consensus pairs of ``splits``, all hash-checked.

    ``splits`` is ("train",) for every experiment; E9 trains on ("train", "validation"),
    the protocol of the published baselines (BSDS train+val 300, BIPEDv2 train 200).
    ``annotators`` also attaches each BSDS image's per-annotator boundaries (E6), read
    from the dataset's .mat files after checking their SHA-256 against the manifest.
    """
    if not splits or any(split not in TRAIN_SPLITS for split in splits) or len(set(splits)) != len(splits):
        raise ValueError(f"training splits must be distinct names from {TRAIN_SPLITS}, got {splits!r}")

    def records_of(dataset: str) -> list[dict]:
        return [r for split in splits for r in _jsonl(code / "splits" / dataset / f"{split}.jsonl")]

    biped = pt.load_biped_pairs(records_of("biped2"), find_biped_root(input_root), keep_gray=keep_gray)
    records = records_of("bsds500")
    bsds_root = find_bsds_root(input_root)
    bsds = pt.load_bsds_pairs(records, bsds_root, code / "labels" / "bsds500_consensus")
    if annotators:
        from . import pidi_data as pd
        attached = []
        for pair, record in zip(bsds, records):
            path = bsds_root / record["truth_relpath"]
            if pd.sha256_file(path) != record["truth_sha256"]:
                raise ValueError(f"ground-truth hash mismatch: {path}")
            stack = pd.read_bsds_boundaries(path)
            if stack.shape[1:] != pair.truth.shape:
                raise ValueError(f"annotator/label size differ: {path.name}")
            attached.append(dataclasses.replace(pair, annotators=stack))
        bsds = attached
    return biped, bsds


def environment(device: str, code_sha: str) -> dict:
    import cv2
    import numpy

    info = dict(python=sys.version, platform=platform.platform(), torch=torch.__version__,
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), numpy=numpy.__version__,
                opencv=cv2.__version__, device=device, code_manifest_sha256=code_sha,
                gpu=torch.cuda.get_device_name(0) if device == "cuda" else None)
    try:
        info["pip_freeze"] = subprocess.run([sys.executable, "-m", "pip", "list", "--format=freeze"],
                                            capture_output=True, text=True, timeout=120).stdout.splitlines()
    except Exception as exc:  # pragma: no cover - informative only
        info["pip_freeze_error"] = type(exc).__name__
    return info


def _atomic_save(value, path: Path) -> None:
    """torch.save through a temporary file, so a killed session never leaves half a file."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def training_sources(spec: dict, biped: list, bsds: list, voc=None):
    """Per-batch source mixture: BIPEDv2, BSDS500 (``bsds_mix``) and VOC Context (``voc_mix``).

    Sources with zero probability are dropped; a single remaining source is returned bare.
    """
    voc_mix = spec.get("voc_mix", 0.0)
    if voc_mix and voc is None:
        raise RuntimeError(f"{spec['name']} needs the VOC Context pack")
    mixture = [(biped, 1.0 - spec["bsds_mix"] - voc_mix), (bsds, spec["bsds_mix"]), (voc, voc_mix)]
    mixture = [(source, p) for source, p in mixture if p > 1e-9]
    return mixture[0][0] if len(mixture) == 1 else mixture


def source_augments(spec: dict) -> list[str] | None:
    """Augmentation of each source of :func:`training_sources`, when VOC has its own (``voc_augment``)."""
    if not spec.get("voc_augment"):
        return None
    base, voc_mix = spec.get("augment", "rot90"), spec.get("voc_mix", 0.0)
    shares = ((1.0 - spec["bsds_mix"] - voc_mix, base), (spec["bsds_mix"], base), (voc_mix, spec["voc_augment"]))
    return [augment for share, augment in shares if share > 1e-9]


def run_one(spec: dict, biped: list, bsds: list, out: Path, device: str, voc=None) -> dict:
    """Train one plan entry; checkpoints at every ``checkpoint_every`` steps (and the last).

    Resumable (plan key ``resume_every``, used on Colab): the full training state is
    written to ``resume.pt`` and a finished run leaves ``result.json``. Running the
    same plan again in the same folder skips finished runs and continues the
    interrupted one from its last saved step, after checking it is the same plan entry.
    """
    out.mkdir(parents=True, exist_ok=True)
    done = out / "result.json"
    if done.exists():
        result = json.loads(done.read_text(encoding="utf-8"))
        if result.get("plan_entry") != spec:
            raise RuntimeError(f"{out} holds a finished run of a different plan entry")
        print(f"{spec['name']} already finished, skipped", flush=True)
        return {k: v for k, v in result.items() if k != "plan_entry"} | {"reused": True}
    resume_path = out / "resume.pt"
    resume = None
    if resume_path.exists():
        saved = torch.load(resume_path, map_location="cpu", weights_only=False)
        if saved["plan_entry"] != spec:
            raise RuntimeError(f"{resume_path} belongs to a different plan entry")
        resume = saved["state"]
        print(f"{spec['name']} resumes at step {resume['step']}", flush=True)
    torch.manual_seed(spec["seed"])  # the initial weights depend on the seed only, not on earlier runs
    model = build_pidi_edge(spec["variant"], **spec["overrides"])
    ema = copy.deepcopy(model) if spec.get("ema_decay") else None  # E3+: checkpoints hold the EMA weights
    sources = training_sources(spec, biped, bsds, voc)
    log_path = out / "log.jsonl"
    if resume and log_path.exists():  # drop rows logged after the saved step: they are trained again
        rows = [line for line in log_path.read_text(encoding="utf-8").splitlines()
                if line.strip() and json.loads(line)["step"] <= resume["step"]]
        log_path.write_text("".join(row + "\n" for row in rows), encoding="utf-8")
    log = log_path.open("a" if resume else "w", encoding="utf-8")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def on_step(row: dict) -> None:
        log.write(json.dumps(row) + "\n")
        if row["step"] % 500 == 0 or row["step"] == spec["steps"]:
            log.flush()
            print(f"{spec['name']} {row['step']}/{spec['steps']} loss {row['loss']:.4f} "
                  f"{row['seconds']:.0f}s", flush=True)

    def on_checkpoint(step: int) -> None:
        averaged = ema is not None and spec.get("checkpoint_weights", "ema") == "ema"
        weights = ema if averaged else model
        state = {"model": {k: v.detach().cpu() for k, v in weights.state_dict().items()},
                 "weights": "ema" if averaged else "raw",
                 "variant": spec["variant"], "overrides": spec["overrides"], "step": step,
                 "input": pt.INPUT_CONTRACT, "plan_entry": spec}
        if averaged:
            state["raw_model"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        elif ema is not None:
            state["ema_model"] = {k: v.detach().cpu() for k, v in ema.state_dict().items()}
        _atomic_save(state, out / f"state_{step:06d}.pt")

    def on_resume_state(state: dict) -> None:
        log.flush()
        _atomic_save({"plan_entry": spec, "state": state}, resume_path)

    every = spec.get("checkpoint_every", 0)
    resume_every = spec.get("resume_every", 0)
    history = pt.train(model, sources, steps=spec["steps"], crop=spec["crop"], batch=spec["batch"],
                       lr=spec["lr"], weight_decay=spec.get("weight_decay", 1e-4), seed=spec["seed"],
                       on_step=on_step,
                       checkpoint_every=every, on_checkpoint=on_checkpoint if every else None,
                       device=device, amp=spec["amp"], augment=spec.get("augment", "rot90"),
                       resume=resume, resume_every=resume_every,
                       on_resume_state=on_resume_state if resume_every else None,
                       prefetch=spec.get("prefetch", False),
                       ema=ema, ema_decay=spec.get("ema_decay") or 0.999,
                       tanimoto_weight=spec.get("tanimoto_weight", 0.3),
                       optimizer_name=spec.get("optimizer", "adamw_cosine"),
                       loss_name=spec.get("loss", "bce"), self_distill=spec.get("self_distill", 0.0),
                       random_annotator=spec.get("random_annotator", False),
                       teacher_weight=spec.get("teacher_weight", 0.0), label_lift=spec.get("label_lift", False),
                       self_distill_mode=spec.get("self_distill_mode", "add"),
                       source_augments=source_augments(spec), mix_per_sample=spec.get("mix_per_sample", False))
    log.close()
    if len(history) < 2:  # killed after the last step was saved but before result.json
        history = [json.loads(line) for line in (out / "log.jsonl").read_text(encoding="utf-8").splitlines()[-60:]]
    warm = min(50, len(history) - 1)
    timed = history[-1]["seconds"] - history[warm]["seconds"]
    result = {
        "name": spec["name"], "amp": spec["amp"], "parameters": count_parameters(model), "steps": spec["steps"],
        "seconds": round(history[-1]["seconds"], 1),
        "steps_per_second": round((len(history) - 1 - warm) / max(timed, 1e-9), 3),
        "final_loss": sum(r["loss"] for r in history[-50:]) / min(50, len(history)),
        "peak_memory_mb": round(torch.cuda.max_memory_allocated() / 2**20) if device == "cuda" else None,
        "resumed_from": resume["step"] if resume else None,
    }
    if resume_every:
        done.write_text(json.dumps(result | {"plan_entry": spec}, indent=2), encoding="utf-8")
        resume_path.unlink(missing_ok=True)
    return result


def _write_sums(out: Path) -> None:
    sums = {p.relative_to(out).as_posix(): _sha(p) for p in sorted(out.rglob("*"))
            if p.is_file() and p.name != "SHA256SUMS.json"}
    (out / "SHA256SUMS.json").write_text(json.dumps(sums, indent=2))


def find_voc_pack(input_root: Path) -> Path:
    from .pidi_voc import PACK_NAME
    hits = sorted(input_root.rglob(PACK_NAME))
    if len(hits) != 1:
        raise RuntimeError(f"expected one {PACK_NAME} under {input_root}, found {len(hits)}")
    return hits[0]


LANE_CODE = ("import json, sys; job = json.loads(sys.argv[1]); sys.path.insert(0, job['path']); "
             "from pathlib import Path; from pidiedge import pidi_kaggle as pk; "
             "pk.main(Path(job['code']), Path(job['input']), Path(job['work']), job['plan'], job['sha'], "
             "job['device'], job['step_scale'], Path(job['voc']) if job['voc'] else None, lane=job['lane'])")


def run_lanes(code: Path, input_root: Path, work: Path, plan_name: str, code_sha: str, device: str = "cuda",
              step_scale: float = 1.0, voc_pack: Path | None = None) -> dict:
    """Run ``plan["lanes"]`` as separate processes, one per GPU at a time, then join the results.

    On Kaggle's two-T4 machine the lanes train side by side and the session costs its
    wall time once. With one GPU (or on the CPU) they run one after the other. Every
    process sees a single GPU, so a run is the same as in a one-GPU session.
    """
    plan = json.loads((code / "plans" / f"{plan_name}.json").read_text(encoding="utf-8"))
    names = [spec["name"] for spec in plan["runs"]]
    if sorted(n for lane in plan["lanes"] for n in lane) != sorted(names):
        raise RuntimeError("the lanes must hold every run exactly once")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("this kernel needs the GPU")
    gpus = torch.cuda.device_count() if device == "cuda" else 1
    if device == "cuda" and gpus < plan.get("min_gpus", 1):  # in a row they would not fit in one Kaggle session
        raise RuntimeError(f"this plan needs {plan['min_gpus']} GPUs and the machine has {gpus}")
    out = work / plan_name
    out.mkdir(parents=True, exist_ok=True)
    started, waiting, running, exits = time.time(), list(range(len(plan["lanes"]))), {}, {}
    while waiting or running:
        for gpu in range(gpus):
            if waiting and gpu not in running:
                lane = waiting.pop(0)
                job = {"path": str(code), "code": str(code), "input": str(input_root), "work": str(work),
                       "plan": plan_name, "sha": code_sha, "device": device, "step_scale": step_scale,
                       "voc": str(voc_pack) if voc_pack else None, "lane": lane}
                env = dict(os.environ, PYTHONUNBUFFERED="1")
                if device == "cuda":
                    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
                print(f"lane {lane} on {device}:{gpu}: {plan['lanes'][lane]}", flush=True)
                running[gpu] = (lane, subprocess.Popen([sys.executable, "-c", LANE_CODE, json.dumps(job)], env=env))
        for gpu, (lane, process) in list(running.items()):
            if process.poll() is not None:
                exits[lane] = process.returncode
                del running[gpu]
        time.sleep(1.0)
    parts, rows = [], {}
    for lane in range(len(plan["lanes"])):
        path = out / f"summary_lane{lane}.json"
        if path.exists():
            parts.append(json.loads(path.read_text()))
            rows.update({row["name"]: row for row in parts[-1]["runs"]})
    missing = {"error": f"its lane stopped before finishing it (exit codes {exits})"}
    summary = {k: v for k, v in (parts[0] if parts else {"plan": plan_name, "step_scale": step_scale}).items()
               if k != "runs"}
    for part in parts:  # only the lanes with a VOC run describe the pack
        summary["train_pairs"] = summary["train_pairs"] | part["train_pairs"]
        if "voc_pack" in part:
            summary["voc_pack"] = part["voc_pack"]
    summary |= {"gpus": gpus, "lanes": plan["lanes"], "lane_exit_codes": exits,
                "total_hours": round((time.time() - started) / 3600, 3),
                "runs": [rows.get(name, {"name": name} | missing) for name in names]}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    _write_sums(out)
    for row in summary["runs"]:
        print(json.dumps(row), flush=True)
    return summary


def main(code: Path, input_root: Path, work: Path, plan_name: str, code_sha: str, device: str = "cuda",
         step_scale: float = 1.0, voc_pack: Path | None = None, teacher_pack: Path | None = None,
         lane: int | None = None) -> dict:
    """Run every entry of ``plans/<plan_name>.json``; one failure does not stop the rest.

    ``step_scale`` only exists for the local dry run (it shrinks every run); the kernel
    always uses 1.0 and records it. ``lane`` runs only the entries of ``plan["lanes"][lane]``
    and leaves the shared summary and hashes to :func:`run_lanes`.
    """
    plan = json.loads((code / "plans" / f"{plan_name}.json").read_text(encoding="utf-8"))
    if plan["version"] != PLAN_VERSION:
        raise RuntimeError(f"unknown plan version {plan['version']}")
    if lane is not None:
        specs = {spec["name"]: spec for spec in plan["runs"]}
        plan["runs"] = [specs[name] for name in plan["lanes"][lane]]  # in the lane's own order
    summary_name = "summary.json" if lane is None else f"summary_lane{lane}.json"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("this kernel needs the GPU")
    torch.backends.cudnn.benchmark = True
    out = work / plan_name
    out.mkdir(parents=True, exist_ok=True)
    (out / ("environment.json" if not lane else f"environment_lane{lane}.json")).write_text(json.dumps(environment(device, code_sha), indent=2))
    started = time.time()
    splits = tuple(plan.get("train_splits", ["train"]))
    biped, bsds = load_training_data(code, input_root,
                                     annotators=any(spec.get("random_annotator") for spec in plan["runs"]),
                                     keep_gray=any(spec.get("label_lift") for spec in plan["runs"]),
                                     splits=splits)
    taught = None  # E5: pairs with DiffusionEdge maps; runs that need them fail alone if the pack is missing
    if any(spec.get("teacher_weight") for spec in plan["runs"]) and teacher_pack and Path(teacher_pack).exists():
        from . import pidi_teacher
        taught = (pidi_teacher.attach(biped, Path(teacher_pack)), pidi_teacher.attach(bsds, Path(teacher_pack)))
    voc, voc_summary = None, None
    if any(spec.get("voc_mix") for spec in plan["runs"]):
        if voc_pack is None:
            raise RuntimeError(f"plan {plan_name} needs the VOC Context pack (voc_pack)")
        from . import pidi_voc
        voc, voc_summary = pidi_voc.load_voc_pairs(_jsonl(code / "splits" / "voc_context" / "train.jsonl"),
                                                   Path(voc_pack))
        expected = plan.get("voc_tar_sha256")  # the VOC images the control run used
        if expected and voc_summary["voc_tar_sha256"] != expected and step_scale == 1.0:
            raise RuntimeError("the VOC pack was built from a different VOC 2010 archive than the control's")
    train_pairs = {"biped2": len(biped), "bsds500": len(bsds)} | ({"voc_context": len(voc)} if voc else {})
    summary = {"plan": plan_name, "plan_sha256": _sha(code / "plans" / f"{plan_name}.json"),
               "code_manifest_sha256": code_sha, "step_scale": step_scale, "train_splits": list(splits),
               "train_pairs": train_pairs,
               "data_seconds": round(time.time() - started, 1), "runs": []}
    if voc_summary:
        summary["voc_pack"] = voc_summary
    if taught:
        summary["teacher_pack"] = pidi_teacher.report_of(Path(teacher_pack))
    for spec in plan["runs"]:
        elapsed_h = (time.time() - started) / 3600
        if elapsed_h > plan["max_hours"]:
            summary["runs"].append({"name": spec["name"], "skipped": f"time budget reached ({elapsed_h:.2f} h)"})
            continue
        spec = dict(spec)
        if device == "cpu" and spec["amp"]:  # local dry run only: fp16 autocast needs CUDA
            spec["amp"], spec["amp_disabled_on_cpu"] = False, True
        if step_scale != 1.0:
            spec["steps"] = max(4, int(spec["steps"] * step_scale))
            if spec.get("checkpoint_every"):
                spec["checkpoint_every"] = max(1, spec["steps"] // 2)
        try:
            data = (biped, bsds)
            if spec.get("teacher_weight"):
                if taught is None:
                    raise RuntimeError("no DiffusionEdge teacher pack: run the teacher cells first")
                data = taught
            summary["runs"].append(run_one(spec, *data, out / "runs" / spec["name"], device, voc))
        except Exception as exc:  # recorded, then the next run starts
            summary["runs"].append({"name": spec["name"], "error": repr(exc),
                                    "traceback": traceback.format_exc()[-4000:]})
            print(f"{spec['name']} FAILED: {exc!r}", flush=True)
        (out / summary_name).write_text(json.dumps(summary, indent=2))
    summary["total_hours"] = round((time.time() - started) / 3600, 3)
    (out / summary_name).write_text(json.dumps(summary, indent=2))
    if lane is not None:
        return summary
    _write_sums(out)
    print(json.dumps({k: v for k, v in summary.items() if k != "runs"}, indent=2))
    for row in summary["runs"]:
        print(json.dumps(row))
    return summary
