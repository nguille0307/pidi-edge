"""Wave 1 (README "Ola 1"): each run changes one thing and leaves the control's path untouched."""
import argparse
import functools
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from pidiedge import pidi_kaggle as pk
from pidiedge import pidi_train as pt
from pidiedge.pidi_edge import build_pidi_edge, count_conv_macs, count_parameters, reparameterize

ROOT = Path(__file__).resolve().parents[1]
SLIM = {"color_stem": False, "crisp_head": False, "width": 32, "widths": [32, 64, 96, 96], "side_channels": 8,
        "pool_first_side": True}


def _pair(name="p", height=80, width=100, value=None):
    rng = np.random.default_rng(len(name))
    image = rng.integers(60, 255, (height, width, 3)).astype(np.uint8)
    if value is not None:
        image[:] = value
    truth = np.zeros((height, width), bool)
    truth[height // 2] = True
    truth[:, 30] = True
    return pt.EdgePair(name, image, truth)


# ------------------------------------------------------------------ slim Small
def test_slim_small_has_the_reported_cost_and_exports_the_same_map():
    torch.manual_seed(0)
    model = build_pidi_edge("small", **SLIM).eval()
    value = torch.rand(1, 3, 96, 128)
    with torch.no_grad():
        before = model(value)
        exported = model.forward_export(value)
        deploy = reparameterize(model)
        after = deploy(value)
    assert before.shape == (1, 1, 96, 128)
    assert torch.allclose(before, after, atol=1e-5) and torch.allclose(before, exported, atol=1e-5)
    assert count_parameters(deploy) == 132_585
    assert count_conv_macs(deploy, 720, 1280, 3) / 1e9 == pytest.approx(14.41, abs=0.01)


def test_slim_small_accepts_any_size_and_checks_its_widths():
    model = build_pidi_edge("small", **SLIM).eval()
    with torch.no_grad():
        assert model(torch.rand(1, 3, 45, 61)).shape == (1, 1, 45, 61)
    with pytest.raises(ValueError):
        build_pidi_edge("small", **{**SLIM, "width": 30})


# ------------------------------------------------------------------ mirrored border
@pytest.mark.parametrize("cy,cx,half", [(0, 0, 40), (79, 99, 200), (40, 50, 10)])
def test_reflect_window_matches_numpy_padding(cy, cx, half):
    image = _pair().image_bgr
    pad = half + 1
    padded = np.pad(image, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    expected = padded[cy + pad - half:cy + pad + half, cx + pad - half:cx + pad + half]
    assert (pt._window_reflect(image, cy, cx, half) == expected).all()


def test_full_reflect_only_changes_the_pixels_outside_the_image():
    pair = _pair()
    black_seen = 0
    for seed in range(30):
        a = pt.augment_crop(pair, 64, np.random.default_rng(seed))
        b = pt.augment_crop(pair, 64, np.random.default_rng(seed), reflect=True)
        assert (a[1] == b[1]).all() and (a[2] == b[2]).all()  # same labels, same ignored pixels
        assert (a[0][a[2]] == b[0][b[2]]).all()  # same image wherever the loss looks
        black_seen += int((a[0].max(-1) == 0).sum())
        assert b[0].max(-1).min() > 0  # source values start at 60: any black would be padding
    assert black_seen > 0


# ------------------------------------------------------------------ VOC the official way
def test_flip_never_rotates():
    pair = _pair()
    seen = set()
    for seed in range(20):
        _, target, _ = pt.sample_batch([pair], 80, 1, np.random.default_rng(seed), augment="flip")
        rows = target[0, 0].sum(1)
        assert int(rows.argmax()) == 40  # the horizontal line stays where it was
        seen.add(int(target[0, 0].sum(0).argmax()))
    assert len(seen) > 2  # crops and flips still move the vertical line


def test_per_sample_mixing_uses_every_source_with_its_own_augmentation(monkeypatch):
    calls = []
    real = pt.sample_batch

    def spy(pairs, size, batch, rng, augment="rot90", *rest):
        calls.append((pairs[0].name, batch, augment))
        return real(pairs, size, batch, rng, augment, *rest)

    monkeypatch.setattr(pt, "sample_batch", spy)
    sources = [([_pair("bsds")], 0.6), ([_pair("voc")], 0.4)]
    pt.train(build_pidi_edge("nano"), sources, steps=20, crop=32, batch=8, lr=1e-3, augment="full",
             source_augments=["full", "flip"], mix_per_sample=True)
    assert len(calls) == 160 and all(batch == 1 for _, batch, _ in calls)
    assert {(name, augment) for name, _, augment in calls} == {("bsds", "full"), ("voc", "flip")}
    assert 0.25 < np.mean([name == "voc" for name, _, _ in calls]) < 0.55
    mixed = [len({name for name, _, _ in calls[i:i + 8]}) for i in range(0, 160, 8)]
    assert sum(m == 2 for m in mixed) > 15  # most batches hold both sources


def test_voc_augment_follows_the_active_sources():
    spec = {"name": "x", "bsds_mix": 0.6, "voc_mix": 0.4, "augment": "full", "voc_augment": "flip"}
    assert pk.source_augments(spec) == ["full", "flip"]
    assert pk.source_augments({**spec, "bsds_mix": 0.3}) == ["full", "full", "flip"]
    assert pk.source_augments({"name": "x", "bsds_mix": 1.0}) is None


# ------------------------------------------------------------------ self-distillation
def test_replacing_the_label_reaches_every_map_and_keeps_the_hard_class_weights():
    target = (torch.rand(1, 1, 8, 8) > 0.7).float()
    valid = torch.ones_like(target, dtype=torch.bool)
    maps = [torch.randn(1, 1, 8, 8, requires_grad=True) for _ in range(6)]
    same = pt.pidi_loss(maps[0], tuple(maps[1:]), target, valid, soft=target.clone())
    assert torch.allclose(same, pt.pidi_loss(maps[0], tuple(maps[1:]), target, valid))
    soft = 0.2 * target + 0.8 * torch.full_like(target, 0.5)
    grads = torch.autograd.grad(pt.pidi_loss(maps[0], tuple(maps[1:]), target, valid, 0.0, soft=soft), maps)
    hard = torch.autograd.grad(pt.pidi_loss(maps[0], tuple(maps[1:]), target, valid, 0.0), maps)
    assert all(not torch.allclose(a, b) for a, b in zip(grads, hard))
    # d(BCE)/d(logit) = weight·(p − label), so the ratio exposes the class weight: it must be the hard one.
    p = maps[1].sigmoid().detach()
    assert torch.allclose(grads[1] / (p - soft), hard[1] / (p - target), rtol=1e-3)


def test_first_step_of_replace_mode_equals_plain_training():
    import copy
    start = build_pidi_edge("nano")
    plain, taught = copy.deepcopy(start), copy.deepcopy(start)
    kwargs = dict(steps=1, crop=32, batch=2, lr=1e-3, seed=3)
    a = pt.train(plain, [_pair()], **kwargs)
    b = pt.train(taught, [_pair()], ema=copy.deepcopy(start), ema_decay=0.9995, self_distill=0.8,
                 self_distill_mode="replace", **kwargs)
    assert a[0]["loss"] == b[0]["loss"]  # w(0) = 0
    with pytest.raises(ValueError):
        pt.train(taught, [_pair()], self_distill_mode="nope", **kwargs)


# ------------------------------------------------------------------ the frozen plan
def _manage():
    spec = importlib.util.spec_from_file_location(
        "manage_w1", ROOT / "experiments" / "neural_edge_pidi" / "manage.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _w1_plan():
    return _manage()._plan("w1", argparse.Namespace(steps=40000, amp=True, crisp=False, max_hours=10.0))


def _changes(control: dict, run: dict) -> dict:
    return {k: run.get(k) for k in set(control) | set(run) if control.get(k) != run.get(k) and k != "name"}


def test_every_wave1_run_differs_from_its_control_only_in_the_declared_keys():
    plans = ROOT / "experiments" / "neural_edge_pidi" / "plans"
    controls = {r["name"]: r for kind in ("audit", "r1") for r in json.loads((plans / f"{kind}.json").read_text())["runs"]}
    plan = json.loads((plans / "w1.json").read_text(encoding="utf-8"))  # the frozen plan that will be launched
    if (ROOT / "runs").exists():  # only the lab has the control's data manifest needed to rebuild it
        rebuilt = _w1_plan()
        assert (rebuilt["runs"], rebuilt["lanes"]) == (plan["runs"], plan["lanes"])
    runs = {r["name"]: r for r in plan["runs"]}
    expected = {
        "w1_port_wd0": ("audit_pidinet_recipe_40k", {"weight_decay": 0.0}),
        "w1_voc_official": ("r_bsds_voc21_40k", {"bsds_mix": 28800 / 49006, "voc_mix": 20206 / 49006,
                                                 "voc_augment": "flip", "mix_per_sample": True}),
        "w1_reflect": ("r_bsds_voc21_40k", {"augment": "full_reflect"}),
        "w1_selfdistill": ("r_bsds_voc21_40k", {"ema_decay": 0.9995, "self_distill": 0.8,
                                                "self_distill_mode": "replace", "checkpoint_weights": "raw"}),
        "w1_slim": ("r_biped_40k", {"overrides": SLIM}),
        # amendment of 2026-12-24: the controls again, on the same machine and with two seeds
        "c_bsds_s0": ("r_bsds_voc21_40k", {}), "c_bsds_s1": ("r_bsds_voc21_40k", {"seed": 1}),
        "c_biped_s0": ("r_biped_40k", {}), "c_biped_s1": ("r_biped_40k", {"seed": 1}),
    }
    assert set(runs) == set(expected)
    for name, (control, changes) in expected.items():
        assert _changes(controls[control], runs[name]) == pytest.approx(changes) if name == "w1_voc_official" \
            else _changes(controls[control], runs[name]) == changes, name
    assert sorted(n for lane in plan["lanes"] for n in lane) == sorted(runs)
    assert "train_splits" not in plan  # validation decides, so nobody trains on it
    assert all(lane[0].startswith("c_") for lane in plan["lanes"]) and plan["min_gpus"] == len(plan["lanes"]) == 2


def test_the_rehearsal_only_shortens_the_runs():
    plans = ROOT / "experiments" / "neural_edge_pidi" / "plans"
    full, check = (json.loads((plans / f"{k}.json").read_text(encoding="utf-8")) for k in ("w1", "w1check"))
    assert len(full["runs"]) == len(check["runs"]) == 9 and full["lanes"] == check["lanes"]
    assert full["voc_tar_sha256"] == check["voc_tar_sha256"] and check["min_gpus"] == 2
    for a, b in zip(full["runs"], check["runs"]):
        assert a["name"] == b["name"] and _changes(a, b) == {"steps": 300, "checkpoint_every": 300}


# ------------------------------------------------------------------ lanes
TOY = {"variant": "nano", "overrides": {}, "bsds_mix": 0.5, "steps": 4, "crop": 32, "batch": 2, "lr": 2e-3,
       "seed": 1, "amp": False, "checkpoint_every": 4, "resume_every": 4}


def test_lanes_join_into_one_verified_summary(tmp_path):
    """Two real processes with stand-in data; one run fails and must not hide the others."""
    code = tmp_path / "code"
    (code / "plans").mkdir(parents=True)
    shutil.copytree(ROOT / "src" / "pidiedge", code / "pidiedge",
                    ignore=shutil.ignore_patterns("__pycache__"))
    with (code / "pidiedge" / "pidi_kaggle.py").open("a", encoding="utf-8") as handle:
        handle.write('''
def load_training_data(*args, **kwargs):
    import numpy as np
    truth = np.zeros((80, 100), bool); truth[40] = True
    pairs = [pt.EdgePair("p", np.full((80, 100, 3), 90, np.uint8), truth)]
    return pairs, pairs
''')
    runs = [dict(TOY, name="a"), dict(TOY, name="b", variant="nope"), dict(TOY, name="c")]
    (code / "plans" / "toy.json").write_text(json.dumps(
        {"version": pk.PLAN_VERSION, "runs": runs, "lanes": [["b", "a"], ["c"]], "max_hours": 1.0}))
    summary = pk.run_lanes(code, tmp_path, tmp_path / "work", "toy", "sha", device="cpu")
    first = json.loads((tmp_path / "work" / "toy" / "summary_lane0.json").read_text())
    assert [row["name"] for row in first["runs"]] == ["b", "a"]  # a lane keeps its own order: the control goes first
    out = tmp_path / "work" / "toy"
    assert [r["name"] for r in summary["runs"]] == ["a", "b", "c"]
    assert "error" in summary["runs"][1] and "error" not in summary["runs"][0] and "error" not in summary["runs"][2]
    assert set(summary["lane_exit_codes"].values()) == {0}
    sums = json.loads((out / "SHA256SUMS.json").read_text())
    assert all(pk._sha(out / name) == value for name, value in sums.items())
    assert {"summary.json", "runs/a/state_000004.pt", "runs/c/state_000004.pt"} <= set(sums)


def test_lanes_refuse_a_machine_without_enough_gpus(tmp_path, monkeypatch):
    (tmp_path / "plans").mkdir()
    (tmp_path / "plans" / "toy.json").write_text(json.dumps(
        {"version": pk.PLAN_VERSION, "runs": [dict(TOY, name="a")], "lanes": [["a"]], "max_hours": 1.0, "min_gpus": 2}))
    monkeypatch.setattr(pk.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(pk.torch.cuda, "device_count", lambda: 1)
    with pytest.raises(RuntimeError, match="needs 2 GPUs"):
        pk.run_lanes(tmp_path, tmp_path, tmp_path / "work", "toy", "sha")


# ------------------------------------------------------------------ measuring: statistics, projection and verdicts
def _counts(quality, images=30, seed=0):
    """Fake per-image counts whose ODS is close to ``quality``; the same seed gives the same images."""
    rng = np.random.default_rng(seed)
    truth = rng.integers(800, 1200, images)
    level = np.clip(quality + rng.normal(0, 0.03, images), 0, 1)
    curve = np.linspace(1.05, 0.95, 99)
    matched = np.minimum((level[:, None] * truth[:, None] * curve), truth[:, None]).astype(np.int64)
    predicted = np.repeat(truth[:, None], 99, 1)
    return np.stack([matched, predicted, matched, predicted], axis=1)


def test_control_bootstrap_is_the_paired_one_with_a_single_control():
    from pidiedge import pidi_eval as pe
    a, b = _counts(0.76), _counts(0.78)
    one, paired = pe.control_bootstrap([a], b, 200), pe.paired_bootstrap(a, b, 200)
    assert one["delta"] == pytest.approx(paired["delta"]) and one["ci95"] == pytest.approx(paired["ci95"])
    two = pe.control_bootstrap([a, b], b, 200)
    assert two["delta"] == pytest.approx(paired["delta"] / 2) and two["control_spread"] == pytest.approx(paired["delta"])
    assert pe.control_bootstrap([a, a], a, 50)["delta"] == 0


def test_verdicts_follow_the_registered_rules():
    manage = _manage()
    base = {"c_bsds_s0": 0.760, "c_bsds_s1": 0.7605, "r_bsds_voc21_40k": 0.760, "c_biped_s0": 0.875,
            "c_biped_s1": 0.8752, "r_biped_40k": 0.875, "w1_voc_official": 0.772, "w1_reflect": 0.760,
            "w1_selfdistill": 0.750, "w1_slim": 0.8745, "w1_port_wd0": 0.750}

    counts = functools.lru_cache(maxsize=None)(_counts)

    def decide(quality, speed):
        return manage._w1_decisions(lambda run, name: counts(quality[run]), speed, 20)

    report = decide(base, {"slim_is_faster": True})
    passes = {run: row["passes"] for run, row in report["verdicts"].items()}
    assert passes == {"w1_voc_official": True, "w1_reflect": False, "w1_selfdistill": False, "w1_slim": True,
                      "w1_port_wd0": True}
    assert report["adopted"] == [] and all(report["controls_are_steady"].values())
    assert decide(base, None)["verdicts"]["w1_slim"]["passes"] is None  # no speed measured: no verdict
    assert decide(base, {"slim_is_faster": False})["verdicts"]["w1_slim"]["passes"] is False
    worse = decide({**base, "w1_slim": 0.865, "w1_port_wd0": 0.70, "c_bsds_s1": 0.770}, {"slim_is_faster": True})
    assert worse["verdicts"]["w1_slim"]["passes"] is False and worse["verdicts"]["w1_port_wd0"]["passes"] is False
    assert not worse["controls_are_steady"]["c_bsds"] and "undecided" in worse["verdicts"]["w1_reflect"]["note"]


def test_rehearsal_projects_the_session_and_blocks_what_does_not_fit():
    manage = _manage()
    full = {"runs": [{"name": n, "steps": 36000} for n in "abc"], "lanes": [["a", "b"], ["c"]], "min_gpus": 2}
    checks = {"hashes_ok": True, "t4": True, "code_manifest_ok": True, "step_scale_1": True, "runs_failed": []}

    def project(speed, gpus=2, **changes):
        summary = {"gpus": gpus, "data_seconds": 360, "runs": [{"name": n, "steps_per_second": speed} for n in "abc"]}
        return manage._project_full_session(summary, full, checks | changes)

    assert project(5.0)["projected_lane_hours"] == [4.1, 2.1] and project(5.0)["ready_for_full"]
    assert not project(1.5)["ready_for_full"]  # 13.4 h
    assert not project(5.0, gpus=1)["ready_for_full"] and not project(5.0, hashes_ok=False)["ready_for_full"]
    assert project(5.0, runs_failed=["a"]) == {"projected_lane_hours": None, "gpus": 2, "ready_for_full": False}


# ------------------------------------------------------------------ launch checks (Kaggle is a stub: nothing is sent)
@pytest.mark.parametrize("kind", ["voc-pack", "train-w1check", "train-w1"])
def test_launch_refuses_until_smoke_upload_and_inputs_are_ready(tmp_path, monkeypatch, kind):
    manage = _manage()
    sent = []
    state = {"status": "KernelWorkerStatus.RUNNING", "hours": "3.16h"}

    def stub(*args, **_kwargs):
        sent.append(args)
        if args[:2] == ("kernels", "push"):
            return argparse.Namespace(returncode=0, stdout="Kernel version 1 successfully pushed.", stderr="")
        if args[0] == "quota":
            return argparse.Namespace(returncode=0, stdout="Warning: outdated\n" + json.dumps(
                [{"resource": "GPU", "remaining": state["hours"], "refreshAt": "2026-12-26T00:00:00"}]))
        return argparse.Namespace(stdout=state["status"] if args[1] == "status" else "pushed", returncode=0)

    monkeypatch.setattr(manage, "kaggle", stub)
    monkeypatch.setattr(manage, "HERE", tmp_path)
    monkeypatch.setattr(manage, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(manage, "KERNELS", tmp_path / "kernels")
    monkeypatch.setattr(manage, "TRAIN_RUNS", tmp_path / "runs" / "train")
    (tmp_path / "kernels" / kind).mkdir(parents=True)
    sources = [manage.KERNEL_SLUGS["voc-pack"]] if kind != "voc-pack" else []
    (tmp_path / "kernels" / kind / "kernel-metadata.json").write_text(json.dumps({"kernel_sources": sources}))
    built = {"kind": "w1", "code_manifest_sha256": "abc"}
    (tmp_path / "build_manifest.json").write_text(json.dumps(built))

    def pushed():
        return [a for a in sent if a[1] == "push"]

    args = argparse.Namespace(kind=kind)
    with pytest.raises(SystemExit, match="smoke"):
        manage.command_launch(args)
    (tmp_path / "smoke_train_w1.json").write_text(json.dumps(built))
    with pytest.raises(SystemExit, match="upload-code"):
        manage.command_launch(args)
    (tmp_path / "uploaded_code.json").write_text(json.dumps({"code_manifest_sha256": "old"}))
    with pytest.raises(SystemExit, match="upload-code"):
        manage.command_launch(args)
    (tmp_path / "uploaded_code.json").write_text(json.dumps(built))
    if sources:
        with pytest.raises(SystemExit, match="has not finished"):
            manage.command_launch(args)
        state["status"] = "KernelWorkerStatus.COMPLETE"
    if kind == "train-w1":
        with pytest.raises(SystemExit, match="3.16 h of GPU quota left"):
            manage.command_launch(args)
        state["hours"] = "30.00h"
        with pytest.raises(SystemExit, match="rehearsal"):
            manage.command_launch(args)
        report = tmp_path / "runs" / "train" / "w1check" / "output_1" / "verification.json"
        report.parent.mkdir(parents=True)
        report.write_text(json.dumps({"ready_for_full": True, "code_manifest_sha256": "old"}))
        with pytest.raises(SystemExit, match="rehearsal"):
            manage.command_launch(args)
        report.write_text(json.dumps({"ready_for_full": True, "code_manifest_sha256": "abc"}))
    assert not pushed()
    assert manage.command_launch(args) == 0 and len(pushed()) == 1


def test_run_w1_goes_in_order_waits_for_the_quota_and_resumes(tmp_path, monkeypatch):
    from datetime import datetime, timezone
    manage, sent, clock = _manage(), [], {"quota": [3.16, 3.0, 3.0, 2.9, 2.9, 30.0], "stops": True}
    code = tmp_path / "code"
    code.mkdir()
    (code / "CODE_SHA256.json").write_text("{}")
    code_sha = manage.sha(code / "CODE_SHA256.json")
    for name, value in {"HERE": tmp_path, "CODE": code, "RUNS": tmp_path / "runs", "KERNELS": tmp_path / "kernels",
                        "PLANS": tmp_path / "plans", "TRAIN_RUNS": tmp_path / "runs" / "train"}.items():
        monkeypatch.setattr(manage, name, value)
    (tmp_path / "build_manifest.json").write_text(json.dumps({"kind": "w1", "code_manifest_sha256": code_sha}))
    (tmp_path / "smoke_train_w1.json").write_text(json.dumps({"code_manifest_sha256": code_sha}))
    (tmp_path / "plans").mkdir()
    for kind, hours in (("w1", 10.0), ("w1check", 1.0)):
        (tmp_path / "plans" / f"{kind}.json").write_text(json.dumps({"min_quota_hours": hours}))
    for kind in ("voc-pack", "train-w1check", "train-w1"):
        (tmp_path / "kernels" / kind).mkdir(parents=True)
        (tmp_path / "kernels" / kind / "kernel-metadata.json").write_text(json.dumps({"kernel_sources": []}))

    def kaggle(*args, **_kwargs):
        out = ""
        if args[0] == "quota":
            left = clock["quota"].pop(0) if len(clock["quota"]) > 1 else clock["quota"][0]
            out = json.dumps([{"resource": "GPU", "remaining": f"{left}h", "refreshAt": "2026-12-26T00:00:00"}])
        elif args[:2] == ("datasets", "download"):
            shutil.copy(code / "CODE_SHA256.json", args[args.index("-p") + 1])
        elif args[:2] == ("kernels", "push"):
            sent.append(Path(args[-1]).name)
            out = "Kernel version 1 successfully pushed."
        elif args[:2] == ("kernels", "status"):
            failed = clock["stops"] and "train-w1check" in args[2]
            out = f'{args[2]} has status "KernelWorkerStatus.{"ERROR" if failed else "COMPLETE"}"'
        elif args[:2] == ("datasets", "version"):
            sent.append("code")
        return argparse.Namespace(returncode=0, stdout=out, stderr="")

    def fetch(args):
        target = tmp_path / "runs" / "train" / args.kind / "output_1"
        target.mkdir(parents=True)
        (target / "verification.json").write_text(json.dumps({
            "code_manifest_sha256": code_sha, "ready_for_full": True, "projected_lane_hours": [6.0, 7.5], "gpus": 2,
            "total_hours": 0.2}))
        sent.append(f"fetch {args.kind}")
        return 0

    monkeypatch.setattr(manage, "kaggle", kaggle)
    monkeypatch.setattr(manage, "command_fetch_train", fetch)
    monkeypatch.setattr(manage.time, "sleep", lambda _s: sent.append("wait"))
    monkeypatch.setattr(manage.subprocess, "run", lambda command, check: sent.append(command[3]))
    args = argparse.Namespace(every=0, quota_every=0, quota_wait_hours=1, only_check=False)
    monkeypatch.setattr(manage, "W1_NOT_BEFORE", datetime(2999, 1, 1, tzinfo=timezone.utc))
    with pytest.raises(SystemExit, match="not before"):
        manage.command_run_w1(args)
    assert sent == []  # nothing reaches Kaggle before the agreed time
    monkeypatch.setattr(manage, "W1_NOT_BEFORE", datetime(2000, 1, 1, tzinfo=timezone.utc))
    with pytest.raises(SystemExit, match="ended as ERROR"):
        manage.command_run_w1(args)
    assert sent == ["code", "voc-pack", "train-w1check"]  # a broken rehearsal never reaches the full training
    sent.clear()
    clock["stops"] = False
    assert manage.command_run_w1(argparse.Namespace(**{**vars(args), "only_check": True})) == 0
    assert sent == ["fetch w1check"]  # started again: it does not upload or launch twice
    sent.clear()
    with manage._only_one_run_w1(), pytest.raises(SystemExit, match="another process"):
        manage.command_run_w1(args)
    assert manage.command_run_w1(args) == 0
    assert [s for s in sent if s != "wait"] == ["train-w1", "fetch w1", "score-train", "speed-w1", "decide-w1"]
    assert sent.index("wait") < sent.index("train-w1")  # it waited for the new quota
    (tmp_path / "runs" / "train" / "w1" / "output_1" / "decision_w1.json").write_text("{}")
    sent.clear()
    assert manage.command_run_w1(args) == 0 and sent == []  # once decided, nothing runs again
