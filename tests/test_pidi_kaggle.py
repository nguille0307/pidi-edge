import json

import numpy as np
import pytest
import torch

from pidiedge import pidi_kaggle as pk
from pidiedge import pidi_train as pt


def _pairs(offset):
    rng = np.random.default_rng(offset)
    pairs = []
    for i in range(3):
        image = rng.integers(0, 255, (80, 100, 3)).astype(np.uint8)
        truth = np.zeros((80, 100), bool)
        truth[40, :] = True
        truth[:, 20 + i + offset] = True
        pairs.append(pt.EdgePair(f"p{offset}_{i}", image, truth))
    return pairs


SPEC = {"name": "toy", "variant": "nano", "overrides": {}, "bsds_mix": 0.5, "steps": 12, "crop": 32, "batch": 2,
        "lr": 2e-3, "seed": 1, "amp": False, "checkpoint_every": 6, "resume_every": 4, "augment": "full",
        "prefetch": True}


class _Killed(Exception):
    pass


@pytest.mark.parametrize("ema_decay", [None, 0.9])
def test_a_killed_run_resumes_to_the_same_weights(tmp_path, monkeypatch, ema_decay):
    biped, bsds = _pairs(0), _pairs(5)
    spec = dict(SPEC, ema_decay=ema_decay) if ema_decay else SPEC
    pk.run_one(dict(spec, resume_every=0), biped, bsds, tmp_path / "ref", "cpu")

    real_train = pt.train

    def dies_at_step_9(*args, **kwargs):
        log = kwargs["on_step"]

        def on_step(row):
            log(row)
            if row["step"] == 9:
                raise _Killed

        return real_train(*args, **{**kwargs, "on_step": on_step})

    monkeypatch.setattr(pk.pt, "train", dies_at_step_9)
    with pytest.raises(_Killed):
        pk.run_one(spec, biped, bsds, tmp_path / "run", "cpu")
    monkeypatch.setattr(pk.pt, "train", real_train)
    assert not (tmp_path / "run" / "resume.pt.tmp").exists()

    result = pk.run_one(spec, biped, bsds, tmp_path / "run", "cpu")
    assert result["resumed_from"] == 8
    ref_state = torch.load(tmp_path / "ref" / "state_000012.pt", weights_only=False)
    run_state = torch.load(tmp_path / "run" / "state_000012.pt", weights_only=False)
    keys = ("model", "raw_model") if ema_decay else ("model",)
    for key in keys:
        ref, run = ref_state[key], run_state[key]
        assert all(torch.allclose(ref[k], run[k], atol=1e-6) for k in ref)
    assert run_state["weights"] == ("ema" if ema_decay else "raw")
    if ema_decay:  # the checkpoint's evaluated weights are the average, not the last iterate
        assert any(not torch.allclose(run_state["model"][k], run_state["raw_model"][k])
                   for k in run_state["model"] if run_state["model"][k].dtype.is_floating_point)
    steps = [json.loads(line)["step"] for line in (tmp_path / "run" / "log.jsonl").read_text().splitlines()]
    assert steps == list(range(1, 13))
    assert not (tmp_path / "run" / "resume.pt").exists()

    assert pk.run_one(spec, biped, bsds, tmp_path / "run", "cpu")["reused"] is True
    with pytest.raises(RuntimeError):
        pk.run_one(dict(spec, lr=1e-3), biped, bsds, tmp_path / "run", "cpu")


def test_ema_update_math():
    model, ema = torch.nn.Linear(2, 1), torch.nn.Linear(2, 1)
    with torch.no_grad():
        model.weight.fill_(1.0), ema.weight.fill_(0.0)
    pt.ema_update(ema, model, 0.75)
    assert torch.allclose(ema.weight, torch.full_like(ema.weight, 0.25))


def test_step_decay_and_bsds_only_sources():
    assert pt.step_decay(0, 140) == 1.0 and pt.step_decay(80, 140) == 0.1 and pt.step_decay(120, 140) == 0.01
    assert pk.training_sources({"name": "a", "bsds_mix": 1.0}, ["b"], ["s"]) == ["s"]


def test_pidinet_recipe_trains(tmp_path):
    spec = dict(SPEC, name="audit", bsds_mix=1.0, tanimoto_weight=0.0, optimizer="adam_step", lr=5e-3,
                resume_every=0, steps=4, checkpoint_every=0)
    result = pk.run_one(spec, _pairs(0), _pairs(5), tmp_path / "a", "cpu")
    assert result["steps"] == 4 and np.isfinite(result["final_loss"])


def test_training_sources_drops_empty_sources():
    b, s, v = ["b"], ["s"], ["v"]
    assert pk.training_sources({"name": "x", "bsds_mix": 0.0}, b, s) == b
    assert pk.training_sources({"name": "x", "bsds_mix": 0.5, "voc_mix": 0.5}, b, s, v) == [(s, 0.5), (v, 0.5)]
    assert pk.training_sources({"name": "x", "bsds_mix": 0.5}, b, s) == [(b, 0.5), (s, 0.5)]
    mix = pk.training_sources({"name": "x", "bsds_mix": 1 / 3, "voc_mix": 1 / 6}, b, s, v)
    assert [m[0] for m in mix] == [b, s, v]


def test_focal_hybrid_halves_easy_pixels():
    import torch
    target = torch.zeros(1, 1, 4, 4); target[..., 0, 0] = 1
    valid = torch.ones_like(target, dtype=torch.bool)
    easy = torch.where(target > 0.5, 20.0, -20.0)  # confident and right: p_t ≈ 1
    plain = pt.weighted_bce(easy, target, valid)
    focal = pt.weighted_bce(easy, target, valid, focal=True)
    assert torch.isclose(focal, 0.5 * plain, rtol=1e-3)
    with pytest.raises(ValueError):
        pt.pidi_loss(easy, (), target, valid, loss_name="nope")


def test_one_annotator_picks_a_single_map():
    rng = np.random.default_rng(0)
    stack = np.zeros((3, 8, 8), np.uint8)
    for k in range(3):
        stack[k, k, :] = 1
    pair = pt.EdgePair("b", np.zeros((8, 8, 3), np.uint8), stack.max(0) > 0, annotators=stack)
    picked = pt.one_annotator(pair, rng)
    assert picked.truth.sum() == 8 and picked.valid is None and picked.soft is None


@pytest.mark.parametrize("extra,overrides", [
    ({"ema_decay": 0.999, "self_distill": 0.8}, {}),
    ({"loss": "focal_hybrid"}, {}),
    ({"random_annotator": True}, {}),
    ({}, {"dilation_from": 2}),
    ({}, {"color_stem": True}),
])
def test_screen_variants_train(tmp_path, extra, overrides):
    bsds = []
    for p in _pairs(5):
        stack = np.stack([p.truth, np.roll(p.truth, 1, axis=0)]).astype(np.uint8)
        bsds.append(pt.EdgePair(p.name, p.image_bgr, p.truth, annotators=stack))
    spec = dict(SPEC, name="s", overrides=overrides, resume_every=0, steps=4, checkpoint_every=0, **extra)
    result = pk.run_one(spec, _pairs(0), bsds, tmp_path / "s", "cpu")
    assert result["steps"] == 4 and np.isfinite(result["final_loss"])


def test_dilation_from_uses_plain_sides():
    from pidiedge.pidi_edge import build_pidi_edge, count_parameters
    full = build_pidi_edge("small", side_channels=12, crisp_head=False, color_stem=False)
    light = build_pidi_edge("small", side_channels=12, crisp_head=False, color_stem=False, dilation_from=2)
    assert count_parameters(light) < count_parameters(full)
    import torch
    assert light(torch.rand(1, 3, 40, 48)).shape == (1, 1, 40, 48)


def test_teacher_pack_roundtrip_and_training(tmp_path):
    import cv2
    from pidiedge import pidi_teacher as te
    pairs = _pairs(0)
    out = tmp_path / "te_out" / "biped"
    out.mkdir(parents=True)
    for p in pairs:
        cv2.imwrite(str(out / f"{p.name}.png"), (p.truth * 200).astype(np.uint8))
    report = te.pack({"biped": (pairs, out)}, tmp_path / "t.zip", {"stand_in": True})
    assert report["sets"]["biped"]["maps"] == 3
    taught = te.attach(pairs, tmp_path / "t.zip")
    assert taught[0].teacher.dtype == np.float16 and abs(float(taught[0].teacher.max()) - 200 / 255) < 1e-2
    for augment in ("rot90", "full"):
        _, targets, _ = pt.sample_batch(taught, 32, 2, np.random.default_rng(0), augment)
        assert targets.shape[1] == 2 and float(targets[:, 1].min()) >= 0
    spec = dict(SPEC, name="t", teacher_weight=0.4, resume_every=0, steps=4, checkpoint_every=0, bsds_mix=0.0)
    result = pk.run_one(spec, taught, taught, tmp_path / "run", "cpu")
    assert np.isfinite(result["final_loss"])


def test_teacher_pack_refuses_inverted_maps(tmp_path):
    import cv2
    from pidiedge import pidi_teacher as te
    pairs = _pairs(0)
    for p in pairs:
        cv2.imwrite(str(tmp_path / f"{p.name}.png"), np.full(p.truth.shape, 250, np.uint8))
    with pytest.raises(ValueError):
        te.pack({"biped": (pairs, tmp_path)}, tmp_path / "t.zip", {})


def test_label_lift_counts_faint_biped_edges():
    gray = np.zeros((8, 8), np.uint8)
    gray[2, :] = 255
    gray[5, :] = 60  # faint: below 128, above the lift threshold
    pair = pt.EdgePair("b", np.zeros((8, 8, 3), np.uint8), gray >= 128, gray=gray)
    assert pair.truth.sum() == 8 and pt.lifted(pair).truth.sum() == 16


@pytest.mark.parametrize("splits", [("test",), ("train", "test"), ("train", "train"), ()])
def test_training_never_reads_test_or_repeats_a_split(tmp_path, splits):
    with pytest.raises(ValueError, match="training splits"):
        pk.load_training_data(tmp_path, tmp_path, splits=splits)


def _e9_plan(kind):
    import argparse
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "experiments" / "neural_edge_pidi" / "manage.py"
    spec = importlib.util.spec_from_file_location("manage_e9", path)
    manage = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(manage)
    return manage._colab_plan(kind, argparse.Namespace(steps=10000, resume_every=250, max_hours=23.0))


def test_e9_plans_match_the_preregistration():
    a, b = _e9_plan("e9a"), _e9_plan("e9b")
    for plan in (a, b):
        assert plan["train_splits"] == ["train", "validation"]
        for run in plan["runs"]:
            assert run["steps"] == 40000 and run["checkpoint_every"] == 40000  # final checkpoint only
            assert run["overrides"]["crisp_head"] is False and "ema_decay" not in run
    names = [r["name"] for r in a["runs"]]
    assert names == ["e9_bsds_small_s0", "e9_bsds_nano_s0", "e9_bsds_base_s0", "e9_bsds_small_s1",
                     "e9_bsds_nano_s1", "e9_bsds_base_s1", "e9_bsds_small_s2", "e9_bsds_nano_s2"]
    assert all(r["bsds_mix"] == 2 / 3 and r["voc_mix"] == 1 / 3 and r["augment"] == "full" for r in a["runs"])
    biped = [r for r in b["runs"] if r["name"].startswith("e9_biped")]
    general = [r for r in b["runs"] if r["name"].startswith("e9_general")]
    assert len(biped) == 8 and [r["name"] for r in general] == ["e9_general_small_s0", "e9_general_nano_s0"]
    assert all(r["bsds_mix"] == 0.0 and "voc_mix" not in r and r["augment"] == "rot90" for r in biped)
    assert all(r["bsds_mix"] == 0.5 and r["augment"] == "rot90" for r in general)
    assert {r["seed"] for r in a["runs"] + b["runs"]} == {0, 1, 2}


@pytest.mark.parametrize("variant", ["nano", "small", "base"])
def test_e9_sizes_build_without_crisp_head(variant):
    from pidiedge.pidi_edge import build_pidi_edge

    overrides = _e9_plan("e9a")["runs"][["small", "nano", "base"].index(variant)]["overrides"]
    model = build_pidi_edge(variant, **overrides).eval()
    with torch.no_grad():
        outputs = model(torch.rand(1, 3, 64, 64))
    final = outputs[-1] if isinstance(outputs, (list, tuple)) else outputs
    assert final.shape[-2:] == (64, 64)
