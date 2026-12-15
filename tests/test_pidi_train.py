import numpy as np
import pytest
import torch

from pidiedge import pidi_train as pt
from pidiedge.pidi_edge import build_pidi_edge


def test_thresholds_match_v9_rule():
    assert len(pt.THRESHOLDS) == 39
    assert pt.THRESHOLDS[0] == 0.025 and pt.THRESHOLDS[-1] == 0.975


def test_weighted_bce_ignores_invalid_pixels():
    logits = torch.randn(2, 1, 8, 8)
    target = (torch.rand(2, 1, 8, 8) > 0.8).float()
    valid = torch.rand(2, 1, 8, 8) > 0.3
    base = pt.weighted_bce(logits, target, valid)
    changed = logits.clone()
    changed[~valid] = 50.0  # whatever happens on ignored pixels must not matter
    assert torch.allclose(base, pt.weighted_bce(changed, target, valid))


def test_weighted_bce_balances_rare_edges():
    target = torch.zeros(1, 1, 10, 10)
    target[..., 0, :] = 1.0  # 10 % edges
    valid = torch.ones_like(target, dtype=torch.bool)
    all_background = torch.full_like(target, -4.0)
    all_edge = torch.full_like(target, 4.0)
    plain = torch.nn.functional.binary_cross_entropy_with_logits
    # Unweighted BCE makes "no edges anywhere" 9× cheaper than "edges everywhere"…
    assert plain(all_edge, target) / plain(all_background, target) > 8
    # …RCF balancing makes both mistakes cost the same, up to lambda = 1.1.
    ratio = pt.weighted_bce(all_edge, target, valid) / pt.weighted_bce(all_background, target, valid)
    assert float(ratio) == pytest.approx(1.1, rel=0.02)


def test_tanimoto_is_zero_for_a_perfect_map_and_one_for_disjoint():
    target = torch.zeros(1, 1, 6, 6)
    target[..., 2, :] = 1.0
    valid = torch.ones_like(target, dtype=torch.bool)
    assert float(pt.tanimoto(target, target, valid)) == pytest.approx(0.0, abs=1e-5)
    assert float(pt.tanimoto(1.0 - target, target, valid)) == pytest.approx(1.0, abs=1e-5)


def test_warmup_cosine_shape():
    values = [pt.warmup_cosine(s, 10, 100) for s in range(100)]
    assert values[0] == pytest.approx(0.1) and values[9] == pytest.approx(1.0)
    assert values[10] == pytest.approx(1.0) and values[-1] < 0.01
    assert all(a >= b for a, b in zip(values[9:], values[10:]))


def _toy_pairs(count=3, size=48):
    rng = np.random.default_rng(0)
    pairs = []
    for i in range(count):
        image = np.full((size, size, 3), 40, np.uint8)
        image[:, size // 2:] = 200
        image = (image + rng.integers(0, 10, image.shape)).astype(np.uint8)
        truth = np.zeros((size, size), bool)
        truth[:, size // 2] = True
        pairs.append(pt.EdgePair(f"toy{i}", image, truth))
    return pairs


def test_sample_batch_shapes_and_alignment():
    pairs = _toy_pairs()
    images, targets, valid = pt.sample_batch(pairs, 32, 4, np.random.default_rng(1))
    assert images.shape == (4, 3, 32, 32) and targets.shape == (4, 1, 32, 32)
    assert valid.dtype == torch.bool and bool(valid.all())  # BIPED-style pairs: nothing ignored
    assert 0.0 <= float(images.min()) and float(images.max()) <= 1.0
    assert set(torch.unique(targets).tolist()) <= {0.0, 1.0}


def test_short_training_lowers_the_loss_and_predicts_full_size():
    pairs = _toy_pairs()
    model = build_pidi_edge("nano")
    history = pt.train(model, pairs, steps=30, crop=32, batch=4, lr=3e-3, seed=0)
    first = np.mean([r["loss"] for r in history[:5]])
    last = np.mean([r["loss"] for r in history[-5:]])
    assert last < first
    probability = pt.predict_probability(model, pairs[0].image_bgr[:45, :41])
    assert probability.shape == (45, 41) and np.isfinite(probability).all()


def test_evaluate_scores_a_perfect_prediction_as_one():
    pairs = _toy_pairs(2)
    perfect = [p.truth.astype(np.float32) for p in pairs]
    result = pt.evaluate(perfect, pairs, modes=("raw",))
    assert result["raw"]["selected"]["f1"] == pytest.approx(1.0)
    assert result["raw"]["ois_f1"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        pt.evaluate(perfect[:1], pairs)


def test_ignored_pixels_follow_the_crop_and_mixture_training_runs():
    pairs = _toy_pairs(2)
    valid = np.ones((48, 48), bool)
    valid[:, :8] = False
    ignored = [pt.EdgePair(p.name + "_bsds", p.image_bgr, p.truth, valid) for p in pairs]
    _, _, mask = pt.sample_batch(ignored, 48, 3, np.random.default_rng(2))
    assert int((~mask).sum()) == 3 * 48 * 8  # rotations/flips move the band, never resize it
    model = build_pidi_edge("nano")
    history = pt.train(model, [(pairs, 0.5), (ignored, 0.5)], steps=4, crop=32, batch=2, lr=1e-3)
    assert len(history) == 4 and all(np.isfinite(r["loss"]) for r in history)
    with pytest.raises(ValueError):
        pt.train(model, [(pairs, 0.0)], steps=1, crop=32, batch=2, lr=1e-3)


def test_real_bsds_pairs_load_with_ignored_pixels():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    manifest = root / "experiments/neural_edge_pidi/splits/bsds500/validation.jsonl"
    images = root / "datasets/bsds500"
    if not (images / "images").exists():
        pytest.skip("BSDS500 not downloaded locally")
    records = [json.loads(line) for line in manifest.read_text().splitlines()[:2]]
    pairs = pt.load_bsds_pairs(records, images, root / "datasets/bsds500_consensus")
    for pair, record in zip(pairs, records):
        assert pair.truth.shape == pair.valid.shape == pair.image_bgr.shape[:2]
        assert abs(1 - pair.valid.mean() - record["ignored_fraction"]) < 1e-3
    test_record = json.loads((manifest.parent / "test.jsonl").read_text().splitlines()[0])
    with pytest.raises(ValueError):
        pt.load_bsds_pairs([test_record], images, root / "datasets/bsds500_consensus")


class _ForcedRng:
    """Stands in for numpy's Generator and returns preset draws in order."""

    def __init__(self, values):
        self.values = list(values)

    def integers(self, low, high=None):
        return self.values.pop(0)

    def random(self):
        return self.values.pop(0)


def _textured_pair(size=96, soft=False):
    rng = np.random.default_rng(3)
    image = rng.integers(0, 255, (size, size + 20, 3)).astype(np.uint8)
    truth = np.zeros((size, size + 20), bool)
    truth[size // 2, :] = True
    truth[:, 30] = True
    consensus = None
    if soft:
        consensus = truth.astype(np.float32) * 0.8
        consensus[size // 2 + 2, :] = 0.1  # a doubtful line: ignored, neither edge nor background
    valid = None if consensus is None else (consensus >= 0.3 - 1 / 255) | (consensus <= 0.5 / 255)
    return pt.EdgePair("tex", image, truth, valid, soft=consensus)


@pytest.mark.parametrize("soft", [False, True])
def test_full_augmentation_without_transform_is_a_plain_crop(soft):
    pair = _textured_pair(soft=soft)
    # angle index 0, scale index 1 (= 1.0), no flip (0.9 ≥ 0.5), centre (40, 50)
    image, truth, valid = pt.augment_crop(pair, 32, _ForcedRng([0, 1, 0.9, 40, 50]))
    window = (slice(24, 56), slice(34, 66))
    assert (image == pair.image_bgr[window]).all()
    assert (truth == pair.truth[window]).all()
    expected = pair.valid[window] if pair.valid is not None else np.ones((32, 32), bool)
    assert (valid == expected).all()


def test_full_augmentation_keeps_lines_and_ignores_outside_pixels():
    pair = _textured_pair()
    rng = np.random.default_rng(0)
    for _ in range(40):
        image, truth, valid = pt.augment_crop(pair, 64, rng)
        assert image.shape == (64, 64, 3) and truth.shape == valid.shape == (64, 64)
        assert valid.mean() > 0.2  # the centre is always inside the image
    # Shrunk 2x and rotated 22.5°: the horizontal line still crosses the crop as edges.
    image, truth, valid = pt.augment_crop(pair, 48, _ForcedRng([1, 0, 0.9, 48, 60]))
    assert truth.sum() >= 20
    # A crop centred near the border sees pixels outside the image: they are ignored.
    image, truth, valid = pt.augment_crop(pair, 64, _ForcedRng([2, 0, 0.9, 0, 0]))
    assert not valid.all() and (image[~valid].size > 0)
    images, targets, mask = pt.sample_batch([pair], 64, 3, np.random.default_rng(1), augment="full")
    assert images.shape == (3, 3, 64, 64) and mask.dtype == torch.bool
    with pytest.raises(ValueError):
        pt.sample_batch([pair], 64, 1, np.random.default_rng(1), augment="nope")


def _train_kwargs(**extra):
    return dict(steps=8, crop=32, batch=2, lr=2e-3, seed=5, augment="full", **extra)


def test_resumed_training_matches_an_uninterrupted_run():
    pairs = [_textured_pair(), _textured_pair(soft=True)]
    sources = [([pairs[0]], 0.5), ([pairs[1]], 0.5)]
    straight = build_pidi_edge("nano")
    torch.manual_seed(0)
    init = {k: v.clone() for k, v in straight.state_dict().items()}
    reference = pt.train(straight, sources, **_train_kwargs())

    saved = {}

    def keep(state):
        import copy
        saved[state["step"]] = copy.deepcopy(state)

    first = build_pidi_edge("nano")
    first.load_state_dict(init)
    pt.train(first, sources, **_train_kwargs(resume_every=3, on_resume_state=keep, prefetch=True))
    assert sorted(saved) == [3, 6, 8]
    second = build_pidi_edge("nano")
    tail = pt.train(second, sources, **_train_kwargs(resume=saved[3], prefetch=True))
    assert [r["step"] for r in tail] == list(range(4, 9))
    assert [r["loss"] for r in tail] == pytest.approx([r["loss"] for r in reference[3:]], abs=1e-6)
    for key, value in straight.state_dict().items():
        assert torch.allclose(value, second.state_dict()[key], atol=1e-6), key
    with pytest.raises(ValueError):
        pt.train(build_pidi_edge("nano"), sources, **{**_train_kwargs(resume=saved[3]), "lr": 1e-3})


def test_augment_presets_draw_only_their_scales():
    pair = _textured_pair()
    for name, (angles, scales) in pt.AUGMENT_PRESETS.items():
        images, _, mask = pt.sample_batch([pair], 48, 4, np.random.default_rng(0), augment=name)
        assert images.shape == (4, 3, 48, 48)
    # rot16 never shrinks: with scale 1 and angle 0 it is a plain crop, as for "full".
    image, truth, valid = pt.augment_crop(pair, 32, _ForcedRng([0, 0, 0.9, 40, 50]), pt.FULL_ANGLES, (1.0,))
    assert (image == pair.image_bgr[24:56, 34:66]).all()
