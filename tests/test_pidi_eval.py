import numpy as np
import pytest

from pidiedge import pidi_eval as pe


def _line_map(h=60, w=80, col=40):
    truth = np.zeros((h, w), bool)
    truth[5:55, col] = True
    return truth


def test_conv_tri_preserves_constants_and_mass():
    flat = np.full((20, 30), 0.7, np.float32)
    for radius in (1, 4):
        assert np.allclose(pe.conv_tri(flat, radius), 0.7, atol=1e-6)
    spike = np.zeros((21, 21), np.float32)
    spike[10, 10] = 1
    assert pe.conv_tri(spike, 4).sum() == pytest.approx(1.0, abs=1e-5)


def test_correspond_pixels_is_one_to_one_within_the_radius():
    truth = _line_map()
    radius = pe.MAX_DIST * np.hypot(*truth.shape)  # 0.75 px here
    shifted = np.roll(truth, 1, axis=1)  # 1 px away: beyond 0.75 px
    match_p, match_t = pe.correspond_pixels(shifted, truth)
    assert radius < 1 and not match_p.any()
    match_p, match_t = pe.correspond_pixels(shifted, truth, max_dist=2 / np.hypot(*truth.shape))
    assert match_p.sum() == truth.sum() == match_t.sum()
    thick = truth | shifted | np.roll(truth, -1, axis=1)  # 3 px wide prediction
    match_p, match_t = pe.correspond_pixels(thick, truth, max_dist=2 / np.hypot(*truth.shape))
    assert match_t.sum() == truth.sum() and match_p.sum() == truth.sum()  # 2/3 of thick pixels stay unmatched


def test_perfect_prediction_scores_one_and_thick_prediction_loses_precision():
    truth = _line_map(200, 200, 100)
    perfect = truth.astype(np.float32)
    s = pe.summarize([pe.evaluate_image(perfect, [truth], count=9)])
    assert s["ods"] == pytest.approx(1.0) and s["ois"] == pytest.approx(1.0)
    thick = np.zeros_like(perfect)
    thick[5:195, 97:104] = 1.0  # 7 px band, no thinning → one-to-one keeps 1/7
    counts = pe.evaluate_image(thick, [truth], count=9, apply_thin=False)
    assert pe.summarize([counts])["ods"] < 0.35


def test_edges_nms_thins_a_blurred_ridge_to_its_centre():
    x = np.arange(80)
    ridge = np.exp(-((x - 40) ** 2) / 18.0)[None, :].repeat(60, 0).astype(np.float32)
    nms = pe.edges_nms(ridge)
    rows = nms[15:45]
    assert (rows > 0.1).sum(axis=1).max() <= 2
    assert set(np.argmax(rows, axis=1)) <= {39, 40, 41}
    assert nms[:, :3].max() < 0.5 * nms.max()  # border suppression (s = 5)


def test_multiple_annotators_accumulate_recall_and_share_precision():
    a = _line_map(200, 200, 100)
    b = _line_map(200, 200, 150)
    prediction = a.astype(np.float32)
    s = pe.summarize([pe.evaluate_image(prediction, [a, b], count=5)])
    assert s["ods_precision"] == pytest.approx(1.0)
    assert s["ods_recall"] == pytest.approx(0.5, abs=0.02)


def test_paired_bootstrap_detects_a_real_gain_and_not_noise():
    from pidiedge import pidi_eval as pe

    rng = np.random.default_rng(0)
    images, k = 40, pe.N_THRESHOLDS
    sum_r = np.full((images, k), 1000)
    sum_p = np.linspace(2000, 200, k)[None].repeat(images, 0).astype(int)

    def stacked(quality):
        cnt_r = (sum_r * np.linspace(0.95, 0.3, k)[None] * quality).astype(int)
        cnt_p = (sum_p * np.linspace(0.4, 0.97, k)[None] * quality).astype(int)
        return np.stack([cnt_r, sum_r, cnt_p, sum_p], axis=1)

    base = stacked(rng.uniform(0.9, 1.0, (images, 1)))
    better = stacked(np.clip(base[:, 0, :1] / (sum_r[:, :1] * 0.95) + 0.02, 0, 1))
    same = pe.paired_bootstrap(base, base, resamples=200)
    assert same["delta"] == 0 and same["ci95"] == [0.0, 0.0]
    gain = pe.paired_bootstrap(base, better, resamples=200)
    assert gain["delta"] > 0.003 and gain["ci95"][0] > 0
    assert pe.ods_of(base) == pytest.approx(gain["ods_a"])


def test_crispness_prefers_thin_ridges():
    from pidiedge import pidi_eval as pe

    # A slanted ridge (MATLAB's NMS cannot orient perfectly axis-aligned flat ridges).
    y, x = np.mgrid[0:48, 0:48].astype(np.float32)
    distance = np.abs(y - 0.6 * x - 10) / np.sqrt(1 + 0.6**2)
    thin_map = np.exp(-distance**2 / (2 * 0.5**2)).astype(np.float32)
    thick = np.exp(-distance**2 / (2 * 3.0**2)).astype(np.float32)
    assert pe.crispness(thin_map, pe.edges_nms(thin_map)) > 2 * pe.crispness(thick, pe.edges_nms(thick))
    assert pe.crispness(np.zeros((5, 5)), np.zeros((5, 5))) == 1.0


def _stacked_family(seed=0, images=40):
    from pidiedge import pidi_eval as pe

    rng = np.random.default_rng(seed)
    k = pe.N_THRESHOLDS
    sum_r = np.full((images, k), 1000)
    sum_p = np.linspace(2000, 200, k)[None].repeat(images, 0).astype(int)

    def stacked(quality):
        cnt_r = (sum_r * np.linspace(0.95, 0.3, k)[None] * quality).astype(int)
        cnt_p = (sum_p * np.linspace(0.4, 0.97, k)[None] * quality).astype(int)
        return np.stack([cnt_r, sum_r, cnt_p, sum_p], axis=1)

    base = rng.uniform(0.85, 0.95, (images, 1))
    return stacked, base


def test_multi_seed_bootstrap_gives_the_preregistered_verdicts():
    from pidiedge import pidi_eval as pe

    stacked, base = _stacked_family()
    rival = stacked(base)
    tie = pe.multi_seed_bootstrap([rival, rival, rival], rival, resamples=200)
    assert tie["delta"] == 0 and tie["verdict"] == "empate" and tie["std_ods"] == 0
    better = pe.multi_seed_bootstrap([stacked(base + 0.04), stacked(base + 0.05)], rival, resamples=200)
    assert better["verdict"] == "supera" and better["ci95"][0] > 0 and len(better["seed_ods"]) == 2
    assert better["delta"] == pytest.approx(better["mean_ods"] - better["rival_ods"])
    worse = pe.multi_seed_bootstrap([stacked(base - 0.05)], rival, resamples=200)
    assert worse["verdict"] == "pierde" and worse["ci95"][1] < 0
    with pytest.raises(ValueError):
        pe.multi_seed_bootstrap([rival[:10]], rival)
    with pytest.raises(ValueError):
        pe.multi_seed_bootstrap([], rival)


def test_verdict_wording_follows_the_interval():
    from pidiedge import pidi_eval as pe

    assert pe.verdict(0.001, 0.01) == "supera"
    assert pe.verdict(-0.01, -0.001) == "pierde"
    assert pe.verdict(-0.01, 0.01) == pe.verdict(0.0, 0.01) == "empate"
