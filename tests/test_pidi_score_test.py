"""E9 test protocol: the evaluation sets, the claims and the once-only lock (no test image is read)."""
import importlib.util
from pathlib import Path

import pytest

MANAGE = Path(__file__).resolve().parents[1] / "experiments" / "neural_edge_pidi" / "manage.py"


@pytest.fixture(scope="module")
def manage():
    spec = importlib.util.spec_from_file_location("manage_score_test", MANAGE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_test_sets_are_the_preregistered_ones(manage):
    sizes = {name: len(manage._test_items(name)) for name in (*manage.TEST_SETS["test"], *manage.TEST_SETS["rehearsal"])}
    assert sizes["bsds_test"] == 200 and sizes["biped2_test"] == 50 and sizes["uded29"] == 29
    assert sizes["uded_dev"] == 25
    uded = {item["id"] for item in manage._test_items("uded29")}
    assert "30-167062" not in uded  # BSDS val: training data in E9
    assert {"03-35028", "10-196062", "22-335094", "13-BIPED-1C"} <= uded
    ids = [item["id"] for name in manage.TEST_SETS["test"] for item in manage._test_items(name)]
    assert len(ids) == len(set(ids))


def test_claims_match_the_readme(manage):
    assert manage.CLAIMS == {
        "A1": ("bsds", "nano", "pidinet-tiny", "bsds_test"),
        "A2": ("bsds", "small", "pidinet-small", "bsds_test"),
        "A3": ("bsds", "base", "pidinet", "bsds_test"),
        "A4": ("biped", "nano", "teed", "biped2_test"),
    }
    assert set(manage.REHEARSAL_SET) == set(manage.TEST_SETS["test"])
    assert not set(manage.REHEARSAL_SET.values()) & set(manage.TEST_SETS["test"])


def test_the_tests_open_only_once(manage, tmp_path):
    lock = tmp_path / "test" / "OPENED.json"
    with pytest.raises(SystemExit, match="never opened"):
        manage._open_lock(lock, "abc", resume=True)
    opened = manage._open_lock(lock, "abc", resume=False)
    assert lock.exists() and opened["commit"] == "abc"
    with pytest.raises(SystemExit, match="already opened"):
        manage._open_lock(lock, "abc", resume=False)
    with pytest.raises(SystemExit, match="code changed"):
        manage._open_lock(lock, "def", resume=True)
    assert manage._open_lock(lock, "abc", resume=True)["opened_at"] == opened["opened_at"]


def test_rehearsal_checkpoint_parsing(manage):
    ours = manage._parse_ours(["bsds/small=a.pt,b.pt", "biped/nano=c.pt"])
    assert ours[("bsds", "small")] == [(0, Path("a.pt")), (1, Path("b.pt"))]
    assert ours[("biped", "nano")] == [(0, Path("c.pt"))]


def test_teed_test_pipeline_matches_its_repository(manage):
    import numpy as np
    import torch

    seen = []

    def fake(tensor):  # records the network input; output = mean channel as a fused logit
        seen.append(tuple(tensor.shape[-2:]))
        return [tensor.mean(1, keepdim=True)]

    rng = np.random.default_rng(0)
    bsds = rng.integers(0, 256, (321, 481, 3), dtype=np.uint8)
    out = manage._teed_test_map(fake, bsds, manage.TEED_MEANS["bsds"])
    assert seen[-1] == (488, 728)  # ×1.5 → 482×722, then up to multiples of 8
    assert out.shape == (321, 481) and out.dtype == np.uint8 and out.max() >= 254
    biped = rng.integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    assert manage._teed_test_map(fake, biped, manage.TEED_MEANS["biped2"]).shape == (720, 1280)
    assert seen[-1] == (720, 1280)  # BIPEDv2 goes through unchanged
