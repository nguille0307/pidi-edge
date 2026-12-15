from pathlib import Path

import cv2
import numpy as np
import pytest

from pidiedge import pidi_data as pd

ROOT = Path(__file__).resolve().parents[1]
UNION_CHECKPOINT = ROOT / (
    "runs/neural_edge_v9_res512/combined/output_20261110T015017Z/artifacts/"
    "neural_edge_v9_combined_512/training/diagnostic_state.pt"
)


def _save_truth(path: Path, boundaries: np.ndarray) -> None:
    from scipy.io import savemat

    cells = np.empty((1, len(boundaries)), dtype=object)
    for k, plane in enumerate(boundaries):
        cells[0, k] = {"Segmentation": np.ones_like(plane, dtype=np.uint16), "Boundaries": plane}
    path.parent.mkdir(parents=True, exist_ok=True)
    savemat(str(path), {"groundTruth": cells})


def test_consensus_and_rcf_target():
    boundaries = np.zeros((5, 2, 3), np.uint8)
    boundaries[:1, 0, 0] = 1   # 1/5 = 0.2 → ignored
    boundaries[:2, 0, 1] = 1   # 2/5 = 0.4 → edge
    boundaries[:, 0, 2] = 1    # 5/5 → edge
    consensus = pd.consensus_map(boundaries)
    target, weight = pd.training_target(consensus, eta=0.3)
    assert consensus[0].tolist() == pytest.approx([0.2, 0.4, 1.0])
    assert target[0].tolist() == [0, 1, 1] and weight[0].tolist() == [0, 1, 1]
    assert target[1].tolist() == [0, 0, 0] and weight[1].tolist() == [1, 1, 1]


@pytest.mark.parametrize("annotators", range(4, 11))
def test_png_quantisation_never_changes_the_target(annotators):
    votes = np.arange(annotators + 1, dtype=np.float32) / annotators
    stored = pd.decode_unit(pd.encode_unit(votes))
    for a, b in zip(pd.training_target(votes), pd.training_target(stored)):
        np.testing.assert_array_equal(a, b)


def test_read_bsds_boundaries_roundtrip(tmp_path):
    planes = (np.random.default_rng(0).random((4, 6, 7)) > 0.8).astype(np.uint8)
    _save_truth(tmp_path / "x.mat", planes)
    np.testing.assert_array_equal(pd.read_bsds_boundaries(tmp_path / "x.mat"), planes)


def _fake_bsds(root: Path, duplicate_test: bool = False) -> None:
    rng = np.random.default_rng(1)
    for folder in ("train", "val", "test"):
        image = rng.integers(0, 255, (12, 16, 3), dtype=np.uint8)
        (root / "images" / folder).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(root / "images" / folder / f"{len(folder)}.jpg"), image)
        _save_truth(root / "ground_truth" / folder / f"{len(folder)}.mat",
                    (rng.random((5, 12, 16)) > 0.7).astype(np.uint8))
    if duplicate_test:
        (root / "images" / "test" / "4.jpg").write_bytes((root / "images" / "train" / "5.jpg").read_bytes())


def test_build_manifests_hashes_and_never_decodes_test(tmp_path):
    _fake_bsds(tmp_path / "bsds")
    manifests = pd.build_bsds_manifests(tmp_path / "bsds", tmp_path / "labels")
    assert {k: len(v) for k, v in manifests.items()} == {"train": 1, "validation": 1, "test": 1}
    train = manifests["train"][0]
    assert train["annotators"] == 5 and train["source_relpath"] == "images/train/5.jpg"
    assert (tmp_path / "labels" / train["consensus_relpath"]).exists()
    assert pd.sha256_file(tmp_path / "labels" / train["consensus_relpath"]) == train["consensus_sha256"]
    test = manifests["test"][0]
    assert test["test_decoded"] is False and "consensus_relpath" not in test
    assert not (tmp_path / "labels" / "test").exists()
    assert pd.split_audit(manifests)["exact_disjoint"] is True


def test_split_audit_catches_leakage(tmp_path):
    _fake_bsds(tmp_path / "bsds", duplicate_test=True)
    manifests = pd.build_bsds_manifests(tmp_path / "bsds", tmp_path / "labels")
    with pytest.raises(ValueError, match="leakage"):
        pd.split_audit(manifests)


def test_select_by_hash_is_deterministic_and_order_free():
    names = [f"Flickr2K/{i:06d}.png" for i in range(1, 101)]
    first = pd.select_by_hash(names, 10)
    assert first == pd.select_by_hash(list(reversed(names)), 10)
    assert len(first) == 10 and first == sorted(first)
    assert pd.select_by_hash(names, 10, salt="other") != first


def test_resize_long_side_never_upscales():
    big = np.zeros((1000, 2000, 3), np.uint8)
    small = np.zeros((300, 400, 3), np.uint8)
    assert pd.resize_long_side(big).shape == (640, 1280, 3)
    assert pd.resize_long_side(small) is small


@pytest.mark.parametrize("length", [100, 512, 513, 853, 1280])
def test_tiles_cover_every_pixel(length):
    covered = np.zeros(max(length, pd.TEACHER_TILE), bool)
    for start in pd.tile_starts(length):
        covered[start:start + pd.TEACHER_TILE] = True
    assert covered[:length].all()


def test_distillation_gate():
    rows = [{"coverage_at_0_85": c} for c in (0.05, 0.10, 0.15, 0.40)]
    kept, report = pd.gate_distillation(rows)
    assert len(kept) == 3 and report["track_accepted"] is True
    _, report = pd.gate_distillation([{"coverage_at_0_85": 0.5}] * 3 + [{"coverage_at_0_85": 0.01}])
    assert report["track_accepted"] is False


def test_teacher_refuses_other_checkpoints(tmp_path):
    fake = tmp_path / "fake.pt"
    fake.write_bytes(b"not union")
    with pytest.raises(ValueError, match="not Union"):
        pd.load_union_teacher(fake)


@pytest.mark.skipif(not UNION_CHECKPOINT.exists(), reason="Union checkpoint not recovered locally")
def test_union_teacher_on_a_small_image():
    model = pd.load_union_teacher(UNION_CHECKPOINT)
    image = np.zeros((200, 300, 3), np.uint8)
    image[:, 150:] = (40, 200, 90)
    probability = pd.teacher_probability(model, image)
    assert probability.shape == (200, 300)
    assert 0.0 <= probability.min() and probability.max() <= 1.0
    assert probability[:, 145:155].mean() > probability[:, :100].mean() + 0.3
