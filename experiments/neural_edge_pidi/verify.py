"""Recompute every reported number from the saved per-image counts and JSON records.

    python experiments/neural_edge_pidi/verify.py                  # recompute + write numbers.json
    python experiments/neural_edge_pidi/verify.py --check FILE.md  # every number in FILE has a source

What it checks (no dataset or GPU needed):

1. ``test/counts/*.npz`` match the hashes in ``test/counts.json``.
2. Every ODS / OIS / AP / threshold in ``test/results.json`` is recomputed from those counts.
3. Every claim (A1–A4, S1–S2) is recomputed with the same paired bootstrap (1,000
   resamples, seed 0) and must equal ``results.json`` exactly.
4. The validation-stage decisions (E1–E8, audit, R1, wave 1) are recomputed from
   ``records/<kind>/counts`` and must equal the saved ``scores.json`` / ``decision_*.json``.

Then it writes ``numbers.json``: one named entry per number (value + source) that the
paper, README or report may quote. ``--check`` scans a Markdown/LaTeX file and lists any
number that matches neither ``numbers.json`` nor ``external_numbers.json`` (values quoted
from other papers, with their citation).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from pidiedge import pidi_eval as pe  # noqa: E402

TEST = HERE / "test"
RECORDS = HERE / "records"
BASELINE = ("diag", "small_nocrisp/state_010000")  # every screening run is compared with this
VAL_SETS = ("bsds_val", "biped2_val", "uded_dev")
# README comparisons that are not "run vs the diag baseline": (name, baseline, candidate)
EXTRA_PAIRS = [
    ("e3_full_vs_30k", ("e3", "small_ema_30k/state_030000"), ("e3", "small_ema_30k_full/state_030000")),
    # Withdrawn as evidence: this port of PiDiNet's recipe was broken (mean BCE with Adam's coupled L2 at 1e-4
    # collapsed most weights to zero). It is still recomputed so that the saved record can be checked.
    ("audit_ours_vs_pidinet_recipe", ("audit", "audit_pidinet_recipe_40k/state_040000"),
     ("audit", "audit_ours_bsds_full_40k/state_040000")),
    ("r1_voc11_vs_audit", ("audit", "audit_ours_bsds_full_40k/state_040000"), ("r1", "r_bsds_voc11_40k/state_040000")),
    ("r1_voc21_vs_audit", ("audit", "audit_ours_bsds_full_40k/state_040000"), ("r1", "r_bsds_voc21_40k/state_040000")),
    ("r1_biped_vs_e3_60k", ("e3", "small_ema_60k/state_060000"), ("r1", "r_biped_40k/state_040000")),
]
TOL = 1e-9


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


class Numbers:
    def __init__(self) -> None:
        self.items: dict[str, dict] = {}

    def add(self, name: str, value, source: str) -> None:
        if value is None or isinstance(value, bool):
            return
        self.items[name] = {"value": float(value), "source": source}


def same(a: float, b: float, what: str, problems: list) -> None:
    if abs(float(a) - float(b)) > TOL:
        problems.append(f"{what}: recomputed {a!r} != saved {b!r}")


def summary_of(stacked: np.ndarray) -> dict:
    return pe.summarize([pe.ImageCounts(*image) for image in stacked])


# ------------------------------------------------------------------------- the tests
def check_test(numbers: Numbers, problems: list) -> None:
    results = load(TEST / "results.json")
    manifest = load(TEST / "counts.json")
    counts = {}
    for name, digest in manifest.items():
        path = TEST / "counts" / name
        if sha(path) != digest:
            problems.append(f"test/counts/{name}: hash differs from counts.json")
        counts[name.removesuffix(".npz")] = np.load(path)["seval"]
    src = "test/results.json"
    for key, sets in results["scores"].items():
        for set_name, saved in sets.items():
            got = summary_of(counts[f"{key}__{set_name}"])
            for metric in ("ods", "ois", "ap", "ods_threshold"):
                same(got[metric], saved[metric], f"{key}/{set_name}/{metric}", problems)
            for metric in ("ods", "ois", "ap", "ods_threshold", "ac"):
                numbers.add(f"test.{key}.{set_name}.{metric}", saved[metric], f"{src} scores.{key}.{set_name}")
    groups: dict[tuple, list] = {}
    for key, sets in results["scores"].items():
        if "_s" in key and key.rsplit("_s", 1)[1].isdigit():
            for set_name, saved in sets.items():
                groups.setdefault((key.rsplit("_s", 1)[0], set_name), []).append(saved)
    for (model, set_name), rows in groups.items():
        for metric in ("ods", "ois", "ap", "ac"):
            values = [r[metric] for r in rows]
            numbers.add(f"test.{model}.{set_name}.{metric}_mean", np.mean(values), f"mean over seeds, {src}")
            if len(values) > 1:
                numbers.add(f"test.{model}.{set_name}.{metric}_std", np.std(values, ddof=1), f"std (ddof=1), {src}")
                numbers.add(f"test.{model}.{set_name}.{metric}_min", min(values), src)
                numbers.add(f"test.{model}.{set_name}.{metric}_max", max(values), src)
    for group in ("claims", "secondary"):
        for claim, saved in results[group].items():
            keys = saved["seeds"]
            ours = [counts[f"{k}__{saved['set']}"] for k in keys]
            got = pe.multi_seed_bootstrap(ours, counts[f"{saved['rival']}__{saved['set']}"], saved["resamples"], seed=0)
            for field in ("delta", "mean_ods", "std_ods", "rival_ods"):
                same(got[field], saved[field], f"{claim}/{field}", problems)
            for i in range(2):
                same(got["ci95"][i], saved["ci95"][i], f"{claim}/ci95[{i}]", problems)
            if got["verdict"] != saved["verdict"]:
                problems.append(f"{claim}: verdict {got['verdict']} != {saved['verdict']}")
            where = f"{src} {group}.{claim}"
            numbers.add(f"{claim}.delta", saved["delta"], where)
            numbers.add(f"{claim}.ci_low", saved["ci95"][0], where)
            numbers.add(f"{claim}.ci_high", saved["ci95"][1], where)
            numbers.add(f"{claim}.mean", saved["mean_ods"], where)
            numbers.add(f"{claim}.std", saved["std_ods"], where)
            numbers.add(f"{claim}.rival", saved["rival_ods"], where)
            for i, value in enumerate(saved["seed_ods"]):
                numbers.add(f"{claim}.seed{i}", value, where)
    numbers.add("test.minutes", results["minutes"], src)
    numbers.add("test.resamples", results["resamples"], src)
    numbers.add("train.e9.steps", 40000, "plans/e9a.json, plans/e9b.json (steps of every run)")
    for set_name, n in results["sets"].items():
        numbers.add(f"test.{set_name}.images", n, src)

    latency = load(TEST / "latency.json")
    src = "test/latency.json"
    for model, row in latency["models"].items():
        numbers.add(f"latency.{model}.parameters", row["parameters"], src)
        numbers.add(f"latency.{model}.gmac", row["gmac_1280x720"], src)
        for threads in ("ms_1t", "ms_6t"):
            for stat in ("median", "q1", "q3"):
                numbers.add(f"latency.{model}.{threads}.{stat}", row[threads][stat], src)
    models = latency["models"]
    for ours, rival in (("pidi-edge-nano", "teed"), ("pidi-edge-small", "teed"), ("pidi-edge-base", "teed"),
                        ("pidi-edge-nano", "pidinet-tiny"), ("pidi-edge-small", "pidinet-small"),
                        ("pidi-edge-base", "pidinet")):
        name = f"ratio.{ours}_vs_{rival}"
        numbers.add(f"{name}.gmac", models[ours]["gmac_1280x720"] / models[rival]["gmac_1280x720"], f"{src} (ratio)")
        for threads in ("ms_1t", "ms_6t"):
            numbers.add(f"{name}.{threads}", models[ours][threads]["median"] / models[rival][threads]["median"],
                        f"{src} (ratio of medians)")
    weights = TEST / "weights.json"
    if weights.exists():
        for key, row in load(weights).items():
            numbers.add(f"weights.{key}.parameters_train", row["parameters_train"], "test/weights.json")
            numbers.add(f"weights.{key}.parameters_deploy", row["parameters_deploy"], "test/weights.json")


# ---------------------------------------------------------------- the validation stage
def _val_counts(kind: str, key: str, set_name: str):
    run, stem = key.split("/")
    path = RECORDS / kind / "counts" / f"{run}__{stem}__{set_name}.npz"
    return np.load(path)["seval"] if path.exists() else None


def check_val(numbers: Numbers, problems: list) -> None:
    if not RECORDS.exists():
        problems.append("records/ missing: validation-stage numbers not checked")
        return
    for kind_dir in sorted(p for p in RECORDS.iterdir() if (p / "scores.json").exists()):
        kind = kind_dir.name
        scores = load(kind_dir / "scores.json")
        for key, row in scores.items():
            for set_name in VAL_SETS:
                if set_name not in row:
                    continue
                stacked = _val_counts(kind, key, set_name)
                if stacked is not None:
                    got = summary_of(stacked)
                    for metric in ("ods", "ois", "ap"):
                        same(got[metric], row[set_name][metric], f"{kind}/{key}/{set_name}/{metric}", problems)
                for metric in ("ods", "ois", "ap", "ac"):
                    numbers.add(f"val.{kind}.{key}.{set_name}.{metric}", row[set_name].get(metric),
                                f"records/{kind}/scores.json")
        for decision in sorted(kind_dir.glob("decision*.json")):
            if decision.name == "decision_w1.json":  # several controls per candidate: see check_w1
                continue
            saved = load(decision)
            base = saved["baseline"].split("/train/")[1].split("/", 1)[0], saved["baseline"].split("::")[1]
            cand = saved["candidate"].split("/train/")[1].split("/", 1)[0], saved["candidate"].split("::")[1]
            for set_name, row in saved["sets"].items():
                a, b = _val_counts(*base, set_name), _val_counts(*cand, set_name)
                got = pe.paired_bootstrap(a, b, row["resamples"], seed=0)
                same(got["delta"], row["delta"], f"{decision.name}/{set_name}/delta", problems)
                for i in range(2):
                    same(got["ci95"][i], row["ci95"][i], f"{decision.name}/{set_name}/ci95[{i}]", problems)

    def compare(name: str, base: tuple, cand: tuple) -> None:
        for set_name in VAL_SETS:
            a, b = _val_counts(*base, set_name), _val_counts(*cand, set_name)
            if a is None or b is None:
                continue
            got = pe.paired_bootstrap(a, b, 1000, seed=0)
            where = f"paired bootstrap (1000, seed 0) of records/{cand[0]} {cand[1]} vs records/{base[0]} {base[1]}"
            numbers.add(f"cmp.{name}.{set_name}.delta", got["delta"], where)
            numbers.add(f"cmp.{name}.{set_name}.ci_low", got["ci95"][0], where)
            numbers.add(f"cmp.{name}.{set_name}.ci_high", got["ci95"][1], where)

    for kind in ("e1", "e1b", "e2", "e3", "audit", "s1", "s2"):
        if not (RECORDS / kind / "scores.json").exists():
            continue
        last: dict[str, str] = {}
        for key in load(RECORDS / kind / "scores.json"):
            run, stem = key.split("/")
            last[run] = max(last.get(run, stem), stem)
        for run, stem in sorted(last.items()):
            compare(f"{kind}.{run}_vs_diag", BASELINE, (kind, f"{run}/{stem}"))
    for name, base, cand in EXTRA_PAIRS:
        compare(name, base, cand)

    for path in sorted(RECORDS.glob("*/verification.json")):
        runs = load(path).get("runs", [])
        kind = path.parent.name
        for run in runs:
            if run.get("steps_per_second"):
                numbers.add(f"train.{kind}.{run['name']}.steps_per_second", run["steps_per_second"],
                            f"records/{kind}/verification.json")
        if kind in ("e9a", "e9b"):
            hours = sum(r["steps"] / r["steps_per_second"] for r in runs) / 3600
            numbers.add(f"train.{kind}.gpu_hours_est", hours, f"records/{kind}/verification.json (Σ steps / steps_per_second)")
    if all((RECORDS / k / "verification.json").exists() for k in ("e9a", "e9b")):
        total = sum(numbers.items[f"train.{k}.gpu_hours_est"]["value"] for k in ("e9a", "e9b"))
        numbers.add("train.e9.gpu_hours_est", total, "e9a + e9b estimates")

    bench = RECORDS / "bench"
    if bench.exists():
        for path in sorted(bench.rglob("*.json")):
            row = load(path)
            name = path.relative_to(bench).with_suffix("").as_posix().replace("/", ".")
            for metric in ("ods", "ois", "ap", "paper_ods", "parameters", "gmac_1280x720", "cpu_ms_1280x720"):
                if isinstance(row.get(metric), (int, float)):
                    numbers.add(f"bench.{name}.{metric}", row[metric], f"records/bench/{path.relative_to(bench).as_posix()}")
            for side in ("ours", "matlab", "difference"):
                if isinstance(row.get(side), dict):
                    for metric, value in row[side].items():
                        if isinstance(value, (int, float)):
                            numbers.add(f"bench.{name}.{side}.{metric}", value, f"records/bench/{path.name}")


# ------------------------------------------------------------------------------ wave 1
def check_w1(numbers: Numbers, problems: list) -> None:
    """Wave 1 (after the test, validation only): every interval against the mean of two retrained controls."""
    path = RECORDS / "w1" / "decision_w1.json"
    if not path.exists():
        problems.append("records/w1 missing: wave 1 not checked")
        return
    saved = load(path)
    where = "records/w1/decision_w1.json"

    def counts(run: str, set_name: str, kind: str = "w1"):
        return _val_counts(kind, f"{run}/state_040000", set_name)

    def compare(got: dict, row: dict, what: str) -> None:
        same(got["delta"], row["delta"], f"{what}/delta", problems)
        for i in range(2):
            same(got["ci95"][i], row["ci95"][i], f"{what}/ci95[{i}]", problems)
        numbers.add(f"{what}.delta", row["delta"], where)
        numbers.add(f"{what}.ci_low", row["ci95"][0], where)
        numbers.add(f"{what}.ci_high", row["ci95"][1], where)

    for run, verdict in saved["verdicts"].items():
        if verdict["rule"] == "check":
            same(pe.ods_of(counts(run, "bsds_val")), verdict["ods"], f"w1.{run}.ods", problems)
            numbers.add(f"w1.{run}.bsds_val.ods", verdict["ods"], where)
            if verdict["passes"] != (verdict["ods"] >= 0.745):
                problems.append(f"{run}: the verdict does not follow from the rule")
            continue
        family = "c_biped" if verdict["rule"] == "N" else "c_bsds"
        for set_name, row in verdict["sets"].items():
            controls = [counts(f"{family}_s{seed}", set_name) for seed in (0, 1)]
            compare(pe.control_bootstrap(controls, counts(run, set_name), row["resamples"]), row, f"w1.{run}.{set_name}")
        sets = verdict["sets"]
        if verdict["rule"] == "M":
            passes = sets["bsds_val"]["delta"] >= 0.003 and sets["bsds_val"]["ci95"][0] > 0
        else:
            passes = (sets["biped2_val"]["ci95"][0] > -0.005 and sets["uded_dev"]["delta"] >= -0.005
                      and saved["speed"]["slim_is_faster"])
        if verdict["passes"] != passes:
            problems.append(f"{run}: the verdict does not follow from the rule")
    for family, old, set_name in (("c_bsds", "r_bsds_voc21_40k", "bsds_val"), ("c_biped", "r_biped_40k", "biped2_val")):
        first = counts(f"{family}_s0", set_name)
        noise = saved["noise"][family]
        compare(pe.paired_bootstrap(first, counts(f"{family}_s1", set_name)), noise["seed_1_minus_seed_0"],
                f"w1.{family}.seed_1_minus_seed_0")
        compare(pe.paired_bootstrap(counts(old, set_name, "r1"), first), noise["kaggle_minus_colab"],
                f"w1.{family}.kaggle_minus_colab")
    for model, row in saved["speed"]["models"].items():
        for threads in ("ms_1t", "ms_6t"):
            numbers.add(f"w1.speed.{model}.{threads}", row[threads]["median"], where)
    numbers.add("w1.hours", load(RECORDS / "w1" / "verification.json")["total_hours"], "records/w1/verification.json")


# ------------------------------------------------------------------ local measurements
LOCAL = HERE / "local_measurements"
# (name, file, path inside the JSON): measurements without retraining quoted in CONCLUSIONS.md.
# Read from the saved JSON, not recomputed: their per-image counts are not in the repository.
LOCAL_NUMBERS = [
    ("local.uded_dev_x1.5", "exp1", ("small_biped__uded_dev__x1.5", "vs_full")),
    ("local.uded_dev_x0.75", "exp1", ("small_biped__uded_dev__x0.75", "vs_full")),
    ("local.drop_side1.bsds_val", "exp4_ods", ("small_bsds__bsds_val__drop1", "vs_full")),
    ("local.drop_side1.biped2_val", "exp4_ods", ("small_biped__biped2_val__drop1", "vs_full")),
    ("local.prune10.biped2_val", "exp4_ods", ("small_biped__biped2_val__prune10", "vs_full")),
    ("local.nms_oracle.bsds_val", "exp5", ("small_bsds__bsds_val__nms_oracle", "vs_base")),
    ("local.nms_oracle.biped2_val", "exp5", ("small_biped__biped2_val__nms_oracle", "vs_base")),
    ("local.int8_worst.uded_dev", "exp3_int8_ods", ("nano_diag__uded_dev__ort_int8_convonly_headsfp", "vs_torch_fp32")),
    ("local.bsds_val_other_matching", "exp5", ("small_bsds__bsds_val__nms_check", "ods")),
    ("local.ms6.nano_int8", "exp3_time", ("ms", "6", "pidi-nano/ort_int8_minmax", "median")),
    ("local.ms6.nano_fp32_same_session", "exp3_time", ("ms", "6", "pidi-nano/ort", "median")),
    ("local.ms6.nano_torch", "exp3_repeat", ("ms", "6", "pidi-nano/torch", "median")),
    ("local.ms6.nano_ort", "exp3_repeat", ("ms", "6", "pidi-nano/ort", "median")),
    ("local.ms6.teed_torch", "exp3_repeat", ("ms", "6", "teed/torch", "median")),
    ("local.ms6.teed_ort", "exp3_repeat", ("ms", "6", "teed/ort", "median")),
    ("local.ms6.teed_ort_depthtospace", "exp3_repeat", ("profile_ms", "teed/6t", "DepthToSpace")),
    ("local.ms6.slim_random_weights", "exp3_extra", ("ms", "6", "w32_64_96_96_s8_poolS1", "median")),
    ("local.ms6.small_random_weights", "exp3_extra", ("ms", "6", "small30_12", "median")),
]


def check_local(numbers: Numbers, problems: list) -> None:
    if not LOCAL.exists():
        return
    for name, file, keys in LOCAL_NUMBERS:
        value = load(LOCAL / f"{file}.json")
        for key in keys:
            value = value[key]
        source = f"local_measurements/{file}.json {'.'.join(keys)}"
        if isinstance(value, dict):
            numbers.add(f"{name}.delta", value["delta"], source)
            for side, bound in zip(("low", "high"), value["ci95"]):
                numbers.add(f"{name}.ci_{side}", bound, source)
        else:
            numbers.add(name, value, source)
    surround = {k: v["vs_base_all100"]["delta"] for k, v in load(LOCAL / "exp5.json").items() if "__surround_" in k}
    if len(surround) != 6 or max(surround.values()) >= 0:
        problems.append("surround inhibition: expected six settings, all below the baseline")
    numbers.add("local.surround_best.bsds_val.delta", max(surround.values()), "local_measurements/exp5.json, best of six")
    # wave 1: decision thresholds and the slim model's size (tests/test_pidi_wave1.py checks the size on the model)
    for name, value in (("w1.rule_m.min_delta", 0.003), ("w1.rule_n.margin", 0.005),
                        ("w1.port_wd0.min_ods", 0.745), ("w1.slim.parameters", 132_585)):
        numbers.add(name, value, "pre-registration, README.md section 'Ola 1'")


# ------------------------------------------------------------------------- provenance
def check_provenance(problems: list) -> None:
    """Public files, with the documented substitutions undone, must hash to the lab's committed
    bytes; the training modules must also equal the snapshot shipped in every training package."""
    path = ROOT / "PROVENANCE.json"
    if not path.exists():
        return  # running inside the lab
    record = load(path)
    trained = redacted = 0
    changed = []
    for dest, row in record["files"].items():
        if row.get("redacted"):  # the lab Kaggle user name was blanked: bytes cannot be mapped back
            redacted += 1
            continue
        data = (ROOT / dest).read_bytes()
        if row["substitutions"]:
            text = data.decode("utf-8")
            for old, new in reversed(row["substitutions"]):
                text = text.replace(new, old)
            data = text.encode("utf-8")
        if hashlib.sha256(data).hexdigest() != row["lab_sha256"]:
            problems.append(f"{dest}: differs from the lab file it was exported from")
        snapshot = row.get("training_snapshot_sha256")
        if snapshot is not None:
            if snapshot == row["lab_sha256"]:
                trained += 1
            elif row.get("changed_since_training"):
                changed.append(Path(dest).name)
            else:
                problems.append(f"{dest}: not the code that trained the E9 models")
    print(f"provenance: {len(record['files']) - redacted} files match the lab byte for byte ({redacted} with a "
          f"redacted line); {trained} modules equal the code that trained the E9 models")
    if changed:
        print(f"provenance: changed after E9 for wave 1: {', '.join(changed)}; the code that trained the released "
              f"models is at commit {record['training_code_public_commit']}")


# --------------------------------------------------------------------------- --check
NUMBER = re.compile(r"(?<![\w.,])([+\-−]?)(\d{1,3}(?:[.,]\d{3})+|\d+)(?:([.,])(\d+))?")


def parse(token_sign: str, integer: str, sep: str | None, decimals: str | None, locale: str):
    """→ (value, decimals) or None for numbers that are not data (small integers)."""
    sign = -1.0 if token_sign in ("-", "−") else 1.0
    thousands = "." if locale == "es" else ","
    decimal = "," if locale == "es" else "."
    if any(ch in integer for ch in ".,"):
        if thousands not in integer:
            return None
        whole = int(integer.replace(thousands, ""))
    else:
        whole = int(integer)
    if decimals is not None and sep == decimal:
        return sign * float(f"{whole}.{decimals}"), len(decimals)
    if decimals is not None:  # e.g. 2.10.0 version strings or the other locale's separator
        return None
    # bare integers (years, sizes, hash fragments) are not checked; 1.000-style ones are
    return (sign * whole, 0) if whole >= 1000 and any(ch in integer for ch in ".,") else None


def check_file(path: Path, numbers: dict, external: dict, locale: str) -> int:
    values = [v["value"] for v in numbers.values()] + [float(v) for v in external]
    unmatched = 0
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        for match in NUMBER.finditer(line):
            parsed = parse(*match.groups(), locale)
            if parsed is None:
                continue
            value, digits = parsed
            ok = any(abs(round(x, digits) - value) < 10 ** -(digits + 3) or
                     abs(round(abs(x), digits) - abs(value)) < 10 ** -(digits + 3) for x in values)
            if not ok:
                unmatched += 1
                print(f"{path.name}:{line_no}: {match.group(0).strip()}  (no source)")
    print(f"{path.name}: {unmatched} number(s) without a source")
    return unmatched


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", nargs="*", default=[], help="Markdown/LaTeX files whose numbers must have a source")
    parser.add_argument("--locale", choices=("es", "en"), default="es", help="decimal comma (es) or point (en)")
    parser.add_argument("--skip-recompute", action="store_true", help="only --check against the existing numbers.json")
    args = parser.parse_args()
    if not args.skip_recompute:
        numbers, problems = Numbers(), []
        check_provenance(problems)
        check_test(numbers, problems)
        check_val(numbers, problems)
        check_w1(numbers, problems)
        check_local(numbers, problems)
        (HERE / "numbers.json").write_text(json.dumps(numbers.items, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
                                           encoding="utf-8")
        print(f"numbers.json: {len(numbers.items)} named numbers")
        if problems:
            print("MISMATCHES:")
            print("\n".join(f"  {p}" for p in problems))
            return 1
        print("all saved results recomputed exactly from the counts")
    numbers = load(HERE / "numbers.json")
    external_path = HERE / "external_numbers.json"
    external = {float(k): v for k, v in load(external_path).items()} if external_path.exists() else {}
    bad = sum(check_file(Path(f), numbers, external, args.locale) for f in args.check)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
