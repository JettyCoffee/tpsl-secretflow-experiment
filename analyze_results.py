"""Check the course archive and compare defenses with matched plain runs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

from validate_results import SCORES, method_key, summary_rows, validate

ROOT = Path(__file__).resolve().parent
SPLITS = range(2026, 2032)
METRICS = (*SCORES, "test_bce")


def paired_rows(grouped, split_seed, series):
    """Compute deltas within seeds before aggregating, even if runs are shuffled."""
    for (dataset, method, eps, sigma), runs in grouped.items():
        if method == "plain":
            continue
        plain = {r["seed"]: r for r in grouped.get((dataset, "plain", None, None), [])}
        if not plain or set(plain) != {r["seed"] for r in runs}:
            raise ValueError(f"Missing matched plain runs for {dataset}")
        pairs = [(r, plain[r["seed"]]) for r in runs]
        row = dict(series=series, split_seed=split_seed, dataset=dataset, method=method,
                   epsilon=eps, sigma=sigma, pairs=len(pairs))
        for key in METRICS:
            differences = [a[key] - b[key] for a, b in pairs]
            row[key + "_plain"] = round(mean(b[key] for a, b in pairs), 6)
            row[key + "_defended"] = round(mean(a[key] for a, b in pairs), 6)
            row[key + "_delta"] = round(mean(differences), 6)
            row[key + "_delta_sd"] = round(stdev(differences), 6) if len(pairs) > 1 else None
        row["norm_closer_to_chance"] = sum(abs(a["norm_auc"] - .5) < abs(b["norm_auc"] - .5)
                                           for a, b in pairs)
        yield row


def check_csv(path, rows):
    # Read as fields, so LF and CRLF are equivalent across Git configurations.
    with path.open(encoding="utf-8", newline="") as source:
        observed = list(csv.reader(source))
    expected = [list(rows[0])] + [
        ["" if r[k] is None else str(r[k]) for k in rows[0]] for r in rows
    ]
    if observed != expected:
        raise ValueError(f"{path} disagrees with the archived runs")


def check_inputs(doc, data_dir):
    for name in doc["config"]["datasets"]:
        info = doc["datasets"][name]
        source = data_dir / (name + ".csv.gz")
        if hashlib.sha256(source.read_bytes()).hexdigest() != info["sha256"]:
            raise ValueError(f"Data fingerprint mismatch for {name}")
        if info["train_rows"] + info["test_rows"] != info["rows"]:
            raise ValueError(f"Inconsistent split size for {name}")


def analyze(results, data_dir):
    original = json.loads((results / "runs.json").read_text(encoding="utf-8"))
    grouped = validate(original)
    check_inputs(original, data_dir)
    check_csv(results / "runs.csv", original["runs"])
    check_csv(results / "summary.csv", list(summary_rows(grouped)))
    config = original["config"]
    rows = list(paired_rows(grouped, config["split_seed"], "main"))
    cases = {("plain", None, None), ("laplace", 1, None), ("laplace", .1, None)}
    expected = {**config, "datasets": ["bank_marketing"], "expected_runs": 9,
                "methods": [x for x in config["methods"] if method_key(x) in cases]}
    baseline = {(r["seed"], method_key(r)): r for r in original["runs"]
                if r["dataset"] == "bank_marketing" and method_key(r) in cases}
    if len(original["runs"]) != 90 or len(baseline) != 9 or config["split_seed"] != 2026:
        raise ValueError("Expected the original 90-run course experiment")
    for split in SPLITS:
        doc = json.loads((results / "robustness" / f"{split}.json").read_text(encoding="utf-8"))
        if doc["config"] != {**expected, "split_seed": split}:
            raise ValueError(f"Unexpected robustness configuration for split {split}")
        check_inputs(doc, data_dir)
        groups = validate(doc)
        if split == config["split_seed"]:
            for r in doc["runs"]:
                old = baseline[r["seed"], method_key(r)]
                for k in METRICS:
                    if abs(r[k] - old[k]) > 1e-6:
                        raise ValueError(f"Replication differs on {k}, seed {r['seed']}, {method_key(r)}")
        rows.extend(paired_rows(groups, split, "robustness"))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate only results/comparisons.csv")
    args = parser.parse_args()
    results = ROOT / "results"
    rows = analyze(results, ROOT / "data")
    path = results / "comparisons.csv"
    if args.write:
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    check_csv(path, rows)
    print("Verified 90 main runs and 54 robustness runs (including 9 repeats).")
    for eps in (1, .1):
        cases = [r for r in rows if r["series"] == "robustness" and r["epsilon"] == eps]
        for k in ("test_auc_delta", "test_bce_delta", "norm_auc_defended", "sda_auc_defended"):
            values = [r[k] for r in cases]
            print(f"epsilon={eps} {k}: {min(values):+.4f} to {max(values):+.4f}")


if __name__ == "__main__":
    main()
