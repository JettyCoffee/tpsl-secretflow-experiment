import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
SCORES = ("test_auc", "test_ap", "norm_auc", "spectral_auc", "sda_auc")
RUN_FIELDS = (
    "dataset", "seed", "name", "epsilon", "sigma", "delta", "test_auc", "test_ap",
    "test_bce", "norm_auc", "spectral_auc", "sda_auc", "sda_zero_separation",
    "attack_rows", "attack_batches", "expected_sda_auc", "train_and_attack_seconds",
)


def method_key(record):
    return record["name"], record["epsilon"], record["sigma"]


def validate(document):
    config = document["config"]
    expected = Counter((name, seed, *method_key(method))
                       for name in config["datasets"] for seed in config["seeds"]
                       for method in config["methods"])
    observed = Counter((row["dataset"], row["seed"], *method_key(row))
                       for row in document["runs"])
    if config["expected_runs"] != sum(expected.values()) or expected != observed:
        raise ValueError("The run matrix is incomplete or contains duplicate cases")
    if max(expected.values(), default=0) != 1:
        raise ValueError("The requested run matrix itself contains duplicate cases")

    grouped = defaultdict(list)
    for row in document["runs"]:
        if tuple(row) != RUN_FIELDS:
            raise ValueError(f"Unexpected run fields: {tuple(row)}")
        if not all(0 <= row[score] <= 1 for score in (*SCORES, "expected_sda_auc")):
            raise ValueError(f"Invalid metrics: {row}")
        if not math.isfinite(row["test_bce"]) or row["test_bce"] < 0:
            raise ValueError(f"Invalid metrics: {row}")
        if not math.isfinite(row["train_and_attack_seconds"]) or row["train_and_attack_seconds"] <= 0:
            raise ValueError(f"Invalid timing value: {row}")
        rows = document["datasets"][row["dataset"]]["train_rows"]
        expected_batches = math.ceil(rows / config["batch_size"])
        if row["attack_rows"] != rows or row["attack_batches"] != expected_batches:
            raise ValueError(f"Attack trace is incomplete: {row}")
        if row["sda_zero_separation"] < 0:
            raise ValueError(f"Invalid SDA tie count: {row}")
        if row["name"] == "plain" and row["sda_auc"] < 0.99:
            raise ValueError(f"Plain SL did not reproduce the SDA positive control: {row}")
        if abs(row["sda_auc"] - row["expected_sda_auc"]) > 0.05:
            raise ValueError(f"SDA AUC differs from the coefficient prediction by more than 0.05: {row}")
        expected_delta = 0 if row["epsilon"] is not None else None
        if row["delta"] != expected_delta:
            raise ValueError(f"Unexpected delta annotation: {row}")
        grouped[(row["dataset"], *method_key(row))].append(row)
    return grouped


def summary_rows(grouped):
    rows = []
    for (dataset, method, epsilon, sigma), runs in grouped.items():
        row = {"dataset": dataset, "method": method, "epsilon": epsilon, "sigma": sigma,
               "runs": len(runs), "expected_sda_auc": round(runs[0]["expected_sda_auc"], 6)}
        for score in SCORES:
            values = [run[score] for run in runs]
            row[f"{score}_mean"] = round(mean(values), 6)
            row[f"{score}_sd"] = round(stdev(values), 6) if len(values) > 1 else None
        rows.append(row)
    return rows


def csv_text(value):
    return "" if value is None else str(value)


def check_csv(path, expected_rows):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        observed = list(reader)
        fieldnames = reader.fieldnames
    expected = [{key: csv_text(value) for key, value in row.items()} for row in expected_rows]
    if fieldnames != list(expected_rows[0]) or observed != expected:
        raise ValueError(f"{path.name} does not match runs.json")


def write_summary(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check_data(document, data_dir):
    for name, metadata in document["datasets"].items():
        path = data_dir / f"{name}.csv.gz"
        if not path.is_file():
            raise ValueError(f"Missing archived dataset: {path}")
        if metadata["train_rows"] + metadata["test_rows"] != metadata["rows"]:
            raise ValueError(f"Inconsistent split size for {name}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != metadata["sha256"]:
            raise ValueError(f"Dataset checksum differs: {path}")


def main():
    parser = argparse.ArgumentParser(description="Validate archived TPSL runs and summaries")
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--rewrite-summary", action="store_true",
                        help="replace summary.csv with statistics recomputed from runs.json")
    args = parser.parse_args()

    path = args.results_dir
    document = json.loads((path / "runs.json").read_text(encoding="utf-8"))
    grouped = validate(document)
    check_data(document, args.data_dir)
    check_csv(path / "runs.csv", document["runs"])
    summaries = summary_rows(grouped)
    if args.rewrite_summary:
        write_summary(path / "summary.csv", summaries)
    else:
        check_csv(path / "summary.csv", summaries)
    print(f"Verified {len(document['runs'])} runs, {len(document['datasets'])} datasets "
          f"and {len(summaries)} summary rows")


if __name__ == "__main__":
    main()
