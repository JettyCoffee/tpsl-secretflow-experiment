import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

SCORES = ("test_auc", "test_ap", "norm_auc", "spectral_auc", "sda_auc")


def method_key(record):
    return record["name"], record["epsilon"], record["sigma"]


def validate(document):
    config = document["config"]
    expected = Counter((name, seed, *method_key(method))
                       for name in config["datasets"] for seed in config["seeds"]
                       for method in config["methods"])
    observed = Counter((row["dataset"], row["seed"], *method_key(row)) for row in document["runs"])
    if config["expected_runs"] != sum(expected.values()) or expected != observed or max(expected.values()) != 1:
        raise ValueError("The run matrix is incomplete or contains duplicate cases")

    grouped = defaultdict(list)
    for row in document["runs"]:
        if not all(0 <= row[score] <= 1 for score in SCORES) or not math.isfinite(row["test_bce"]):
            raise ValueError(f"Invalid metrics: {row}")
        rows = document["datasets"][row["dataset"]]["train_rows"]
        if row["attack_rows"] != rows or row["attack_batches"] != math.ceil(rows / config["batch_size"]):
            raise ValueError(f"Attack trace is incomplete: {row}")
        if row["name"] == "plain" and row["sda_auc"] < 0.99:
            raise ValueError(f"Plain SL did not reproduce the SDA positive control: {row}")
        if abs(row["sda_auc"] - row["expected_sda_auc"]) > 0.05:
            raise ValueError(f"SDA AUC differs from the coefficient prediction by more than 0.05: {row}")
        grouped[(row["dataset"], *method_key(row))].append(row)
    return grouped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results_dir", type=Path)
    args = parser.parse_args()
    path = args.results_dir
    grouped = validate(json.loads((path / "runs.json").read_text(encoding="utf-8")))
    fields = ["dataset", "method", "epsilon", "sigma", "runs", "expected_sda_auc"]
    for score in SCORES:
        fields.extend([f"{score}_mean", f"{score}_sd"])
    with (path / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for (dataset, method, epsilon, sigma), runs in grouped.items():
            row = {"dataset": dataset, "method": method, "epsilon": epsilon, "sigma": sigma,
                   "runs": len(runs), "expected_sda_auc": round(runs[0]["expected_sda_auc"], 6)}
            for score in SCORES:
                values = [run[score] for run in runs]
                row[f"{score}_mean"] = round(mean(values), 6)
                row[f"{score}_sd"] = round(stdev(values), 6) if len(values) > 1 else None
            writer.writerow(row)
    print(f"Verified {sum(map(len, grouped.values()))} runs across {len(grouped)} conditions")


if __name__ == "__main__":
    main()
