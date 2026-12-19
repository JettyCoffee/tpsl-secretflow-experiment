import argparse
import csv
import json
import logging
import math
import os
import platform
import tempfile
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import secretflow as sf
import torch
from secretflow.data.ndarray import FedNdarray, PartitionWay
from secretflow_fl.ml.nn import SLModel
from secretflow_fl.ml.nn.core.torch import TorchModel, optim_wrapper

from datasets import DATA_DIR, LABEL_COLUMNS, load_dataset, preprocess
from evaluation import FeaturePartyNormAttack, PaperAttacks, attack_metrics, utility_metrics
from mechanism import Method, expected_sda_auc
from models import ClippedSGD, FeatureModel, LabelModel

ROOT = Path(__file__).resolve().parent
MAX_GRAD_NORM = 0.5


def place(value):
    return value


def rebuild(worker, builder, seed, label_party):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    network = builder.build(worker.exec_device)
    if label_party:
        worker.model_fuse = network
    else:
        worker.model_base = network


def run_case(model, bob, alice, data, labels_for_scoring, method, seed, input_width, config):
    train_features, test_features, train_labels, test_labels = data
    optimizer = optim_wrapper(ClippedSGD, lr=config.lr, max_grad_norm=MAX_GRAD_NORM)
    base = TorchModel(model_fn=FeatureModel, input_width=input_width,
                      width=config.width, optim_fn=optimizer)
    fuse = TorchModel(model_fn=LabelModel, width=config.width, method=method,
                      noise_seed=seed + 100_003, optim_fn=optimizer)
    if model is None:
        model = SLModel(base_model_dict={bob: base}, device_y=alice, model_fuse=fuse,
                        random_seed=seed, backend="torch")
    for party, builder in ((bob, base), (alice, fuse)):
        model._workers[party].apply(rebuild, builder, seed, party == alice)
    norm = FeaturePartyNormAttack(attack_party=bob, label=labels_for_scoring)
    paper = PaperAttacks(bob)
    start = time.perf_counter()
    model.fit(train_features, train_labels, batch_size=config.batch_size, epochs=1,
              shuffle=False, verbose=0, callbacks=[norm, paper])
    attacks = sf.reveal(alice(attack_metrics)(
        train_labels, [score.to(alice) for score in norm.all_g_norm[0]], paper.batches,
        config.batch_size, norm.reverse_label,
    ))
    train_seconds = time.perf_counter() - start
    predictions = model.predict(test_features, batch_size=config.batch_size)
    utility = sf.reveal(alice(utility_metrics)(test_labels, predictions))
    record = {"seed": seed, **asdict(method), "delta": 0 if method.epsilon is not None else None,
              **utility, **attacks, "expected_sda_auc": expected_sda_auc(method),
              "train_and_attack_seconds": round(train_seconds, 3)}
    return model, record


def write_results(path, result):
    path.mkdir(parents=True, exist_ok=True)
    records = result["runs"]
    json_temp = path / "runs.json.tmp"
    json_temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    json_temp.replace(path / "runs.json")
    csv_temp = path / "runs.csv.tmp"
    with csv_temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    csv_temp.replace(path / "runs.csv")


def options():
    parser = argparse.ArgumentParser(description="One-pass TPSL experiments in SecretFlow")
    parser.add_argument("--datasets", nargs="+", choices=LABEL_COLUMNS, default=list(LABEL_COLUMNS))
    parser.add_argument("--methods", nargs="+", choices=("plain", "laplace", "discrete", "gaussian"),
                        default=["plain", "laplace", "discrete", "gaussian"])
    parser.add_argument("--epsilons", nargs="+", type=float, default=[0.1, 1.0, 10.0])
    parser.add_argument("--sigmas", nargs="+", type=float, default=[10.0, 1.25, 0.2])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--split-seed", type=int, default=2026)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.25)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.batch_size < 2 or args.width < 1 or args.lr <= 0 or not math.isfinite(args.lr):
        parser.error("batch size must be >= 2, width >= 1, learning rate finite and positive")
    if min(args.seeds + [args.split_seed]) < 0:
        parser.error("seeds must be nonnegative")
    if (args.out / "runs.json").exists() or (args.out / "runs.csv").exists():
        parser.error("choose a new --out directory; it already contains run files")
    return args


def main():
    args = options()
    methods = []
    for name in args.methods:
        if name in {"laplace", "discrete"}:
            methods.extend(Method(name, epsilon=epsilon) for epsilon in args.epsilons)
        elif name == "gaussian":
            methods.extend(Method(name, sigma=sigma) for sigma in args.sigmas)
        else:
            methods.append(Method(name))

    result = {
        "runtime": {"python": platform.python_version(), "platform": platform.platform(),
                    "mode": "SecretFlow SIMULATION",
                    **{package: version(package) for package in
                       ("secretflow", "ray", "torch", "numpy", "scikit-learn", "pandas")}},
        "config": {"epochs": 1, "split_seed": args.split_seed, "batch_size": args.batch_size,
                   "parameter_grad_norm_cap": MAX_GRAD_NORM,
                   "width": args.width, "lr": args.lr, "seeds": args.seeds,
                   "datasets": args.datasets, "methods": [asdict(method) for method in methods],
                   "expected_runs": len(args.datasets) * len(methods) * len(args.seeds)},
        "datasets": {}, "runs": [],
    }
    logging.getLogger().setLevel(logging.WARNING)
    torch.set_num_threads(1)
    try:
        sf.init(["alice", "bob"], address="local", num_cpus=4, omp_num_threads=1,
                log_to_driver=False, include_dashboard=False, logging_level="warning",
                _temp_dir=tempfile.mkdtemp(prefix="tpsl-", dir="/tmp"))
        alice, bob = sf.PYU("alice"), sf.PYU("bob")
        model = None
        for name in args.datasets:
            train_x, test_x, train_y, test_y, info = load_dataset(name, args.split_seed, args.data_dir)
            train_features, test_features, width = bob(preprocess, num_returns=3)(train_x, test_x)
            info["input_width"] = sf.reveal(width)
            result["datasets"][name] = info
            data = (FedNdarray({bob: train_features}, PartitionWay.VERTICAL),
                    FedNdarray({bob: test_features}, PartitionWay.VERTICAL),
                    alice(place)(train_y), alice(place)(test_y))
            for seed in args.seeds:
                for method in methods:
                    print(name, seed, method, flush=True)
                    model, metrics = run_case(model, bob, alice, data, train_y, method, seed,
                                              info["input_width"], args)
                    record = {"dataset": name, **metrics}
                    result["runs"].append(record)
                    write_results(args.out, result)
                    print(f"  test AUC {record['test_auc']:.4f} | Norm {record['norm_auc']:.4f} | "
                          f"Spectral {record['spectral_auc']:.4f} | SDA {record['sda_auc']:.4f} | "
                          f"{record['train_and_attack_seconds']:.2f}s", flush=True)
    finally:
        sf.shutdown()


if __name__ == "__main__":
    main()
