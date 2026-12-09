"""
Tool 1 — Dirty dataset generator.

Given the original dataset and the error-strategy JSON, builds every dirty
dataset used by the experiments and saves it to disk. Nothing is trained here.

For each run the clean data is split once into train/test (same rule as the
old Trainer: test_size=0.2, random_state=run, or the JSON "testset" if given).
The test set is saved once per run and stays clean; errors are injected only
in the training partition, level after level in pucktrick "extended" mode, so
the 40% dataset contains the corruption of the 20% one.

Output layout:

    <out>/manifest.json                     experiments, levels, seeds, file paths
    <out>/run_00/train.csv                  clean training set (baseline "standard")
    <out>/run_00/test.csv                   clean test set, shared by the whole run
    <out>/run_00/<errorType>/<feature>/p020.csv
    <out>/run_00/<errorType>/<feature>/p040.csv
    ...
    <out>/run_00/.complete                  written when the run is fully generated

Usage:
    python generate_dirty.py --config json/optdigit_sample.json
    python generate_dirty.py --config json/x.json --dataset datasetRoot/x.csv --out dirty/x --runs 20
"""
import argparse
import copy
import hashlib
import json
import os
import random
import re
import shutil
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from pucktrick.duplicated import duplicate
from pucktrick.labels import labels
from pucktrick.missing import missing
from pucktrick.noisy import noise
from pucktrick.outliers import outlier

sys.stdout.reconfigure(line_buffering=True)

MANIFEST_NAME = "manifest.json"
COMPLETE_MARKER = ".complete"
TEST_SIZE = 0.2

ERROR_FUNCTIONS = {
    "noise": noise,
    "noise-shift": noise,
    "missing": missing,
    "outlier": outlier,
    "label": labels,
    "duplicate": duplicate,
}


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def corruption_levels(step):
    """Levels step, 2*step, ... strictly below 1 (same grid as the old Trainer)."""
    if step is None or step <= 0 or step >= 1:
        raise ValueError(f"percentage must be in (0, 1), got {step}")
    levels = []
    k = 1
    while k * step < 1 - 1e-9:
        levels.append(round(k * step, 6))
        k += 1
    return levels


def level_filename(level):
    return f"p{round(level * 100):03d}.csv"


def safe_name(value):
    if isinstance(value, (list, tuple)):
        value = "+".join(str(v) for v in value)
    name = re.sub(r"[^\w.+-]", "_", str(value)).strip("_")
    return name or "none"


def experiment_feature(error_type, strategy, target_variable):
    """Value written in the 'feature' column of the results (as the old AnalyzeValues did)."""
    if error_type == "label":
        return target_variable
    return strategy.get("affected_features", target_variable)


def build_plan(config):
    """One entry per JSON experiment, in the same order as config['Experiments']."""
    target = config.get("targetVariable")
    plan = []
    used_dirs = set()
    for idx, doc in enumerate(config["Experiments"]):
        error_type = doc["Errortype"]
        if error_type == "standard":
            plan.append({"index": idx, "errorType": "standard"})
            continue
        if error_type not in ERROR_FUNCTIONS:
            raise ValueError(f"Experiment {idx}: unsupported Errortype '{error_type}'")
        strategy = doc["Strategy"]
        feature = experiment_feature(error_type, strategy, target)
        base_dir = f"{safe_name(error_type)}/{safe_name(feature)}"
        rel_dir, n = base_dir, 2
        while rel_dir in used_dirs:          # same error+feature with another strategy
            rel_dir = f"{base_dir}__{n}"
            n += 1
        used_dirs.add(rel_dir)
        plan.append({
            "index": idx,
            "errorType": error_type,
            "feature": feature,
            "dir": rel_dir,
            "strategy": strategy,
            "levels": [
                {"percentage": lv, "file": f"{rel_dir}/{level_filename(lv)}"}
                for lv in corruption_levels(strategy.get("percentage"))
            ],
        })
    return plan


def load_clean_data(dataset_path, target_variable):
    data = pd.read_csv(dataset_path, sep=",")
    data = data.dropna()
    if target_variable:
        data = data.dropna(subset=[target_variable])
    return data


def split_run(data, run, test_path):
    if test_path:
        train_df = data.copy()
        test_df = pd.read_csv(test_path, sep=",")
    else:
        train_df, test_df = train_test_split(data, test_size=TEST_SIZE, random_state=run)
    train_df.index = range(len(train_df))
    return train_df, test_df


def run_seed(base_seed, run, exp_index):
    return base_seed + run * 1000 + exp_index


def generate_run(run, data, plan, out_dir, test_path, base_seed):
    run_dir = os.path.join(out_dir, f"run_{run:02d}")
    if os.path.exists(run_dir):
        shutil.rmtree(run_dir)               # incomplete run from a previous attempt
    os.makedirs(run_dir)

    train_df, test_df = split_run(data, run, test_path)
    train_df.to_csv(os.path.join(run_dir, "train.csv"), index=False)
    test_df.to_csv(os.path.join(run_dir, "test.csv"), index=False)

    for exp in plan:
        if exp["errorType"] == "standard":
            continue
        seed = run_seed(base_seed, run, exp["index"])
        np.random.seed(seed)
        random.seed(seed)

        apply_error = ERROR_FUNCTIONS[exp["errorType"]]
        strategy = copy.deepcopy(exp["strategy"])
        strategy["mode"] = "extended"
        os.makedirs(os.path.join(run_dir, exp["dir"]), exist_ok=True)

        noisy_df = train_df.copy()
        for level in exp["levels"]:
            strategy["percentage"] = level["percentage"]
            _, noisy_df = apply_error(noisy_df, strategy, train_df)
            noisy_df.to_csv(os.path.join(run_dir, level["file"]), index=False)

        print(f"  run {run:02d}  {exp['dir']}  "
              f"{[lv['percentage'] for lv in exp['levels']]}  seed={seed}")

    with open(os.path.join(run_dir, COMPLETE_MARKER), "w") as f:
        f.write("ok\n")


def main():
    parser = argparse.ArgumentParser(description="Generate dirty datasets from an error-strategy JSON")
    parser.add_argument("--config", required=True, help="Error-strategy JSON file")
    parser.add_argument("--dataset", default=None,
                        help="Original dataset CSV (default: datasetRoot/<datasetName>)")
    parser.add_argument("--out", default=None, help="Output directory (default: dirty/<dataset stem>)")
    parser.add_argument("--runs", type=int, default=20, help="Number of runs / train-test splits (default: 20)")
    parser.add_argument("--seed", type=int, default=0, help="Base seed for error injection (default: 0)")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate runs that are already complete")
    args = parser.parse_args()

    with open(args.config) as f:
        config = json.load(f)

    dataset_name = config["datasetName"]
    dataset_path = args.dataset or os.path.join("datasetRoot", dataset_name)
    out_dir = args.out or os.path.join("dirty", os.path.splitext(dataset_name)[0])
    target = config.get("targetVariable") or None
    test_name = config.get("testset", "")
    test_path = os.path.join("datasetRoot", test_name) if test_name else ""

    plan = build_plan(config)
    manifest = {
        "datasetName": dataset_name,
        "sourceDataset": os.path.abspath(dataset_path),
        "sourceSha256": file_sha256(dataset_path),
        "config": os.path.abspath(args.config),
        "configSha256": file_sha256(args.config),
        "task": config.get("task"),
        "targetVariable": target,
        "testset": test_name,
        "testSize": None if test_path else TEST_SIZE,
        "nRuns": args.runs,
        "baseSeed": args.seed,
        "seedRule": "baseSeed + run*1000 + experimentIndex",
        "runs": [f"run_{r:02d}" for r in range(args.runs)],
        "experiments": plan,
    }

    os.makedirs(out_dir, exist_ok=True)
    manifest_path = os.path.join(out_dir, MANIFEST_NAME)
    if os.path.exists(manifest_path) and not args.overwrite:
        with open(manifest_path) as f:
            old = json.load(f)
        keys = ("sourceSha256", "configSha256", "baseSeed", "experiments")
        if any(old.get(k) != manifest.get(k) for k in keys):
            sys.exit(f"{out_dir} was generated from a different dataset/config/seed. "
                     f"Use --overwrite or another --out.")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    data = load_clean_data(dataset_path, target)
    print(f"Dataset {dataset_name}: {data.shape[0]} rows after dropna, "
          f"{sum(e['errorType'] != 'standard' for e in plan)} error experiments, {args.runs} runs")
    print(f"Output: {out_dir}")

    for run in range(args.runs):
        marker = os.path.join(out_dir, f"run_{run:02d}", COMPLETE_MARKER)
        if os.path.exists(marker) and not args.overwrite:
            print(f"run {run:02d} already complete, skipped")
            continue
        print(f"run {run:02d}")
        generate_run(run, data, plan, out_dir, test_path, args.seed)

    print("Done.")


if __name__ == "__main__":
    main()
