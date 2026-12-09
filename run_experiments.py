"""
Tool 2 — Experiment runner.

Reads the directory produced by generate_dirty.py and the same error-strategy
JSON, trains the models on every saved dataset (clean baseline + each dirty
level) and evaluates them on the run's clean test set. No error is injected here.

The output CSV has the same columns as the old Trainer output
(experiments/experiments_<datasetName>), so ESP_Builder.py reads it unchanged.

Progress is checkpointed after every (experiment, level) unit, per run, in
<out dir>/checkpoints_<datasetName>/; a re-launch resumes from there.

Usage:
    python run_experiments.py dirty/optdigit_sample json/optdigit_sample.json
    python run_experiments.py dirty/x json/x.json --workers 8
    python run_experiments.py dirty/x json/x.json --runs 0 1 2 --out experiments/experiments_x_partial.csv
"""
import argparse
import json
import multiprocessing
import os
import platform
import shutil
import sys
import tempfile
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

import analyzer
from strategy import RunStrategy

sys.stdout.reconfigure(line_buffering=True)

MANIFEST_NAME = "manifest.json"
COMPLETE_MARKER = ".complete"


def load_manifest(dirty_dir):
    path = os.path.join(dirty_dir, MANIFEST_NAME)
    if not os.path.exists(path):
        sys.exit(f"No {MANIFEST_NAME} in {dirty_dir}: run generate_dirty.py first")
    with open(path) as f:
        return json.load(f)


def check_consistency(config, manifest):
    """The JSON must describe the same experiments the datasets were generated from."""
    exps = config["Experiments"]
    planned = manifest["experiments"]
    if config["datasetName"] != manifest["datasetName"]:
        sys.exit(f"Config dataset {config['datasetName']} != generated dataset {manifest['datasetName']}")
    if len(exps) != len(planned):
        sys.exit(f"Config has {len(exps)} experiments, the dirty directory has {len(planned)}: regenerate it")
    for i, (doc, p) in enumerate(zip(exps, planned)):
        if doc["Errortype"] != p["errorType"]:
            sys.exit(f"Experiment {i}: config says {doc['Errortype']}, dirty directory has {p['errorType']}")
        if p["errorType"] != "standard" and doc.get("Strategy") != p["strategy"]:
            sys.exit(f"Experiment {i} ({p['errorType']}): strategy differs from the one used "
                     f"to generate the datasets: regenerate them")


def checkpoint_paths(ckpt_dir, run_name):
    return (os.path.join(ckpt_dir, f"{run_name}.csv"),
            os.path.join(ckpt_dir, f"{run_name}.done.json"))


def save_checkpoint(stg, done, csv_path, done_path):
    pd.DataFrame(stg.results_buffer).to_csv(csv_path, index=False)
    with open(done_path, "w") as f:
        json.dump(sorted(done), f)


def _run_single(args):
    run_name, dirty_dir, config, manifest, ckpt_dir = args
    run_dir = os.path.join(dirty_dir, run_name)
    run = int(run_name.split("_")[1])
    csv_path, done_path = checkpoint_paths(ckpt_dir, run_name)

    results_buffer, done = [], set()
    if os.path.exists(done_path) and os.path.exists(csv_path):
        results_buffer = pd.read_csv(csv_path).to_dict("records")
        with open(done_path) as f:
            done = set(json.load(f))
        print(f"*** {run_name} — resume, {len(done)} units already done ***")

    tmp_dir = tempfile.mkdtemp(prefix=f"pycaret_{os.path.basename(config['datasetName'])}_{run}_")
    try:
        train_df = pd.read_csv(os.path.join(run_dir, "train.csv"))
        test_df = pd.read_csv(os.path.join(run_dir, "test.csv"))
        target = config.get("targetVariable")
        default_models = config["machineLearningModels"]

        stg = RunStrategy(
            run=run,
            dataset_name=config["datasetName"],
            task=config["task"],
            tmp_dir=tmp_dir,
            noisy_df=None,
            strategy=None,
            train_df=train_df,
            test_df=test_df,
            target_variable=target,
            n_clusters=config.get("Clusters"),
            results_buffer=results_buffer,
        )

        # Clustering: fix k on the clean training set, so it does not depend
        # on which unit happens to run first (e.g. after a resume).
        if config["task"] == "Clustering" and stg.n_clusters is None:
            features = train_df.drop(columns=[target]) if target in train_df.columns else train_df
            analyzer.get_n_clusters(stg, features)

        for doc, exp in zip(config["Experiments"], manifest["experiments"]):
            stg.models = doc.get("machineLearningModels", default_models)

            if exp["errorType"] == "standard":
                key = f"{exp['index']}:standard"
                if key in done:
                    continue
                stg.EType, stg.feature, stg.percentage = "standard", "NULL", 0
                stg.strategy, stg.noisy_df = None, None
                analyzer.performanceAnalysis(stg)
                done.add(key)
                save_checkpoint(stg, done, csv_path, done_path)
                continue

            for level in exp["levels"]:
                key = f"{exp['index']}:{level['percentage']}"
                if key in done:
                    continue
                stg.EType = exp["errorType"]
                stg.feature = exp["feature"]
                stg.percentage = level["percentage"]
                stg.strategy = dict(exp["strategy"], percentage=level["percentage"], mode="extended")
                stg.noisy_df = pd.read_csv(os.path.join(run_dir, level["file"]))
                analyzer.performanceAnalysis(stg)
                done.add(key)
                save_checkpoint(stg, done, csv_path, done_path)
            print(f"*** {run_name} — {exp['errorType']} {exp['dir']} done ***")

        print(f"*** {run_name} DONE ***")
        return run, pd.DataFrame(stg.results_buffer)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description="Train/evaluate models on pre-generated dirty datasets")
    parser.add_argument("dirty_dir", help="Directory produced by generate_dirty.py")
    parser.add_argument("config", help="Error-strategy JSON (the same used to generate the datasets)")
    parser.add_argument("--out", default=None,
                        help="Output CSV (default: experiments/experiments_<datasetName>)")
    parser.add_argument("--workers", type=int, default=1,
                        help="Parallel runs (default 1 = sequential; 0 = SLURM_CPUS_PER_TASK-1 or cpu_count-1)")
    parser.add_argument("--runs", type=int, nargs="*", default=None, help="Only these run numbers")
    args = parser.parse_args()

    with open(args.config) as f:
        config = json.load(f)
    manifest = load_manifest(args.dirty_dir)
    check_consistency(config, manifest)

    out_path = args.out or os.path.join("experiments", f"experiments_{os.path.basename(config['datasetName'])}")
    out_dir = os.path.dirname(out_path) or "."
    ckpt_dir = os.path.join(out_dir, f"checkpoints_{os.path.basename(config['datasetName'])}")
    os.makedirs(ckpt_dir, exist_ok=True)

    run_names = manifest["runs"]
    if args.runs is not None:
        wanted = {f"run_{r:02d}" for r in args.runs}
        run_names = [r for r in run_names if r in wanted]
    ready = [r for r in run_names if os.path.exists(os.path.join(args.dirty_dir, r, COMPLETE_MARKER))]
    for r in sorted(set(run_names) - set(ready)):
        print(f"[WARN] {r} not fully generated, skipped")
    if not ready:
        sys.exit("No complete run to process")

    tasks = [(r, args.dirty_dir, config, manifest, ckpt_dir) for r in ready]
    results = {}

    workers = args.workers
    if workers == 0:
        slurm = os.environ.get("SLURM_CPUS_PER_TASK")
        workers = max(1, int(slurm) - 1) if slurm else max(1, multiprocessing.cpu_count() - 1)

    print(f"{config['datasetName']}: {len(ready)} runs, {workers} worker(s)")
    if workers == 1:
        for t in tasks:
            try:
                run, df = _run_single(t)
                results[run] = df
            except Exception:
                print(f"[ERR] {t[0]} failed")
                traceback.print_exc()
    else:
        method = "spawn" if platform.system() == "Windows" else "fork"
        ctx = multiprocessing.get_context(method)
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as executor:
            futures = {executor.submit(_run_single, t): t[0] for t in tasks}
            for future in as_completed(futures):
                try:
                    run, df = future.result()
                    results[run] = df
                    print(f"  {futures[future]} completed — {len(df)} rows")
                except Exception:
                    print(f"[ERR] {futures[future]} failed")
                    traceback.print_exc()

    if not results:
        sys.exit("No results")

    final_df = pd.concat([results[r] for r in sorted(results)], ignore_index=True)
    final_df.insert(0, ",", range(len(final_df)))   # same leading index column as the old Trainer
    final_df.to_csv(out_path, index=False)
    failed = len(ready) - len(results)
    print(f"Saved {out_path} — {len(final_df)} rows from {len(results)} runs"
          + (f" ({failed} failed, re-launch to resume)" if failed else ""))


if __name__ == "__main__":
    main()
