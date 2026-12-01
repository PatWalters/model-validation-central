#!/usr/bin/env python
"""Step 4: ChemProp + CheMeleon -- 30 targets x 25 folds = 750 D-MPNN models.

A D-MPNN whose message-passing block is initialised from the CheMeleon
foundation model (`--from-foundation CHEMELEON`) and then fine-tuned. The
recipe is `studies/expansion-ml-comparison`'s, unchanged -- 50 epochs, batch
64, one model per fold, the held-out fifth for early stopping -- so this is the
same arm that appears on every other card in this repository.

One difference, forced by the data rather than chosen: each model is
single-task. The ADME studies multitask over an assay family because their
endpoints are different measurements of related things. These are 30 unrelated
protein targets whose potency values share no assay, and the paper fits each
one on its own, so an arm here is 750 single-task models.

Two details of `chemprop predict` worth knowing, both inherited from the
earlier study:

  * the prediction column is named after the model's target, which comes from
    the checkpoint and not from the input file;
  * it copies the input file through to the output, which is why the test file
    handed to it carries only Name and SMILES -- a file with the target column
    in it would come back with the measured values overwritten by the
    predictions.

Trained weights are discarded once a fold is predicted: a CheMeleon checkpoint
is ~112 MB and nothing downstream reads one.

    python 04_run_chemprop.py
    python 04_run_chemprop.py --target CHEMBL2034_Ki --repeat 0 --fold 0   # smoke test
    python 04_run_chemprop.py --reverse        # walk the sweep from the last fold

Splitting a sweep across machines: list "<target> <repeat> <fold>" triples, one
per line, in folds/claimed_chemeleon.txt on a machine and it skips them. The
file is re-read before every fold, so the split can be changed mid-sweep.
"""

import argparse
import json
import shutil
import socket
import subprocess
import time
from datetime import timedelta

import pandas as pd

import arm_kit
import config as cfg

LOG_PATH = cfg.LOG_DIR / "chemeleon_runs.log"


def accelerator(override: str | None) -> str:
    """Which device to train on -- a wall-clock choice, not a modelling one.

    The earlier study verified that the accelerator does not change the fitted
    model to four decimals, so folds trained on different machines stay
    comparable.
    """
    if override:
        return override
    import torch

    if torch.cuda.is_available():
        return "gpu"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def write_fold_input(target: str, fit, val, test, path) -> None:
    """One chemprop input file: the target's molecules with a train/val/test column.

    chemprop is handed the split rather than asked to make one, so the fit and
    validation molecules are exactly `arm_kit.fold_rows`' and the test molecules
    are exactly the paper's.
    """
    frame = pd.concat(
        [
            fit.assign(**{cfg.SPLIT_COL: "train"}),
            val.assign(**{cfg.SPLIT_COL: "val"}),
            test.assign(**{cfg.SPLIT_COL: "test"}),
        ],
        ignore_index=True,
    )
    frame[[cfg.ID_COL, cfg.SMILES_COL, cfg.Y_COL, cfg.SPLIT_COL]].to_csv(path, index=False)


def train_cmd(data_path, out_dir, repeat: int, fold: int, device: str, workers: int):
    return [
        "chemprop", "train",
        "--data-path", str(data_path),
        "--output-dir", str(out_dir),
        "--task-type", "regression",
        "--smiles-columns", cfg.SMILES_COL,
        "--target-columns", cfg.Y_COL,
        "--splits-column", cfg.SPLIT_COL,
        "--num-replicates", "1",
        "--ensemble-size", str(cfg.ENSEMBLE_SIZE),
        "--epochs", str(cfg.EPOCHS),
        "--batch-size", str(cfg.BATCH_SIZE),
        "--pytorch-seed", str(cfg.fold_seed(repeat, fold)),
        "--from-foundation", cfg.CHEMELEON_FOUNDATION,
        "--accelerator", device,
        "--num-workers", str(workers),
        *(["--remove-checkpoints"] if cfg.REMOVE_LIGHTNING_CHECKPOINTS else []),
    ]


def predict_cmd(test_path, model_path, preds_path, device: str, workers: int):
    return [
        "chemprop", "predict",
        "--test-path", str(test_path),
        "--model-paths", str(model_path),
        "--preds-path", str(preds_path),
        "--smiles-columns", cfg.SMILES_COL,
        "--accelerator", device,
        "--num-workers", str(workers),
    ]


def run_one(target: str, repeat: int, fold: int, master, folds, opts) -> bool:
    """Train and predict one fold. True if it ran, False if it was skipped."""
    if cfg.pred_csv(cfg.CHEMELEON_METHOD, target, repeat, fold).exists() and not opts.force:
        return False
    if (target, repeat, fold) in arm_kit.claimed_elsewhere(cfg.CHEMELEON_METHOD) and not opts.force:
        print(f"  {target} r{repeat} f{fold}: claimed by another machine, skipped", flush=True)
        return False

    fit, val, test = arm_kit.fold_rows(master, folds, target, repeat, fold)
    out_dir = cfg.SCRATCH_DIR / cfg.CHEMELEON_METHOD / f"{target}_r{repeat}_f{fold}"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_path = out_dir / "fold.csv"
    # Only Name and SMILES: chemprop predict copies its input through, and a
    # file carrying `y` would come back with the measured values overwritten.
    test_path = out_dir / "test.csv"
    raw_path = out_dir / "raw_predictions.csv"
    write_fold_input(target, fit, val, test, data_path)
    test[[cfg.ID_COL, cfg.SMILES_COL]].to_csv(test_path, index=False)

    device = accelerator(opts.accelerator)
    start = time.time()
    try:
        # chemprop's Lightning progress bars are tens of thousands of lines per
        # fold, so each run's output goes to its own file inside the scratch
        # directory and is only copied into the shared log if the run fails.
        # The commands themselves are always recorded.
        console = out_dir / "console.log"
        with open(LOG_PATH, "a") as log:
            def run(cmd):
                log.write(" ".join(str(c) for c in cmd) + "\n")
                log.flush()
                with open(console, "a") as out:
                    try:
                        subprocess.run(cmd, check=True, stdout=out, stderr=subprocess.STDOUT)
                    except subprocess.CalledProcessError:
                        log.write(console.read_text()[-20000:])
                        log.flush()
                        raise

            log.write(f"\n{'=' * 78}\n[{cfg.CHEMELEON_METHOD}] {target} r{repeat} f{fold} "
                      f"on {socket.gethostname()} ({len(fit)} fit / {len(val)} val / "
                      f"{len(test)} test)\n")
            run(train_cmd(data_path, out_dir, repeat, fold, device, opts.num_workers))

            models = sorted(out_dir.glob("model_*/best.pt"))
            if not models:
                raise SystemExit(f"no checkpoint written under {out_dir}")
            run(predict_cmd(test_path, models[0], raw_path, device, opts.num_workers))

        raw = pd.read_csv(raw_path)
        if cfg.Y_COL not in raw.columns:
            raise SystemExit(f"{raw_path} has no `{cfg.Y_COL}` prediction column: "
                             f"{list(raw.columns)}")
        # Join by Name rather than trusting row order through two chemprop calls.
        pred = test[[cfg.ID_COL]].merge(raw[[cfg.ID_COL, cfg.Y_COL]], on=cfg.ID_COL, how="left")
        if pred[cfg.Y_COL].isna().any():
            raise SystemExit(f"{target} r{repeat} f{fold}: chemprop returned no prediction for "
                             f"{int(pred[cfg.Y_COL].isna().sum())} test molecules")
        arm_kit.write_predictions(cfg.CHEMELEON_METHOD, target, repeat, fold, test,
                                  pred[cfg.Y_COL].to_numpy())

        seconds = time.time() - start
        diag_path = cfg.diag_json(cfg.CHEMELEON_METHOD, target, repeat, fold)
        diag_text = json.dumps({
            "method": cfg.CHEMELEON_METHOD, "target": target, "repeat": repeat, "fold": fold,
            "seed": cfg.fold_seed(repeat, fold), "seconds": seconds,
            "host": socket.gethostname(), "device": device,
            "n_fit": len(fit), "n_val": len(val), "n_test": len(test),
        }, indent=1)
        arm_kit.atomic_write(diag_path, lambda tmp: tmp.write_text(diag_text))
    finally:
        # ~112 MB of weights per fold, and nothing downstream reads them, so a
        # finished -- or failed -- fold leaves nothing behind.
        shutil.rmtree(out_dir, ignore_errors=True)

    print(f"  [{cfg.CHEMELEON_METHOD}] {target:<17} r{repeat} f{fold}  "
          f"{time.time() - start:6.1f}s", flush=True)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", nargs="+", default=cfg.TARGETS, choices=cfg.TARGETS)
    parser.add_argument("--repeat", nargs="+", type=int, default=cfg.REPEATS, choices=cfg.REPEATS)
    parser.add_argument("--fold", nargs="+", type=int, default=cfg.FOLDS, choices=cfg.FOLDS)
    parser.add_argument("--force", action="store_true", help="retrain folds that have predictions")
    parser.add_argument("--reverse", action="store_true",
                        help="walk the sweep from the last fold backwards, so two machines "
                             "started at opposite ends meet in the middle")
    parser.add_argument("--order", default="fold", choices=["fold", "size-asc", "size-desc"],
                        help="queue order: fold-major (default), or by training-set size")
    parser.add_argument("--accelerator", default=None, help="override the device (cpu/gpu/mps)")
    parser.add_argument("--num-workers", type=int, default=0,
                        help="dataloader workers; affects wall clock, not the trained model")
    args = parser.parse_args()

    cfg.ensure_dirs()
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    master = arm_kit.load_master()
    folds = arm_kit.load_folds()

    queue = arm_kit.todo(cfg.CHEMELEON_METHOD, args.target, args.repeat, args.fold,
                         args.force, args.order)
    if args.reverse:
        queue = list(reversed(queue))
    print(f"{len(queue)} (target, fold) combinations to run on {socket.gethostname()}", flush=True)

    started = time.time()
    n_run = 0
    for i, (target, repeat, fold) in enumerate(queue, start=1):
        if run_one(target, repeat, fold, master, folds, args):
            n_run += 1
            elapsed = time.time() - started
            eta = elapsed / n_run * (len(queue) - i)
            print(f"    {i}/{len(queue)} done, elapsed {timedelta(seconds=int(elapsed))}, "
                  f"eta {timedelta(seconds=int(eta))}", flush=True)

    print(f"\n{cfg.CHEMELEON_METHOD}: {arm_kit.coverage(cfg.CHEMELEON_METHOD)} fold predictions "
          "on disk")


if __name__ == "__main__":
    main()
