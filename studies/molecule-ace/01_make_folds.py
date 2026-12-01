#!/usr/bin/env python
"""Step 1: lay out the 25 cross-validation folds for each of the 30 targets.

The train/test boundary is the paper's and is never touched. What this step
decides is how the *training* molecules are divided, which is what gives the
comparison its replicates:

    train  four fifths of the target's `ds == 'train'` molecules
    val    the held-out fifth -- used only to pick the epoch, by the arms that
           have an epoch to pick
    test   every `ds == 'test'` molecule of that target, the same 25 times and
           the same for every arm

Five repeats of a five-fold `StratifiedKFold`, stratified on the paper's
`cliff` label. Stratifying on that label is the choice the paper itself made
when it split train from test, and it matters more here than it usually would:
on the sparsest targets -- JAK1 at 7% cliffs, CLK4 at 9% -- an unstratified
fifth could hold almost no cliff molecules, and the fine-tuned arms select
their epoch on that fifth. Stratifying keeps each fifth at the target's own
cliff rate.

The alternative, grouping by chemical cluster as the ADME studies in this
repository do, is deliberately not used. Those studies group to keep a
chemotype out of both sides of a fold. Here that would be the wrong instrument:
an activity cliff *is* a pair of near-identical molecules with different
potencies, so grouping by similarity would systematically pull cliff pairs
apart and remove from the training set the very neighbours that make a test
molecule a cliff. The paper's own split preserves train-test similarity on
purpose, and this step follows it.

Writes:

    folds/fold_assignments.csv   target, Name, repeat, fold for every training
                                 molecule of every target -- the fold it is
                                 held out in

    python 01_make_folds.py
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

import config as cfg


def assign_folds(master: pd.DataFrame) -> pd.DataFrame:
    """Long table of target, Name, repeat, fold -- the fold each molecule is held out in."""
    records = []
    for target in cfg.TARGETS:
        train = master[(master[cfg.TARGET_COL] == target) & (master[cfg.SET_COL] == "train")]
        if train.empty:
            raise SystemExit(f"{target} has no training molecules")
        for repeat in cfg.REPEATS:
            splitter = StratifiedKFold(
                n_splits=cfg.N_SPLITS, shuffle=True, random_state=cfg.RANDOM_SEED + repeat
            )
            fold_of = np.empty(len(train), dtype=int)
            for fold, (_, val_idx) in enumerate(
                splitter.split(train, y=train[cfg.CLIFF_COL])
            ):
                fold_of[val_idx] = fold
            records.append(
                pd.DataFrame(
                    {
                        cfg.TARGET_COL: target,
                        cfg.ID_COL: train[cfg.ID_COL].to_numpy(),
                        "repeat": repeat,
                        "fold": fold_of,
                    }
                )
            )
    return pd.concat(records, ignore_index=True)


def check_folds(master: pd.DataFrame, folds: pd.DataFrame) -> None:
    """The invariants the whole comparison rests on."""
    for target in cfg.TARGETS:
        train = master[(master[cfg.TARGET_COL] == target) & (master[cfg.SET_COL] == "train")]
        names = set(train[cfg.ID_COL])
        sub = folds[folds[cfg.TARGET_COL] == target]
        for repeat in cfg.REPEATS:
            rep = sub[sub["repeat"] == repeat]
            assert len(rep) == len(train), \
                f"{target} repeat {repeat}: {len(rep)} rows for {len(train)} molecules"
            assert rep[cfg.ID_COL].is_unique, \
                f"{target} repeat {repeat}: a molecule lands in two folds"
            assert set(rep[cfg.ID_COL]) == names, \
                f"{target} repeat {repeat}: fold molecules are not the training molecules"
            assert set(rep["fold"]) == set(cfg.FOLDS), f"{target} repeat {repeat}: missing folds"
        # No test molecule may appear in a fold assignment.
        test_names = set(master[(master[cfg.TARGET_COL] == target)
                                & (master[cfg.SET_COL] == "test")][cfg.ID_COL])
        assert not (set(sub[cfg.ID_COL]) & test_names), f"{target}: a test molecule is in a fold"
    print(f"fold checks passed: every repeat partitions each target's training molecules, "
          f"no test molecule appears in any fold")


def report(master: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    """Per-target fold sizes and the cliff rate stratification achieved."""
    cliff_of = master.set_index([cfg.TARGET_COL, cfg.ID_COL])[cfg.CLIFF_COL]
    rows = []
    for target in cfg.TARGETS:
        sub = folds[folds[cfg.TARGET_COL] == target]
        train = master[(master[cfg.TARGET_COL] == target) & (master[cfg.SET_COL] == "train")]
        val_sizes, val_cliff_rates = [], []
        for repeat in cfg.REPEATS:
            rep = sub[sub["repeat"] == repeat]
            for fold in cfg.FOLDS:
                held = rep[rep["fold"] == fold][cfg.ID_COL]
                val_sizes.append(len(held))
                val_cliff_rates.append(
                    float(cliff_of.loc[[(target, n) for n in held]].mean())
                )
        rows.append(
            {
                "target": target,
                "abbrev": cfg.TARGET_LABEL[target],
                "n_train": len(train),
                "fit": int(np.round(len(train) * (cfg.N_SPLITS - 1) / cfg.N_SPLITS)),
                "val_min": min(val_sizes),
                "val_max": max(val_sizes),
                "train_cliff_pct": round(100 * train[cfg.CLIFF_COL].mean(), 1),
                "val_cliff_pct_min": round(100 * min(val_cliff_rates), 1),
                "val_cliff_pct_max": round(100 * max(val_cliff_rates), 1),
            }
        )
    summary = pd.DataFrame(rows).set_index("target")
    print("\nper-target fold layout (fit / validation sizes, and the cliff rate each "
          "validation fifth carries):")
    print(summary.to_string())
    n_models = len(cfg.TARGETS) * cfg.N_FOLD_MODELS
    print(f"\n{len(cfg.TARGETS)} targets x {cfg.N_FOLD_MODELS} folds = {n_models} fold "
          f"models per arm, {n_models * len(cfg.METHODS):,} over the {len(cfg.METHODS)} "
          "arms fitted here")
    return summary


def main() -> None:
    cfg.ensure_dirs()
    if not cfg.MASTER_CSV.exists():
        raise SystemExit(f"{cfg.MASTER_CSV} not found -- run 00_prepare_data.py first")
    master = pd.read_csv(cfg.MASTER_CSV)

    folds = assign_folds(master)
    check_folds(master, folds)
    folds.to_csv(cfg.FOLD_CSV, index=False)
    print(f"wrote {cfg.FOLD_CSV.relative_to(cfg.PROJECT_DIR)} ({len(folds):,} rows)")

    summary = report(master, folds)
    summary.to_csv(cfg.TABLE_DIR / "folds.csv")


if __name__ == "__main__":
    main()
