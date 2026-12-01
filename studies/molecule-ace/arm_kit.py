"""What every arm shares: the fold's molecules, and the prediction file.

The comparison is only worth anything if a difference in the metrics is a
difference in the method, which means every arm must fit on exactly the same
molecules and be scored on exactly the same ones. Rather than repeat that mask
logic in five scripts and hope they agree, it lives here once and each arm
calls `fold_rows`.

The convention, the same one `studies/expansion-ml-comparison` follows:

    fit   the target's `ds == 'train'` molecules outside the held-out fold
    val   the held-out fifth. Handed to arms that pick an epoch; ignored by the
          ones that do not, rather than folded into their training set, so no
          arm ever trains on molecules another arm does not see.
    test  every `ds == 'test'` molecule of that target
"""

import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import config as cfg


def atomic_write(path: Path, write) -> Path:
    """Write via a temporary file in the same directory, then rename.

    A result file is also the resume marker: `todo` skips any fold that has
    one. A half-written file is therefore worse than no file at all, because it
    retires that fold from the sweep while containing nothing. apollo lost power
    on 2026-11-13 between the `open` and the first write of
    predictions/chemeleon/CHEMBL214_Ki_r3_f4.csv and left a zero-byte file that
    every later pass counted as done. os.replace is atomic within a filesystem,
    so a fold now either has its whole result or has none.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    tmp = Path(tmp)
    try:
        write(tmp)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path


def load_master() -> pd.DataFrame:
    if not cfg.MASTER_CSV.exists():
        raise SystemExit(f"{cfg.MASTER_CSV} not found -- run 00_prepare_data.py first")
    return pd.read_csv(cfg.MASTER_CSV)


def load_folds() -> pd.DataFrame:
    if not cfg.FOLD_CSV.exists():
        raise SystemExit(f"{cfg.FOLD_CSV} not found -- run 01_make_folds.py first")
    return pd.read_csv(cfg.FOLD_CSV)


def load_molecules() -> pd.DataFrame:
    if not cfg.MOLECULES_CSV.exists():
        raise SystemExit(f"{cfg.MOLECULES_CSV} not found -- run 00_prepare_data.py first")
    return pd.read_csv(cfg.MOLECULES_CSV)


def molecule_rows(molecules: pd.DataFrame) -> dict[str, int]:
    """Name -> row index in molecules.csv, which is every cache's row order."""
    return {name: i for i, name in enumerate(molecules[cfg.ID_COL])}


def fold_rows(
    master: pd.DataFrame, folds: pd.DataFrame, target: str, repeat: int, fold: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The fit, validation and test molecules of one (target, repeat, fold)."""
    rows = master[master[cfg.TARGET_COL] == target]
    held_out = folds[(folds[cfg.TARGET_COL] == target) & (folds["repeat"] == repeat)]
    fold_of = rows[cfg.ID_COL].map(held_out.set_index(cfg.ID_COL)["fold"])  # NaN for test

    is_test = rows[cfg.SET_COL].eq("test").to_numpy()
    if is_test.sum() == 0:
        raise SystemExit(f"{target}: no test molecules")
    if fold_of[~is_test].isna().any():
        raise SystemExit(f"{target} r{repeat}: a training molecule has no fold assignment")

    fit = rows[~is_test & (fold_of != fold).to_numpy()]
    val = rows[~is_test & (fold_of == fold).to_numpy()]
    test = rows[is_test]
    if len(val) == 0:
        raise SystemExit(f"{target} r{repeat} f{fold}: empty validation fifth")
    return fit.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def write_predictions(
    method: str, target: str, repeat: int, fold: int, test: pd.DataFrame, y_pred
) -> Path:
    """One fold's predictions in the tidy schema every other step reads.

    `cliff` travels with the prediction so a fold's test set can be split on it
    without re-joining against master.csv, and so the file is self-contained.
    """
    y_pred = np.asarray(y_pred, dtype=float)
    if y_pred.shape != (len(test),):
        raise SystemExit(
            f"{method} {target} r{repeat} f{fold}: {y_pred.shape} predictions for "
            f"{len(test)} test molecules"
        )
    if not np.isfinite(y_pred).all():
        raise SystemExit(f"{method} {target} r{repeat} f{fold}: non-finite predictions")

    out_path = cfg.pred_csv(method, target, repeat, fold)
    frame = pd.DataFrame(
        {
            "method": method,
            cfg.TARGET_COL: target,
            "repeat": repeat,
            "fold": fold,
            cfg.ID_COL: test[cfg.ID_COL].to_numpy(),
            cfg.SMILES_COL: test[cfg.SMILES_COL].to_numpy(),
            cfg.CLIFF_COL: test[cfg.CLIFF_COL].to_numpy(),
            "y_true": test[cfg.Y_COL].to_numpy(),
            "y_pred": y_pred,
        },
        columns=cfg.PRED_COLUMNS,
    )
    return atomic_write(out_path, lambda tmp: frame.to_csv(tmp, index=False))


def todo(method: str, targets: list[str], repeats: list[int], folds: list[int],
         force: bool, order: str = "fold") -> list[tuple[str, int, int]]:
    """The (target, repeat, fold) triples still to run.

    `order="fold"` is fold-major: after one pass over the targets every target
    has a complete replicate, so an interrupted sweep still gives a full
    picture. That is the right default for one machine.

    `order="size-asc"` / `"size-desc"` sort by the target's training-set size,
    which is what a fold costs. Three machines of very different speed share
    this sweep, and they pull from one queue: pointing the slowest at the
    cheapest end and the fastest at the dearest end means the slow machine
    finishes whole targets instead of sitting for hours on the largest one,
    and they meet in the middle. The claim files keep them off each other.
    """
    if order not in ("fold", "size-asc", "size-desc"):
        raise SystemExit(f"unknown order {order!r}")

    if order != "fold":
        master = load_master()
        size = (master[master[cfg.SET_COL] == "train"]
                .groupby(cfg.TARGET_COL)[cfg.ID_COL].count())
        targets = sorted(targets, key=lambda t: size.get(t, 0),
                         reverse=(order == "size-desc"))
        pairs = [(target, repeat, fold)
                 for target in targets for repeat in repeats for fold in folds]
    else:
        pairs = [(target, repeat, fold)
                 for repeat in repeats for fold in folds for target in targets]

    return [p for p in pairs
            if force or not cfg.pred_csv(method, p[0], p[1], p[2]).exists()]


def claimed_elsewhere(method: str) -> set[tuple[str, int, int]]:
    """(target, repeat, fold) triples another machine is running.

    One file per method under folds/, re-read before every fold, so the split
    between machines can be changed while a sweep is going. Lines are
    "<target> <repeat> <fold>"; blanks and #-comments are ignored.
    """
    path = cfg.FOLD_DIR / f"claimed_{method}.txt"
    if not path.exists():
        return set()
    claimed = set()
    for line in path.read_text().splitlines():
        line = line.split("#")[0].strip()
        if line:
            target, repeat, fold = line.split()
            claimed.add((target, int(repeat), int(fold)))
    return claimed


def coverage(method: str) -> str:
    """How many of a method's 750 fold predictions are on disk."""
    n = len(list((cfg.PRED_DIR / method).glob("*.csv"))) if (cfg.PRED_DIR / method).is_dir() else 0
    return f"{n}/{len(cfg.TARGETS) * cfg.N_FOLD_MODELS}"
