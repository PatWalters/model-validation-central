#!/usr/bin/env python
"""Step 9: gather every prediction and reduce it to per-fold statistics.

Reads every tidy prediction file, concatenates them into
results/predictions_all.parquet, and computes five numbers for each
(target, method, repeat, fold) on the fixed test set:

    rmse           over all test molecules -- the paper's eq 1
    rmse_cliff     over the test molecules the paper flags `cliff` -- its eq 2
    rmse_noncliff  over the rest; the paper does not report this, and the gap
                   between it and rmse_cliff is what separates "good on cliffs"
                   from "good everywhere"
    r2, mae        the metrics the other cards in this repository carry

-> results/fold_metrics.csv, 30 x methods x 25 rows when the sweep is done.

The fine-tuned arms' per-fold bookkeeping -- best epoch, validation MAE, wall
clock, host -- is gathered into results/diagnostics.csv.

Runs against a partial sweep: it reports what is missing rather than failing,
so progress can be checked while the GPU arms are still going.

    python 09_collect_metrics.py
    python 09_collect_metrics.py --no-parquet   # metrics only, skip the big file
"""

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

import config as cfg


def load_predictions() -> pd.DataFrame:
    paths = sorted(cfg.PRED_DIR.glob("*/*.csv"))
    if not paths:
        raise SystemExit(f"no prediction files under {cfg.PRED_DIR} -- run steps 2 to 7 first")

    # A truncated file is a fold that will never be recomputed: `arm_kit.todo`
    # treats the file's existence as proof the fold is done. Writes are atomic
    # now, so this can only be a file from before that change (apollo lost power
    # mid-write on 2026-11-13), but it is cheap to keep checking and the pandas
    # error it otherwise raises -- "No columns to parse from file" -- does not
    # name the file.
    empty = [p for p in paths if p.stat().st_size == 0]
    if empty:
        raise SystemExit(
            f"{len(empty)} prediction file(s) are empty, so those folds are both "
            "unfinished and marked done. Delete them here and on the machine that "
            "wrote them, and the sweep will redo them:\n  "
            + "\n  ".join(str(p) for p in empty[:20]))

    df = pd.concat((pd.read_csv(p) for p in paths), ignore_index=True)
    print(f"read {len(paths):,} prediction files, {len(df):,} predictions")

    # Validated against every arm the study defines, not against the possibly
    # narrowed `METHODS`: a file written by an arm that MOLECULEACE_ARMS leaves
    # out is expected on disk, it is just not part of this run's comparison.
    unknown = sorted(set(df["method"]) - set(cfg.ALL_METHODS))
    if unknown:
        raise SystemExit(f"unexpected methods in the prediction files: {unknown}")
    kept = df[df["method"].isin(cfg.METHODS)]
    if len(kept) < len(df):
        left_out = sorted(set(df["method"]) - set(cfg.METHODS))
        print(f"  ignoring {', '.join(left_out)} (not in this run's arms)")
    return kept


def load_diagnostics() -> pd.DataFrame | None:
    paths = sorted(cfg.DIAG_DIR.glob("*/*.json"))
    if not paths:
        return None
    rows = [json.loads(p.read_text()) for p in paths]
    return pd.DataFrame(rows).sort_values(["method", "target", "repeat", "fold"])


def fold_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Five metrics per (target, method, repeat, fold).

    `rmse_cliff` and `rmse_noncliff` are NaN only if a target's test set had no
    molecule on that side of the flag, which step 0 has already ruled out for
    the cliff side.
    """
    records = []
    for (target, method, repeat, fold), g in df.groupby(
        [cfg.TARGET_COL, "method", "repeat", "fold"], sort=True
    ):
        y_true, y_pred = g["y_true"].to_numpy(), g["y_pred"].to_numpy()
        is_cliff = g[cfg.CLIFF_COL].to_numpy().astype(bool)
        records.append(
            {
                cfg.TARGET_COL: target,
                "method": method,
                "repeat": repeat,
                "fold": fold,
                "n": len(g),
                "n_cliff": int(is_cliff.sum()),
                "rmse": root_mean_squared_error(y_true, y_pred),
                "rmse_cliff": (root_mean_squared_error(y_true[is_cliff], y_pred[is_cliff])
                               if is_cliff.any() else np.nan),
                "rmse_noncliff": (root_mean_squared_error(y_true[~is_cliff], y_pred[~is_cliff])
                                  if (~is_cliff).any() else np.nan),
                "r2": r2_score(y_true, y_pred),
                "mae": mean_absolute_error(y_true, y_pred),
            }
        )
    return pd.DataFrame(records)


def check_identical_test_sets(df: pd.DataFrame) -> None:
    """Every arm must be scored on exactly the same molecules, every time.

    Checked from the prediction files rather than from the code that wrote them:
    `arm_kit.fold_rows` is supposed to guarantee this, but the arms run in five
    environments on four machines, and one of them (the fine-tuned arm) is
    allowed to drop training molecules whose conformers could not be built. If
    that policy ever leaked into the test set, or an arm silently lost a row,
    every comparison on this page would be between different quantities. So the
    identity of the molecule *set* is verified, not just its size.
    """
    reference: dict[str, frozenset] = {}
    problems = []
    for (target, method, repeat, fold), g in df.groupby(
        [cfg.TARGET_COL, "method", "repeat", "fold"], sort=True
    ):
        names = frozenset(g[cfg.ID_COL])
        if len(names) != len(g):
            problems.append(f"{method} {target} r{repeat} f{fold}: a molecule appears twice")
            continue
        if target not in reference:
            reference[target] = names
        elif names != reference[target]:
            missing = sorted(reference[target] - names)[:3]
            extra = sorted(names - reference[target])[:3]
            problems.append(
                f"{method} {target} r{repeat} f{fold}: {len(reference[target] - names)} "
                f"missing {missing}, {len(names - reference[target])} extra {extra}")
        if problems and len(problems) > 10:
            break

    if problems:
        raise SystemExit("arms are not scored on the same molecules:\n  "
                         + "\n  ".join(problems[:10]))

    # The cliff flag must also agree: it is carried in every prediction file, and
    # a disagreement would mean two arms computed RMSE_cliff over different sets.
    flags = df.groupby([cfg.TARGET_COL, cfg.ID_COL])[cfg.CLIFF_COL].nunique()
    if (flags > 1).any():
        bad = flags[flags > 1].index.tolist()[:5]
        raise SystemExit(f"the cliff flag disagrees between arms for {bad}")

    print(f"test sets verified identical across arms on {len(reference)} targets, "
          f"{int(df.groupby([cfg.TARGET_COL, 'method', 'repeat', 'fold']).ngroups):,} "
          "fold files")


def report_coverage(metrics: pd.DataFrame) -> None:
    counts = (
        metrics.pivot_table(index=cfg.TARGET_COL, columns="method", values="rmse", aggfunc="count")
        .reindex(index=cfg.TARGETS, columns=cfg.METHODS)
        .fillna(0)
        .astype(int)
    )
    print(f"\nfolds per target and method (of {cfg.N_FOLD_MODELS}):")
    print(counts.to_string())

    incomplete = counts[(counts != cfg.N_FOLD_MODELS).any(axis=1)]
    if not incomplete.empty:
        total_missing = int((cfg.N_FOLD_MODELS - counts).clip(lower=0).to_numpy().sum())
        print(f"\n{len(incomplete)} targets incomplete, {total_missing} fold models missing")
    else:
        print(f"\ncomplete: {len(metrics):,} rows "
              f"({len(cfg.TARGETS)} x {len(cfg.METHODS)} x {cfg.N_FOLD_MODELS})")

    if metrics[cfg.ALL_METRICS].isna().any().any():
        bad = metrics[metrics[cfg.ALL_METRICS].isna().any(axis=1)]
        raise SystemExit(f"NaN metric values in {len(bad)} rows, e.g.\n{bad.head().to_string()}")


def summarise(metrics: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation of each metric over the folds."""
    summary = (
        metrics.groupby([cfg.TARGET_COL, "method"])[cfg.ALL_METRICS]
        .agg(["mean", "std"])
    )
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    return summary.reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-parquet", action="store_true",
                        help="skip writing predictions_all.parquet")
    args = parser.parse_args()

    cfg.ensure_dirs()
    preds = load_predictions()

    if not args.no_parquet:
        preds.to_parquet(cfg.PREDICTIONS_PARQUET, index=False)
        print(f"wrote {cfg.PREDICTIONS_PARQUET.name} "
              f"({cfg.PREDICTIONS_PARQUET.stat().st_size / 1e6:.0f} MB)")

    diag = load_diagnostics()
    if diag is not None:
        diag.to_csv(cfg.DIAGNOSTICS_CSV, index=False)
        for method, d in diag.groupby("method"):
            line = f"{method}: {len(d)} folds, {d['seconds'].sum() / 3600:.1f} GPU h"
            if "best_epoch" in d and d["best_epoch"].notna().any():
                line += f", best epoch median {d['best_epoch'].median():.0f}"
            print(f"wrote {cfg.DIAGNOSTICS_CSV.name}: {line}")

    check_identical_test_sets(preds)

    metrics = fold_metrics(preds)
    metrics.to_csv(cfg.FOLD_METRICS_CSV, index=False)
    print(f"wrote {cfg.FOLD_METRICS_CSV.name} ({len(metrics):,} rows)")

    report_coverage(metrics)

    summary = summarise(metrics)
    summary.to_csv(cfg.TABLE_DIR / "summary_raw.csv", index=False)

    print("\nmean over folds, by target:")
    for metric in cfg.METRICS:
        wide = (
            summary.pivot(index=cfg.TARGET_COL, columns="method", values=f"{metric}_mean")
            .reindex(index=cfg.TARGETS, columns=cfg.METHODS)
        )
        print(f"\n{metric}")
        print(wide.to_string(float_format=lambda v: f"{v:6.3f}"))
        present = [m for m in cfg.METHODS if m in wide.columns and wide[m].notna().any()]
        if present:
            print("mean over targets: " + "  ".join(
                f"{m} {wide[m].mean():.3f}" for m in present))


if __name__ == "__main__":
    main()
