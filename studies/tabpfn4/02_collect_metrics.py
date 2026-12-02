#!/usr/bin/env python
"""Step 2: gather every prediction and reduce it to per-fold statistics.

Reads every tidy prediction file -- the eight imported arms and the one fitted
here -- concatenates them into
results/predictions_all.parquet (every individual prediction is kept), and
computes R^2, Spearman rho and MAE for each (endpoint, method, repeat, fold) on
the fixed test set -> results/fold_metrics.csv.

One arm has no prediction files to read. `molpair_global` is imported from the
MolPAIR study at the fold-metric level, because that study does not track its
predictions; 00_import_baselines.py leaves it in
data/<ds>/imported_fold_metrics.csv and it is checked and appended here, so
fold_metrics.csv is the whole comparison whatever level each arm arrived at.

Runs against a partial sweep as well; it reports what is missing rather than
failing, so progress can be checked while step 1 is still going.

    python 02_collect_metrics.py
    python 02_collect_metrics.py --no-parquet   # metrics only, skip the big file
"""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, r2_score

import config as cfg


def load_predictions() -> pd.DataFrame:
    paths = sorted(cfg.PRED_DIR.glob("*/*.csv"))
    if not paths:
        raise SystemExit(f"no prediction files under {cfg.PRED_DIR} -- run steps 0 and 1 first")
    df = pd.concat((pd.read_csv(p) for p in paths), ignore_index=True)
    print(f"read {len(paths)} prediction files, {len(df):,} predictions")
    return df


def fold_metrics(df: pd.DataFrame) -> pd.DataFrame:
    records = []
    for (endpoint, method, repeat, fold), g in df.groupby(
        ["endpoint", "method", "repeat", "fold"], sort=True
    ):
        records.append(
            {
                "endpoint": endpoint,
                "method": method,
                "repeat": repeat,
                "fold": fold,
                "n": len(g),
                "r2": r2_score(g["y_true"], g["y_pred"]),
                "spearman": spearmanr(g["y_true"], g["y_pred"]).statistic,
                "mae": mean_absolute_error(g["y_true"], g["y_pred"]),
            }
        )
    return pd.DataFrame(records)


def add_imported_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    """Append the arms imported as metrics, after checking they line up.

    An imported row is only usable if it describes the same fold of the same
    endpoint scored on the same molecules, so the test-set size of every
    imported fold is checked against the folds computed here. The sizes are
    fixed by the protocol -- one held-out test set per endpoint, shared by every
    arm -- so a mismatch means the import is from a different split, not from a
    different model.
    """
    if not cfg.METRICS_ONLY:
        return metrics
    path = cfg.IMPORTED_METRICS_CSV
    if not path.exists():
        raise SystemExit(f"{path} not found -- run 00_import_baselines.py first")
    rows = pd.read_csv(path)

    unknown = set(rows["method"]) - set(cfg.METRICS_ONLY)
    if unknown:
        raise SystemExit(f"{path.name} holds arms that are not imported as metrics: "
                         f"{sorted(unknown)}")
    clash = set(rows["method"]) & set(metrics["method"])
    if clash:
        raise SystemExit(f"{sorted(clash)} is both imported and computed here -- "
                         "one of the two is wrong")
    if list(rows.columns) != list(metrics.columns):
        raise SystemExit(f"{path.name} has columns {list(rows.columns)}, "
                         f"not {list(metrics.columns)}")

    key = ["endpoint", "repeat", "fold"]
    sizes = metrics.groupby(key)["n"].first()
    merged = rows.join(sizes.rename("n_here"), on=key)
    if merged["n_here"].isna().any():
        bad = merged[merged["n_here"].isna()].iloc[0]
        raise SystemExit(f"imported fold {bad['endpoint']} r{bad['repeat']}f{bad['fold']} "
                         "is not a fold of this study")
    off = merged[merged["n"] != merged["n_here"]]
    if len(off):
        bad = off.iloc[0]
        raise SystemExit(
            f"{bad['method']} {bad['endpoint']} r{bad['repeat']}f{bad['fold']} was scored "
            f"on {int(bad['n'])} molecules, not the {int(bad['n_here'])} every arm here "
            "is scored on -- the import is from a different split")

    for method in rows["method"].unique():
        print(f"appended {method}: {int((rows['method'] == method).sum())} imported folds "
              f"from {path.name}")
    return pd.concat([metrics, rows], ignore_index=True)


def report_coverage(metrics: pd.DataFrame) -> None:
    expected = cfg.N_REPEATS * cfg.N_SPLITS
    counts = metrics.pivot_table(
        index="endpoint", columns="method", values="r2", aggfunc="count"
    ).reindex(index=cfg.TARGET_COLS, columns=cfg.ALL_METHODS)
    print(f"\nfolds per endpoint and method (of {expected}):")
    print(counts.fillna(0).astype(int).to_string())

    incomplete = int((counts.fillna(0) != expected).sum().sum())
    if incomplete:
        print(f"\n{incomplete} endpoint/method combinations are still incomplete")
    else:
        print(f"\ncomplete: {len(metrics)} rows ({len(cfg.TARGET_COLS)} x {len(cfg.ALL_METHODS)} x {expected})")

    if metrics[cfg.METRICS].isna().any().any():
        raise SystemExit("NaN metric values -- check the prediction files")


def summarise(metrics: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation of each metric over the folds."""
    summary = (
        metrics.groupby(["endpoint", "method"])[cfg.METRICS]
        .agg(["mean", "std"])
        .reindex(pd.MultiIndex.from_product([cfg.TARGET_COLS, cfg.ALL_METHODS], names=["endpoint", "method"]))
        .dropna(how="all")
    )
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    return summary.reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-parquet", action="store_true", help="skip writing predictions_all.parquet")
    args = parser.parse_args()

    cfg.ensure_dirs()
    preds = load_predictions()

    unknown = set(preds["method"]) - set(cfg.ALL_METHODS)
    if unknown:
        raise SystemExit(f"unexpected methods in the prediction files: {sorted(unknown)}")

    if not args.no_parquet:
        preds.to_parquet(cfg.PREDICTIONS_PARQUET, index=False)
        size_mb = cfg.PREDICTIONS_PARQUET.stat().st_size / 1e6
        print(f"wrote {cfg.PREDICTIONS_PARQUET.name} ({size_mb:.0f} MB)")

    metrics = fold_metrics(preds)
    metrics = add_imported_metrics(metrics)
    metrics = metrics.sort_values(["endpoint", "method", "repeat", "fold"]).reset_index(drop=True)
    metrics.to_csv(cfg.FOLD_METRICS_CSV, index=False)
    print(f"wrote {cfg.FOLD_METRICS_CSV.name} ({len(metrics)} rows)")

    report_coverage(metrics)

    summary = summarise(metrics)
    summary_path = cfg.TABLE_DIR / "summary_raw.csv"
    summary.to_csv(summary_path, index=False)

    print("\nmean +/- sd over folds:")
    for metric in cfg.METRICS:
        wide = summary.pivot(index="endpoint", columns="method", values=f"{metric}_mean")
        sd = summary.pivot(index="endpoint", columns="method", values=f"{metric}_std")
        shown = wide.reindex(index=cfg.TARGET_COLS, columns=cfg.ALL_METHODS).copy()
        for col in shown.columns:
            shown[col] = [
                "" if np.isnan(m) else f"{m:6.3f} +/- {s:.3f}"
                for m, s in zip(wide.get(col, pd.Series(dtype=float)).reindex(cfg.TARGET_COLS),
                                sd.get(col, pd.Series(dtype=float)).reindex(cfg.TARGET_COLS))
            ]
        print(f"\n{cfg.METRIC_LABELS[metric]}")
        print(shown.to_string())


if __name__ == "__main__":
    main()
