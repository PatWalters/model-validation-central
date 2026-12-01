#!/usr/bin/env python
"""Step 5: the estimator-count control, on the folds where it is free.

The reference arms ran TabPFN 3 and 3.5 at Monroe's own `n_estimators=8`. This
study's TabPFN 4 arm runs at 4, which is TabPFN 4's own default and the only
count the 5M monthly credit budget covers over 375 folds at 720 features. So a
difference between TabPFN 4 and TabPFN 3 here is a difference in two things, not
one, and the honest thing is to measure the second one rather than argue it is
small.

Where it can be measured for nothing: a request is charged at least 12,000
credits whatever its size, and on the smallest endpoints every fold prices at
that floor at both 4 and 8 estimators. On those endpoints the control is free,
so it is run there -- `FLOOR_ENDPOINTS` in config.py -- and this script reports
how far 8 estimators moves the same folds the arm itself was scored on.

It is a bound on one data set's smallest endpoints, not a correction applied to
the arm. Nothing here is subtracted from any headline number; the page quotes
this as the size of the confound and says which endpoints it was measured on.

    ADME_DATASET=biogen python 01_run_tabpfn4.py --n-estimators 8 \
        --endpoint LOG_HPPB LOG_RPPB          # run the control first
    python 05_estimator_control.py
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, ttest_rel
from sklearn.metrics import mean_absolute_error, r2_score

import config as cfg


def fold_metrics(path) -> dict:
    d = pd.read_csv(path)
    return {
        "endpoint": d["endpoint"].iloc[0],
        "repeat": int(d["repeat"].iloc[0]),
        "fold": int(d["fold"].iloc[0]),
        "r2": r2_score(d["y_true"], d["y_pred"]),
        "spearman": spearmanr(d["y_true"], d["y_pred"]).statistic,
        "mae": mean_absolute_error(d["y_true"], d["y_pred"]),
    }


def arm_metrics(directory) -> pd.DataFrame:
    paths = sorted(directory.glob("*.csv"))
    if not paths:
        return pd.DataFrame()
    return pd.DataFrame([fold_metrics(p) for p in paths])


def main() -> None:
    rows = []
    for name, dataset in cfg.DATASETS.items():
        paths = cfg.paths(name)
        control_root = cfg.PROJECT_DIR / "controls" / name
        for control_dir in sorted(control_root.glob(f"{cfg.TABPFN4_METHOD}_e*")):
            n_est = int(control_dir.name.rsplit("_e", 1)[1])
            control = arm_metrics(control_dir)
            if control.empty:
                continue
            arm = arm_metrics(cfg.PROJECT_DIR / "predictions" / name / cfg.TABPFN4_METHOD)
            key = ["endpoint", "repeat", "fold"]
            both = control.merge(arm, on=key, suffixes=("_ctl", "_arm"))
            if both.empty:
                raise SystemExit(
                    f"{name}: the {n_est}-estimator control shares no fold with the arm"
                )
            for endpoint, sub in both.groupby("endpoint"):
                for metric in cfg.METRICS:
                    a, b = sub[f"{metric}_arm"], sub[f"{metric}_ctl"]
                    sign = 1 if cfg.METRIC_HIGHER_IS_BETTER[metric] else -1
                    gain = sign * (b - a)  # positive = more estimators better
                    p = ttest_rel(b, a).pvalue if len(sub) > 1 else np.nan
                    rows.append({
                        "dataset": dataset.label, "endpoint": endpoint,
                        "n_estimators": n_est, "folds": len(sub), "metric": metric,
                        "arm_mean": a.mean(), "control_mean": b.mean(),
                        "gain": gain.mean(), "folds_improved": int((gain > 0).sum()),
                        "p": p,
                    })

    if not rows:
        raise SystemExit(
            "no control predictions found under controls/ -- run 01_run_tabpfn4.py "
            "with --n-estimators 8 on the endpoints in config.FLOOR_ENDPOINTS first"
        )

    table = pd.DataFrame(rows)
    out = cfg.PROJECT_DIR / "results" / "estimator_control.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(f"wrote {out.relative_to(cfg.PROJECT_DIR)}\n")

    pd.set_option("display.width", 200)
    print(f"{cfg.N_ESTIMATORS} estimators (the arm) against more, on the same folds; "
          "positive gain = more estimators better")
    print(table.round(4).to_string(index=False), "\n")
    for n_est, sub in table.groupby("n_estimators"):
        for metric in cfg.METRICS:
            s = sub[sub["metric"] == metric]
            if s.empty:
                continue
            print(f"  {n_est} estimators, {metric:<9} mean gain {s['gain'].mean():+.4f}, "
                  f"largest {s['gain'].abs().max():.4f}, "
                  f"p < 0.05 on {int((s['p'] < 0.05).sum())} of {len(s)} endpoints")


if __name__ == "__main__":
    main()
