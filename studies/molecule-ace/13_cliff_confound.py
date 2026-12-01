#!/usr/bin/env python
"""Step 13: is the activity-cliff penalty real, or an artefact of the labels?

MoleculeACE's central claim is that activity-cliff compounds are harder to
predict. Every arm here reproduces that: RMSE_cliff is above RMSE_noncliff on
almost every target. But "harder" has an obvious alternative explanation that
the paper does not test, and it has to be ruled out before the penalty means
anything about *modelling*.

The alternative: a cliff compound is, by construction, a member of a pair whose
potencies differ by at least tenfold. If that selection also pulls cliff
compounds towards the tails of the potency distribution, they would have more
extreme labels than non-cliff compounds -- and any regression model has a larger
error in the tails, because predictions shrink towards the mean. RMSE_cliff
would then be larger for a reason that has nothing to do with structure-activity
discontinuity.

Three things are measured here, all per target and per arm:

  1. **Are cliff labels more extreme?** The mean |y - training mean| and the
     standard deviation of the test labels, cliff against non-cliff.
  2. **The penalty normalised by spread.** RMSE on each subset divided by that
     subset's own standard deviation. A ratio of 1 means the model does no
     better than predicting that subset's mean, so this asks how much of each
     subset's variance an arm actually explains, which is immune to one subset
     simply having a wider label distribution.
  3. **A matched comparison.** Non-cliff test molecules reweighted to the cliff
     molecules' own distribution of |y - training mean|, by decile, so the two
     subsets are compared at equal label extremity.

Writes results/tables/cliff_confound.csv and a block into
results/tables/cliff_confound.json.

    python 13_cliff_confound.py
"""

import json

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import config as cfg

N_DECILES = 10
OUT_JSON = cfg.TABLE_DIR / "cliff_confound.json"
OUT_CSV = cfg.TABLE_DIR / "cliff_confound.csv"


def load_predictions() -> pd.DataFrame:
    paths = sorted(cfg.PRED_DIR.glob("*/*.csv"))
    if not paths:
        raise SystemExit(f"no prediction files under {cfg.PRED_DIR}")
    df = pd.concat((pd.read_csv(p) for p in paths), ignore_index=True)
    return df[df["method"].isin(cfg.METHODS)]


def label_extremity(master: pd.DataFrame) -> pd.DataFrame:
    """Are cliff compounds' labels more extreme than non-cliff ones'?

    Measured against the *training* mean, which is what a model with no
    information would predict, and so the reference the shrinkage argument is
    about.
    """
    rows = []
    for target, g in master.groupby(cfg.TARGET_COL):
        train_mean = g.loc[g[cfg.SET_COL] == "train", cfg.Y_COL].mean()
        test = g[g[cfg.SET_COL] == "test"]
        for kind, sub in (("cliff", test[test[cfg.CLIFF_COL] == 1]),
                          ("noncliff", test[test[cfg.CLIFF_COL] == 0])):
            rows.append({
                cfg.TARGET_COL: target, "kind": kind, "n": len(sub),
                "mean_abs_dev": float((sub[cfg.Y_COL] - train_mean).abs().mean()),
                "sd": float(sub[cfg.Y_COL].std()),
            })
    return pd.DataFrame(rows)


def normalised_penalty(preds: pd.DataFrame) -> pd.DataFrame:
    """RMSE on each subset, divided by that subset's own standard deviation.

    Pooled over the 25 folds, which share one test set, so the denominator is a
    property of the data and the numerator of the arm.
    """
    rows = []
    for (target, method), g in preds.groupby([cfg.TARGET_COL, "method"]):
        for kind, sub in (("cliff", g[g[cfg.CLIFF_COL] == 1]),
                          ("noncliff", g[g[cfg.CLIFF_COL] == 0])):
            if sub.empty:
                continue
            # The test set is the same in every fold, so one fold gives the
            # subset's label distribution without counting it 25 times.
            one = sub[(sub["repeat"] == sub["repeat"].min()) & (sub["fold"] == sub["fold"].min())]
            sd = float(one["y_true"].std())
            rmse = float(np.sqrt(((sub["y_true"] - sub["y_pred"]) ** 2).mean()))
            rows.append({cfg.TARGET_COL: target, "method": method, "kind": kind,
                         "n": len(one), "rmse": rmse, "sd": sd, "ratio": rmse / sd})
    return pd.DataFrame(rows)


def matched_penalty(preds: pd.DataFrame, master: pd.DataFrame) -> pd.DataFrame:
    """The penalty with the two subsets matched on label extremity.

    Non-cliff molecules are binned by |y - training mean| into the deciles of
    the *cliff* molecules' distribution, and each bin is weighted so that the
    non-cliff set carries the cliff set's own extremity profile. The comparison
    is then at equal distance from what an uninformed model would predict.
    """
    rows = []
    train_mean = (master[master[cfg.SET_COL] == "train"]
                  .groupby(cfg.TARGET_COL)[cfg.Y_COL].mean())

    for (target, method), g in preds.groupby([cfg.TARGET_COL, "method"]):
        mu = train_mean[target]
        g = g.assign(dev=(g["y_true"] - mu).abs(),
                     sq=(g["y_true"] - g["y_pred"]) ** 2)
        cliff, non = g[g[cfg.CLIFF_COL] == 1], g[g[cfg.CLIFF_COL] == 0]
        if cliff.empty or non.empty:
            continue

        edges = np.unique(np.quantile(cliff["dev"], np.linspace(0, 1, N_DECILES + 1)))
        if len(edges) < 3:
            continue
        edges[0], edges[-1] = -np.inf, np.inf
        cliff_share = (pd.cut(cliff["dev"], edges).value_counts(normalize=True, sort=False))
        non_bin = pd.cut(non["dev"], edges)
        non_mse = non.groupby(non_bin, observed=False)["sq"].mean()

        # Bins with no non-cliff molecule contribute nothing; renormalise over
        # the bins that both subsets populate so the weights still sum to one.
        usable = non_mse.notna() & (cliff_share > 0)
        if not usable.any():
            continue
        weights = cliff_share[usable] / cliff_share[usable].sum()
        matched = float(np.sqrt((non_mse[usable] * weights).sum()))

        rows.append({
            cfg.TARGET_COL: target, "method": method,
            "rmse_cliff": float(np.sqrt(cliff["sq"].mean())),
            "rmse_noncliff": float(np.sqrt(non["sq"].mean())),
            "rmse_noncliff_matched": matched,
            "coverage": float(cliff_share[usable].sum()),
        })
    out = pd.DataFrame(rows)
    out["penalty_raw"] = out["rmse_cliff"] - out["rmse_noncliff"]
    out["penalty_matched"] = out["rmse_cliff"] - out["rmse_noncliff_matched"]
    return out


def paired(series: pd.Series) -> dict:
    """Mean, median, sign count and a signed-rank p value over targets."""
    series = series.dropna()
    return {
        "mean": float(series.mean()), "median": float(series.median()),
        "positive": int((series > 0).sum()), "n": int(len(series)),
        "p": float(wilcoxon(series).pvalue) if len(series) > 5 else float("nan"),
    }


def main() -> None:
    cfg.ensure_dirs()
    master = pd.read_csv(cfg.MASTER_CSV)
    preds = load_predictions()
    methods = [m for m in cfg.METHODS if m in set(preds["method"])]
    print(f"{len(methods)} arms with predictions: {', '.join(methods)}")

    out: dict = {}

    # 1. the confound itself
    extremity = label_extremity(master)
    dev = extremity.pivot(index=cfg.TARGET_COL, columns="kind", values="mean_abs_dev")
    sd = extremity.pivot(index=cfg.TARGET_COL, columns="kind", values="sd")
    out["extremity"] = {
        "mean_abs_dev_cliff": float(dev["cliff"].mean()),
        "mean_abs_dev_noncliff": float(dev["noncliff"].mean()),
        "targets_cliff_more_extreme": int((dev["cliff"] > dev["noncliff"]).sum()),
        "sd_cliff": float(sd["cliff"].mean()),
        "sd_noncliff": float(sd["noncliff"].mean()),
        "targets_cliff_wider": int((sd["cliff"] > sd["noncliff"]).sum()),
        "targets": int(len(dev)),
        "paired_dev": paired(dev["cliff"] - dev["noncliff"]),
    }
    e = out["extremity"]
    print("\n=== 1. are cliff labels more extreme? ===")
    print(f"  mean |y - training mean|: cliff {e['mean_abs_dev_cliff']:.4f}, "
          f"non-cliff {e['mean_abs_dev_noncliff']:.4f}  "
          f"(cliff more extreme on {e['targets_cliff_more_extreme']}/{e['targets']} targets)")
    print(f"  test-label SD:            cliff {e['sd_cliff']:.4f}, "
          f"non-cliff {e['sd_noncliff']:.4f}  "
          f"(cliff wider on {e['targets_cliff_wider']}/{e['targets']})")
    verdict = ("they are LESS extreme, so shrinkage towards the mean cannot explain the penalty"
               if e["mean_abs_dev_cliff"] < e["mean_abs_dev_noncliff"]
               else "they are more extreme, so the shrinkage explanation is live")
    print(f"  -> {verdict}")

    # 2. the penalty normalised by each subset's own spread
    ratios = normalised_penalty(preds)
    wide = ratios.pivot_table(index=[cfg.TARGET_COL, "method"], columns="kind", values="ratio")
    out["normalised"] = {}
    print("\n=== 2. RMSE / (that subset's SD) -- 1.0 means no better than its mean ===")
    for method in methods:
        part = wide.xs(method, level="method")
        gap = part["cliff"] - part["noncliff"]
        out["normalised"][method] = {
            "ratio_cliff": float(part["cliff"].mean()),
            "ratio_noncliff": float(part["noncliff"].mean()),
            "gap": paired(gap),
        }
        v = out["normalised"][method]
        print(f"  {cfg.METHOD_LABELS[method]:<34} cliff {v['ratio_cliff']:.4f}  "
              f"non-cliff {v['ratio_noncliff']:.4f}  gap {v['gap']['mean']:+.4f}  "
              f"p={v['gap']['p']:.1e}  worse on cliffs for "
              f"{v['gap']['positive']}/{v['gap']['n']}")

    # 3. matched on extremity
    matched = matched_penalty(preds, master)
    matched.to_csv(OUT_CSV, index=False)
    out["matched"] = {}
    print("\n=== 3. penalty with non-cliff molecules matched to the cliff extremity profile ===")
    for method in methods:
        part = matched[matched["method"] == method].set_index(cfg.TARGET_COL)
        out["matched"][method] = {
            "penalty_raw": paired(part["penalty_raw"]),
            "penalty_matched": paired(part["penalty_matched"]),
            "mean_coverage": float(part["coverage"].mean()),
        }
        v = out["matched"][method]
        print(f"  {cfg.METHOD_LABELS[method]:<34} raw {v['penalty_raw']['mean']:+.4f}  "
              f"matched {v['penalty_matched']['mean']:+.4f}  "
              f"p={v['penalty_matched']['p']:.1e}  positive on "
              f"{v['penalty_matched']['positive']}/{v['penalty_matched']['n']}")

    survives = all(v["penalty_matched"]["mean"] > 0 for v in out["matched"].values())
    out["penalty_survives_matching"] = bool(survives)
    print(f"\n  -> the penalty {'survives' if survives else 'does NOT survive'} matching on "
          "label extremity for every arm")

    OUT_JSON.write_text(json.dumps(out, indent=1, default=float))
    print(f"\nwrote {OUT_JSON.relative_to(cfg.PROJECT_DIR)} and "
          f"{OUT_CSV.relative_to(cfg.PROJECT_DIR)}")


if __name__ == "__main__":
    main()
