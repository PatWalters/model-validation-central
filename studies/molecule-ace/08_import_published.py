#!/usr/bin/env python
"""Step 8: import the paper's own 24 strategies at their published numbers.

MoleculeACE ships `Data/results/MoleculeACE_results.csv`: 720 rows, one per
(target, strategy), carrying the RMSE and the RMSE on activity-cliff compounds
that the paper reports. Those 24 strategies are the field this study's four
modern arms are being measured against, so they are carried onto the same
tables -- as imported numbers, never re-run, and prefixed `pub_` everywhere
they appear.

What an imported row is, and is not
-----------------------------------
Each is one number per target: one model, fitted on the whole training set,
scored once on the paper's test set. The arms fitted here give 25 numbers per
target, one per fold. So an imported arm has no fold distribution, cannot enter
a Tukey test, and cannot be given a confidence interval. It can be compared
with the *mean over folds* of an arm fitted here, which is what step 10 does,
and the comparison is only legitimate at all because `svm_ecfp` -- the paper's
own best strategy, re-run on these folds in step 3 -- is on both scales at once
and says how far apart they are.

Two of the paper's strategies are reported at `augmentation = 10`: the SMILES
sequence models (CNN, LSTM, Transformer), which the paper trained with tenfold
SMILES augmentation. That is kept as published and recorded in the output, so a
reader can see which arms got it.

Writes results/published_metrics.csv, one row per (target, method, metric), in
the long shape step 9's fold metrics use so the two can be concatenated.

    python 08_import_published.py
"""

import pandas as pd

import config as cfg

# Upstream's column names in MoleculeACE_results.csv, and what this study calls
# the two metrics it carries.
METRIC_OF = {"rmse": "rmse", "cliff_rmse": "rmse_cliff"}


def main() -> None:
    cfg.ensure_dirs()
    if not cfg.UPSTREAM_RESULTS.exists():
        raise SystemExit(f"{cfg.UPSTREAM_RESULTS} not found -- run 00_prepare_data.py first")

    raw = pd.read_csv(cfg.UPSTREAM_RESULTS)
    print(f"read {len(raw)} rows from {cfg.UPSTREAM_RESULTS.name}")

    missing = [c for c in ("dataset", "algorithm", "descriptor", "augmentation",
                           *METRIC_OF) if c not in raw.columns]
    if missing:
        raise SystemExit(f"{cfg.UPSTREAM_RESULTS.name} has no column {missing}")

    unknown = sorted(set(raw["dataset"]) - set(cfg.TARGETS))
    if unknown:
        raise SystemExit(f"published results name targets this study does not have: {unknown}")

    raw["method"] = (cfg.PUBLISHED_PREFIX + raw["algorithm"].astype(str)
                     + "_" + raw["descriptor"].astype(str))

    # 30 targets x 24 strategies, each exactly once.
    counts = raw.groupby("method")["dataset"].nunique()
    if not (counts == len(cfg.TARGETS)).all():
        bad = counts[counts != len(cfg.TARGETS)]
        raise SystemExit(f"strategies without one row per target:\n{bad.to_string()}")
    if raw.duplicated(["method", "dataset"]).any():
        raise SystemExit("a (strategy, target) pair appears twice in the published results")
    print(f"{len(counts)} strategies x {len(cfg.TARGETS)} targets")

    if cfg.BRIDGE_PUBLISHED not in set(raw["method"]):
        raise SystemExit(
            f"{cfg.BRIDGE_PUBLISHED} is not in the published results, so the bridge arm "
            "has nothing to be read against"
        )

    long = raw.melt(
        id_vars=["dataset", "method", "algorithm", "descriptor", "augmentation"],
        value_vars=list(METRIC_OF),
        var_name="upstream_metric",
        value_name="value",
    )
    long["metric"] = long["upstream_metric"].map(METRIC_OF)
    long = long.rename(columns={"dataset": cfg.TARGET_COL}).drop(columns="upstream_metric")

    if long["value"].isna().any():
        raise SystemExit(f"{int(long['value'].isna().sum())} published values are missing")

    out = long[[cfg.TARGET_COL, "method", "metric", "value", "algorithm", "descriptor",
                "augmentation"]].sort_values([cfg.TARGET_COL, "method", "metric"])
    out.to_csv(cfg.PUBLISHED_CSV, index=False)
    print(f"wrote {cfg.PUBLISHED_CSV.relative_to(cfg.PROJECT_DIR)} ({len(out)} rows)")

    augmented = sorted(set(out.loc[out["augmentation"] != 0, "method"]))
    print(f"\nstrategies published with tenfold SMILES augmentation: "
          f"{', '.join(augmented) if augmented else 'none'}")

    ranking = (
        out.pivot_table(index="method", columns="metric", values="value", aggfunc="mean")
        .sort_values("rmse_cliff")
    )
    print(f"\nthe paper's field, mean over the {len(cfg.TARGETS)} targets, "
          "best RMSE_cliff first:")
    print(ranking.to_string())
    print(f"\nthe paper's best on RMSE_cliff is {ranking.index[0]}; the bridge arm re-run "
          f"here is {cfg.BRIDGE_PUBLISHED}")


if __name__ == "__main__":
    main()
