#!/usr/bin/env python
"""What the whole protocol will cost, before any of it is sent.

TabPFN 4 is metered, so the first question about this study is whether it fits in
the budget at all. `estimate_cost` prices a fit and predict from the shapes alone
-- "Requesting an estimate does not upload your data or consume tokens" -- so
every one of the 375 folds can be priced in advance, at any ensemble size, for
nothing. That is what decided this study's one departure from the reference: 4
estimators cost 4,500,000 credits and 8 cost 6,033,154, against a 5,000,000
monthly budget.

Writes fold_cost_estimates.csv, one row per fold with its cost at both counts.
Shapes repeat across folds, so each distinct one is priced once and cached.

    python price_folds.py
"""
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd


def token() -> str:
    t = os.environ.get("TABPFN_TOKEN")
    if t:
        return t
    for line in (Path.home() / ".bashrc").read_text().splitlines():
        m = re.match(r"""\s*export\s+TABPFN_TOKEN=["']?([^"'\s]+)""", line)
        if m:
            return m.group(1)
    raise SystemExit("TABPFN_TOKEN not set and not found in ~/.bashrc")


import config as cfg

TARGETS = {name: ds.targets for name, ds in cfg.DATASETS.items()}

os.environ["TABPFN_TOKEN"] = token()
from tabpfn_client import estimate_cost  # noqa: E402

cache: dict[tuple, int] = {}


def price(n_fit: int, n_test: int, n_est: int) -> int:
    key = (n_fit, n_test, n_est)
    if key not in cache:
        est = estimate_cost(
            np.random.rand(n_fit, 720).astype(np.float32),
            np.random.rand(n_test, 720).astype(np.float32),
            model_version="v4", n_estimators=n_est,  # noqa: E501
        )
        cache[key] = int(est.estimated_cost)
    return cache[key]


rows = []
for ds, targets in TARGETS.items():
    df = pd.read_csv(f"data/{ds}/master.csv")
    folds = pd.read_csv(f"folds/{ds}/fold_assignments.csv")
    is_test = (df["ds"] == "test").to_numpy()
    for t in targets:
        measured = df[t].notna().to_numpy()
        n_test = int((measured & is_test).sum())
        for repeat in range(5):
            held = folds[folds["repeat"] == repeat].set_index("Name")["fold"]
            fold_of = df["Name"].map(held).to_numpy()
            for fold in range(5):
                n_fit = int((measured & ~is_test & (fold_of != fold)).sum())
                rows.append({
                    "dataset": ds, "endpoint": t, "repeat": repeat, "fold": fold,
                    "n_fit": n_fit, "n_test": n_test,
                    "cost4": price(n_fit, n_test, 4),
                    "cost8": price(n_fit, n_test, 8),
                })

d = pd.DataFrame(rows)
d.to_csv("fold_cost_estimates.csv", index=False)
print(f"{len(d)} folds, {len(cache)} distinct shapes priced")
per_ep = d.groupby(["dataset", "endpoint"])[["n_fit", "n_test", "cost4", "cost8"]].agg(
    {"n_fit": "mean", "n_test": "first", "cost4": "sum", "cost8": "sum"})
print(per_ep.round(0).to_string())
print(f"\nTOTAL 375 folds: n_est=4 -> {d.cost4.sum():,}   n_est=8 -> {d.cost8.sum():,}")
print(f"as % of the {cfg.CREDIT_BUDGET:,} monthly budget: "
      f"{100 * d.cost4.sum() / cfg.CREDIT_BUDGET:.0f}% / "
      f"{100 * d.cost8.sum() / cfg.CREDIT_BUDGET:.0f}%")
