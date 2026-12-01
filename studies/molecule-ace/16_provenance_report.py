#!/usr/bin/env python
"""Step 16: does the cliff penalty survive the provenance of its labels?

Reads what step 15 rebuilt and answers, in order:

  A. how many publications each dataset draws on, and how much of it comes from
     the single largest one;
  B. how often a molecule's y value is an average over several publications, and
     how far apart those measurements are;
  C. whether cliff pairs are more often cross-publication than *equally similar
     pairs that are not cliffs* -- without that control, the answer is just
     "ChEMBL is pooled";
  D. whether each arm's cliff penalty holds up on cliffs whose two molecules
     share a publication, where inter-laboratory variance cannot be the cause.

D is the question that matters. A and B describe the data; C says whether the
worry is well founded; D says whether it changes any conclusion.

-> results/tables/provenance.csv, provenance.json
"""

import json

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import root_mean_squared_error

import config as cfg

MOL_PARQUET = cfg.DATA_DIR / "provenance_molecules.parquet"
PAIRS_PARQUET = cfg.DATA_DIR / "cliff_pairs.parquet"


def section_a(mol: pd.DataFrame) -> pd.DataFrame:
    """Publications per dataset."""
    rows = []
    for target, g in mol.groupby(cfg.TARGET_COL, sort=False):
        g = g[g["n_records"].notna()]
        if g.empty:
            continue
        docs = {}
        for tup, n in zip(g["docs"], g["n_records"]):
            for d in tup:
                docs[d] = docs.get(d, 0) + 1
        biggest = max(docs.values()) if docs else 0
        rows.append({
            cfg.TARGET_COL: target,
            "molecules": len(g),
            "documents": len(docs),
            "largest_doc_molecules": biggest,
            "largest_doc_share": biggest / len(g),
            "median_records_per_molecule": g["n_records"].median(),
            "frac_multi_doc": (g["n_docs"] > 1).mean(),
        })
    return pd.DataFrame(rows)


def section_b(mol: pd.DataFrame) -> dict:
    """Pooling and disagreement, cliff molecules against the rest."""
    m = mol[mol["n_records"].notna()].copy()
    out = {
        "matched_molecules": int(len(m)),
        "frac_multi_record": float((m["n_records"] > 1).mean()),
        "frac_multi_doc": float((m["n_docs"] > 1).mean()),
        "median_records": float(m["n_records"].median()),
    }
    for label, sub in (("cliff", m[m[cfg.CLIFF_COL] == 1]), ("noncliff", m[m[cfg.CLIFF_COL] == 0])):
        out[f"frac_multi_doc_{label}"] = float((sub["n_docs"] > 1).mean())
        out[f"median_log_spread_{label}"] = float(sub["log_spread"].median(skipna=True))
        multi = sub[sub["n_records"] > 1]
        out[f"median_log_spread_{label}_multi"] = float(multi["log_spread"].median(skipna=True))
        out[f"frac_spread_over_half_{label}"] = float((multi["log_spread"] > 0.5).mean())
    a = m[m[cfg.CLIFF_COL] == 1]["n_docs"].dropna()
    b = m[m[cfg.CLIFF_COL] == 0]["n_docs"].dropna()
    out["p_multidoc_cliff_vs_not"] = float(
        stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)
    return out


def classify_pairs(pairs: pd.DataFrame, mol: pd.DataFrame) -> pd.DataFrame:
    """Tag each pair as sharing a publication or not."""
    docs = {(t, n): set(d) for t, n, d, ok in zip(
        mol[cfg.TARGET_COL], mol[cfg.ID_COL], mol["docs"].fillna(""), mol["n_records"].notna())
        if ok}
    sa = [docs.get((t, a)) for t, a in zip(pairs[cfg.TARGET_COL], pairs["name_a"])]
    sb = [docs.get((t, b)) for t, b in zip(pairs[cfg.TARGET_COL], pairs["name_b"])]
    # bool(...) matters: `len(x) and len(y)` evaluates to an int, which pandas
    # then reads as a column selection rather than a mask.
    known = np.array([bool(x is not None and y is not None and len(x) and len(y))
                      for x, y in zip(sa, sb)], dtype=bool)
    shared = np.array([bool(x & y) if (x and y) else False for x, y in zip(sa, sb)])
    out = pairs.copy()
    out["both_known"] = known
    out["same_doc"] = shared
    return out


def cliff_subset(pairs: pd.DataFrame, stable_only: bool = False) -> pd.DataFrame:
    """Reconstructed cliff pairs, filtered to the ones upstream also labelled.

    Step 15 reproduces the shipped `cliff_mol` on 96.2% of rows; the residual is
    dominated by pairs that clear 0.9 on the generic-scaffold criterion alone,
    whose RDKit implementation has moved since the paper. Requiring *both*
    molecules to carry the shipped cliff flag keeps the analysis about the
    labels the arms were actually scored on.

    `stable_only` further drops scaffold-only pairs, leaving the two criteria
    that do not depend on the RDKit release.
    """
    sub = pairs[(pairs["kind"] == "cliff")
                & (pairs["cliff_a"] == 1) & (pairs["cliff_b"] == 1)]
    if stable_only:
        sub = sub[sub["by_ecfp"] | sub["by_levenshtein"]]
    return sub


def section_c(pairs: pd.DataFrame, stable_only: bool = False) -> dict:
    """Are cliff pairs more cross-publication than similar non-cliff pairs?"""
    k = pairs[pairs["both_known"]]
    cliff = cliff_subset(k, stable_only)
    ctrl = k[k["kind"] == "similar_noncliff"]
    if stable_only:
        ctrl = ctrl[ctrl["by_ecfp"] | ctrl["by_levenshtein"]]
    out = {
        "cliff_pairs": int(len(cliff)),
        "control_pairs": int(len(ctrl)),
        "cliff_same_doc_rate": float(cliff["same_doc"].mean()),
        "control_same_doc_rate": float(ctrl["same_doc"].mean()),
    }
    if len(cliff) and len(ctrl):
        table = [[int(cliff["same_doc"].sum()), int((~cliff["same_doc"]).sum())],
                 [int(ctrl["same_doc"].sum()), int((~ctrl["same_doc"]).sum())]]
        odds, p = stats.fisher_exact(table)
        out["odds_ratio_same_doc_cliff_vs_control"] = float(odds)
        out["p_fisher"] = float(p)
    # Per target, so one dominant dataset cannot carry the pooled number.
    per = []
    cl_all = cliff_subset(k, stable_only)
    for target in sorted(k[cfg.TARGET_COL].unique()):
        g = k[k[cfg.TARGET_COL] == target]
        c = cl_all[cl_all[cfg.TARGET_COL] == target]
        d = g[g["kind"] == "similar_noncliff"]
        if stable_only:
            d = d[d["by_ecfp"] | d["by_levenshtein"]]
        if len(c) >= 20 and len(d) >= 20:
            per.append({cfg.TARGET_COL: target, "cliff": c["same_doc"].mean(),
                        "control": d["same_doc"].mean(), "n_cliff": len(c)})
    per = pd.DataFrame(per)
    if len(per) > 5:
        diff = per["cliff"] - per["control"]
        out["targets_compared"] = int(len(per))
        out["mean_same_doc_difference"] = float(diff.mean())
        out["p_wilcoxon_per_target"] = float(stats.wilcoxon(diff).pvalue)
        out["cliff_lower_on_n_targets"] = int((diff < 0).sum())
    return out, per


def section_d(pairs: pd.DataFrame, mol: pd.DataFrame) -> dict:
    """Each arm's error on within-publication cliffs against cross-publication.

    A test molecule is assigned to `within` if every cliff pair it belongs to
    shares a publication, and to `cross` if none of them do; molecules with some
    of each are left out, so the two groups are clean.
    """
    cliff = cliff_subset(pairs[pairs["both_known"]])
    membership: dict[tuple[str, str], list[bool]] = {}
    for t, a, b, same in zip(cliff[cfg.TARGET_COL], cliff["name_a"],
                             cliff["name_b"], cliff["same_doc"]):
        membership.setdefault((t, a), []).append(bool(same))
        membership.setdefault((t, b), []).append(bool(same))
    group = {}
    for key, flags in membership.items():
        if all(flags):
            group[key] = "within"
        elif not any(flags):
            group[key] = "cross"

    preds = pd.read_parquet(cfg.PREDICTIONS_PARQUET) if cfg.PREDICTIONS_PARQUET.exists() else None
    if preds is None:
        return {"error": "predictions_all.parquet missing; run 09_collect_metrics.py "
                         "without --no-parquet"}
    preds = preds.assign(
        grp=[group.get((t, n)) for t, n in zip(preds[cfg.TARGET_COL], preds[cfg.ID_COL])])

    out = {"n_within_molecules": sum(1 for v in group.values() if v == "within"),
           "n_cross_molecules": sum(1 for v in group.values() if v == "cross"),
           "arms": {}}
    for method, g in preds.groupby("method"):
        row = {}
        for label in ("within", "cross"):
            s = g[g["grp"] == label]
            row[f"rmse_{label}"] = (float(root_mean_squared_error(s["y_true"], s["y_pred"]))
                                    if len(s) > 30 else None)
            row[f"n_{label}"] = int(len(s))
        base = g[(g[cfg.CLIFF_COL] == 0)]
        row["rmse_noncliff"] = float(root_mean_squared_error(base["y_true"], base["y_pred"]))
        for label in ("within", "cross"):
            if row[f"rmse_{label}"] is not None:
                row[f"penalty_{label}"] = row[f"rmse_{label}"] - row["rmse_noncliff"]
        out["arms"][method] = row
    return out


def main() -> None:
    mol = pd.read_parquet(MOL_PARQUET)
    pairs = pd.read_parquet(PAIRS_PARQUET)

    a = section_a(mol)
    print("=== A. publications per dataset ===")
    print(a.sort_values("documents", ascending=False).to_string(
        index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nacross the benchmark: {a['documents'].sum():,} dataset-publication pairs, "
          f"median {a['documents'].median():.0f} publications per target, "
          f"range {a['documents'].min()}-{a['documents'].max()}")
    print(f"largest single publication supplies a median of "
          f"{a['largest_doc_share'].median():.1%} of a dataset's molecules")

    b = section_b(mol)
    print("\n=== B. pooling and disagreement ===")
    for k, v in b.items():
        print(f"  {k:36s} {v:.4g}" if isinstance(v, float) else f"  {k:36s} {v}")

    pairs = classify_pairs(pairs, mol)
    c, per_target = section_c(pairs)
    print("\n=== C. do cliff pairs span publications more than similar non-cliff pairs? ===")
    for k, v in c.items():
        print(f"  {k:40s} {v:.4g}" if isinstance(v, float) else f"  {k:40s} {v}")
    c_stable, _ = section_c(pairs, stable_only=True)
    print("\n  -- same, excluding scaffold-only pairs (RDKit-version-stable criteria) --")
    for k, v in c_stable.items():
        print(f"  {k:40s} {v:.4g}" if isinstance(v, float) else f"  {k:40s} {v}")

    d = section_d(pairs, mol)
    print("\n=== D. each arm's cliff penalty, within vs across publications ===")
    if "error" in d:
        print("  " + d["error"])
    else:
        print(f"  cliff molecules: {d['n_within_molecules']} within-publication, "
              f"{d['n_cross_molecules']} cross-publication")
        frame = pd.DataFrame(d["arms"]).T
        cols = [c for c in ["rmse_noncliff", "rmse_within", "rmse_cross",
                            "penalty_within", "penalty_cross", "n_within", "n_cross"]
                if c in frame.columns]
        print(frame[cols].to_string(float_format=lambda v: f"{v:.4f}"))

    cfg.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    a.to_csv(cfg.TABLE_DIR / "provenance.csv", index=False)
    per_target.to_csv(cfg.TABLE_DIR / "provenance_per_target.csv", index=False)
    json.dump({"pooling": b, "cliff_vs_control": c,
               "cliff_vs_control_stable": c_stable, "arms": d},
              open(cfg.TABLE_DIR / "provenance.json", "w"), indent=1)
    print(f"\nwrote {cfg.TABLE_DIR / 'provenance.csv'} and provenance.json")


if __name__ == "__main__":
    main()
