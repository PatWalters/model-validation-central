#!/usr/bin/env python
"""Step 4: every arm against Monroe + TabPFN 3, both data sets, one table.

Run after 02_collect_metrics.py and 03_report.py for both data sets. For each
arm and each endpoint x metric it takes the paired difference from the reference
over the 25 shared folds, and calls it a win, a loss or no call at p < 0.05.
Those are per-pair tests, uncorrected; the Tukey figures and tables are where
the multiple-comparison-corrected reading lives. This table is the fold-paired,
reference-centred view the page's question needs.

Three of the arms are three generations of one head on one representation --
TabPFN 3, 3.5 and 4 over the same frozen Monroe embedding -- so the table also
prints the progression endpoint by endpoint, and prices the generation gap
against the gap to the best fine-tuned model in the project.

A generation step of a few thousandths of R^2 is hard to read on its own, so the
same paired calls are also made between TabPFN 4 and TabICL, the in-context head
on this page that is not a TabPFN. That pair is the width of the family gap, and
it is what the generation steps are measured against.

The longer ruler is the representation. The same calls are made once more
against `molpair_global`, which is the reference's own head -- TabPFN 3 -- over a
frozen CheMeleon fingerprint instead of Monroe's embedding. `monroe` against it
changes the encoder and nothing else; `chemeleon` against it changes how the
same CheMeleon encoder is used, fine-tuned rather than read in context.

Writes results/arm_vs_reference.csv, results/v4_vs_tabicl.csv,
results/ref_vs_chemeleon.csv, results/version_progression.csv and
results/cost.csv, and prints the tallies the page quotes.

    python 04_version_summary.py
    ADME_SKIP=monroe_tabpfn4 python 04_version_summary.py   # before the API run finishes
"""

import pandas as pd
from scipy.stats import spearmanr, ttest_rel

import config as cfg

REFERENCE = cfg.MONROE_METHOD
# Everything the page compares with the reference, the floor included.
ARMS = [m for m in cfg.METHODS if m != REFERENCE]
# The three generations of one head, oldest first.
VERSIONS = [m for m in (cfg.MONROE_METHOD, cfg.MONROE35_METHOD, cfg.TABPFN4_METHOD)
            if m in cfg.METHODS]


def paired_rows(baseline: str = REFERENCE, arms: list[str] | None = None) -> pd.DataFrame:
    """Each arm against one baseline, paired on the 25 folds both of them saw."""
    arms = [a for a in (arms if arms is not None else ARMS) if a != baseline]
    rows = []
    for name in cfg.DATASETS:
        paths = cfg.paths(name)
        metrics = pd.read_csv(paths.fold_metrics)
        for endpoint in paths.dataset.targets:
            sub = metrics[metrics["endpoint"] == endpoint]
            for metric in cfg.METRICS:
                wide = sub.pivot_table(index=["repeat", "fold"], columns="method", values=metric)
                sign = 1 if cfg.METRIC_HIGHER_IS_BETTER[metric] else -1
                for arm in arms:
                    pair = wide[[arm, baseline]].dropna()
                    if len(pair) != cfg.N_REPEATS * cfg.N_SPLITS:
                        raise SystemExit(f"{name} {endpoint} {arm}: {len(pair)} folds, not 25")
                    gain = sign * (pair[arm] - pair[baseline])  # positive = arm better
                    p = ttest_rel(pair[arm], pair[baseline]).pvalue
                    call = "win" if p < 0.05 and gain.mean() > 0 else (
                        "loss" if p < 0.05 else "no call")
                    rows.append({
                        "dataset": paths.dataset.label, "endpoint": endpoint,
                        "metric": metric, "arm": arm, "baseline": baseline,
                        "arm_mean": pair[arm].mean(), "ref_mean": pair[baseline].mean(),
                        "gain": gain.mean(), "folds_won": int((gain > 0).sum()),
                        "p": p, "call": call,
                    })
    return pd.DataFrame(rows)


def progression() -> pd.DataFrame:
    """Mean R2 of each head generation per endpoint, and the step between them."""
    rows = []
    for name in cfg.DATASETS:
        paths = cfg.paths(name)
        metrics = pd.read_csv(paths.fold_metrics)
        for endpoint in paths.dataset.targets:
            sub = metrics[metrics["endpoint"] == endpoint]
            wide = sub.pivot_table(index=["repeat", "fold"], columns="method", values="r2")
            row = {"dataset": paths.dataset.label, "endpoint": endpoint}
            for arm in VERSIONS:
                row[arm] = wide[arm].mean()
            if cfg.TABPFN4_METHOD in VERSIONS:
                row["v3_to_v4"] = row[cfg.TABPFN4_METHOD] - row[cfg.MONROE_METHOD]
                if cfg.MONROE35_METHOD in VERSIONS:
                    row["v35_to_v4"] = row[cfg.TABPFN4_METHOD] - row[cfg.MONROE35_METHOD]
            if cfg.BIO_FT_METHOD in cfg.METHODS:
                row[cfg.BIO_FT_METHOD] = wide[cfg.BIO_FT_METHOD].mean()
                if cfg.TABPFN4_METHOD in VERSIONS:
                    row["v4_to_bio"] = row[cfg.BIO_FT_METHOD] - row[cfg.TABPFN4_METHOD]
            if cfg.MONROE_TABICL_METHOD in cfg.METHODS:
                row[cfg.MONROE_TABICL_METHOD] = wide[cfg.MONROE_TABICL_METHOD].mean()
                if cfg.TABPFN4_METHOD in VERSIONS:
                    row["icl_to_v4"] = (row[cfg.TABPFN4_METHOD]
                                        - row[cfg.MONROE_TABICL_METHOD])
            # The other pre-trained encoder, used both ways: the same head over
            # a different representation, and that representation fine-tuned.
            if cfg.CHEMELEON_PFN_METHOD in cfg.METHODS:
                row[cfg.CHEMELEON_PFN_METHOD] = wide[cfg.CHEMELEON_PFN_METHOD].mean()
                row["ref_over_chem_icl"] = (row[cfg.MONROE_METHOD]
                                            - row[cfg.CHEMELEON_PFN_METHOD])
            if cfg.CHEMELEON_METHOD in cfg.METHODS:
                row[cfg.CHEMELEON_METHOD] = wide[cfg.CHEMELEON_METHOD].mean()
                row["ref_over_chem_ft"] = (row[cfg.MONROE_METHOD]
                                           - row[cfg.CHEMELEON_METHOD])
                if cfg.CHEMELEON_PFN_METHOD in cfg.METHODS:
                    row["chem_ft_over_icl"] = (row[cfg.CHEMELEON_METHOD]
                                               - row[cfg.CHEMELEON_PFN_METHOD])
            if cfg.LGBM_METHOD in cfg.METHODS:
                row["ref_over_lgbm"] = row[cfg.MONROE_METHOD] - wide[cfg.LGBM_METHOD].mean()
            rows.append(row)
    return pd.DataFrame(rows)


def size_effect(prog: pd.DataFrame) -> pd.DataFrame:
    """Does the generation step track how little training data an endpoint has?

    An in-context model is handed the training rows at prediction time rather
    than fitted to them, so the obvious hypothesis about a newer checkpoint is
    that it helps most where there is least to go on. That is a claim about the
    correlation between the step and the fold's training-set size, and it is
    cheap to test because every fold's size is already recorded in timing.csv.
    """
    frames = []
    for name in cfg.DATASETS:
        path = cfg.paths(name).timing
        if not path.exists():
            continue
        t = pd.read_csv(path)
        t = t[t["method"] == cfg.TABPFN4_METHOD]
        if t.empty:
            continue
        g = t.groupby("endpoint")["n_fit"].mean().reset_index()
        g["dataset"] = cfg.DATASETS[name].label
        frames.append(g)
    if not frames:
        return pd.DataFrame()
    sizes = pd.concat(frames, ignore_index=True)
    return prog.merge(sizes, on=["dataset", "endpoint"], how="inner")


def cost() -> pd.DataFrame:
    """Wall clock and credits per fold for the arm fitted here."""
    frames = []
    for name in cfg.DATASETS:
        path = cfg.paths(name).timing
        if path.exists():
            t = pd.read_csv(path)
            t["dataset"] = cfg.DATASETS[name].label
            frames.append(t)
    if not frames:
        return pd.DataFrame()
    t = pd.concat(frames, ignore_index=True)
    agg = {"folds": ("seconds", "size"), "total_min": ("seconds", lambda s: s.sum() / 60),
           "median_s": ("seconds", "median"), "max_s": ("seconds", "max")}
    if "credits" in t:
        agg["credits"] = ("credits", "sum")
    return t.groupby(["dataset", "method"]).agg(**agg)


def main() -> None:
    table = paired_rows()
    out = cfg.PROJECT_DIR / "results" / "arm_vs_reference.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(f"wrote {out.relative_to(cfg.PROJECT_DIR)}\n")

    pd.set_option("display.width", 220)
    n_ep = sum(len(d.targets) for d in cfg.DATASETS.values())
    print(f"calls against {cfg.METHOD_LABELS[REFERENCE]}, "
          f"{n_ep} endpoints x {len(cfg.METRICS)} metrics = {n_ep * len(cfg.METRICS)} per arm")
    tally = pd.crosstab(table["arm"], table["call"]).reindex(
        index=ARMS, columns=["win", "no call", "loss"], fill_value=0)
    print(tally.to_string(), "\n")

    print("the same, by data set")
    print(pd.crosstab(table["arm"], [table["dataset"], table["call"]])
          .reindex(index=ARMS).to_string(), "\n")

    print("mean gain over the reference (positive = better), by metric")
    print(table.pivot_table(index="arm", columns=["dataset", "metric"], values="gain",
                            aggfunc="mean").reindex(ARMS).round(4).to_string(), "\n")

    if cfg.MONROE_TABICL_METHOD in cfg.METHODS and cfg.TABPFN4_METHOD in cfg.METHODS:
        family = paired_rows(baseline=cfg.MONROE_TABICL_METHOD,
                             arms=[cfg.TABPFN4_METHOD, cfg.MONROE_METHOD,
                                   cfg.MONROE35_METHOD])
        fam_out = cfg.PROJECT_DIR / "results" / "v4_vs_tabicl.csv"
        family.to_csv(fam_out, index=False)
        print(f"calls against {cfg.METHOD_LABELS[cfg.MONROE_TABICL_METHOD]} "
              f"-> {fam_out.relative_to(cfg.PROJECT_DIR)}")
        print(pd.crosstab(family["arm"], family["call"]).reindex(
            columns=["win", "no call", "loss"], fill_value=0).to_string(), "\n")

    if cfg.CHEMELEON_PFN_METHOD in cfg.METHODS:
        chem = paired_rows(baseline=cfg.CHEMELEON_PFN_METHOD,
                           arms=[cfg.MONROE_METHOD, cfg.TABPFN4_METHOD,
                                 cfg.CHEMELEON_METHOD])
        chem_out = cfg.PROJECT_DIR / "results" / "ref_vs_chemeleon.csv"
        chem.to_csv(chem_out, index=False)
        print(f"calls against {cfg.METHOD_LABELS[cfg.CHEMELEON_PFN_METHOD]} "
              f"-> {chem_out.relative_to(cfg.PROJECT_DIR)}")
        print(pd.crosstab(chem["arm"], chem["call"]).reindex(
            columns=["win", "no call", "loss"], fill_value=0).to_string(), "\n")

    prog = progression()
    prog_out = cfg.PROJECT_DIR / "results" / "version_progression.csv"
    prog.to_csv(prog_out, index=False)
    print(f"mean R2 by head generation, and the step between them "
          f"-> {prog_out.relative_to(cfg.PROJECT_DIR)}")
    print(prog.round(3).to_string(index=False), "\n")
    if "v3_to_v4" in prog:
        for col, label in (("v3_to_v4", "TabPFN 3 -> 4"),
                           ("v35_to_v4", "TabPFN 3.5 -> 4"),
                           ("icl_to_v4", "TabICL -> TabPFN 4"),
                           ("v4_to_bio", "TabPFN 4 -> Atom-JEPA-Bio"),
                           ("chem_ft_over_icl", "CheMeleon, tuned over frozen"),
                           ("ref_over_chem_ft", "Monroe over CheMeleon tuned"),
                           ("ref_over_chem_icl", "Monroe over CheMeleon frozen"),
                           ("ref_over_lgbm", "TabPFN 3 over LightGBM")):
            if col in prog:
                s = prog[col]
                print(f"  {label:<28} median {s.median():+.3f} R2, "
                      f"positive on {int((s > 0).sum())} of {len(s)} endpoints")
        print()

    sized = size_effect(prog)
    if not sized.empty and "v3_to_v4" in sized and len(sized) > 2:
        sized.to_csv(cfg.PROJECT_DIR / "results" / "size_effect.csv", index=False)
        print("does the generation step track training-set size?")
        for col, label in (("v3_to_v4", "TabPFN 3 -> 4"),
                           ("v4_to_bio", "TabPFN 4 -> Atom-JEPA-Bio")):
            if col not in sized:
                continue
            rho = spearmanr(sized["n_fit"], sized[col])
            print(f"  {label:<28} Spearman rho {rho.statistic:+.2f} "
                  f"(p = {rho.pvalue:.2f}) against mean training rows, "
                  f"n = {len(sized)} endpoints")
        small = sized.nsmallest(3, "n_fit")
        large = sized.nlargest(3, "n_fit")
        print(f"  three smallest endpoints ({', '.join(small['endpoint'])}): "
              f"median step {small['v3_to_v4'].median():+.3f}")
        print(f"  three largest  ({', '.join(large['endpoint'])}): "
              f"median step {large['v3_to_v4'].median():+.3f}\n")

    c = cost()
    if not c.empty:
        c.to_csv(cfg.PROJECT_DIR / "results" / "cost.csv")
        print("what the API arm cost, per data set")
        print(c.round(2).to_string())
        if "credits" in c:
            print(f"  {int(c['credits'].sum()):,} credits over "
                  f"{int(c['folds'].sum())} folds")


if __name__ == "__main__":
    main()
