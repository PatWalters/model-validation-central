#!/usr/bin/env python
"""Step 11: the numbers the report and the README make claims from.

Everything here is derived from results/fold_metrics.csv, the published table
and the two controls, and written to results/tables/ as JSON and CSV so the
page builder never recomputes a statistic and the README never quotes one that
no file holds.

Seven sections:

  bridge         the paper's own SVM on ECFP, three ways -- published, refitted
                 on the whole training set, and this study's 25-fold mean --
                 which decomposes the offset between the published scale and
                 ours into "everything except the folds" and "the folds"
  curation       what the later MoleculeACE curation changed, from step 0
  tiers          Tukey best-or-tied counts per arm and metric
  paired         every comparison in step 10, pooled over targets
  published      each fitted arm against the paper's 24 strategies: how many it
                 beats on the mean over targets, and where it would rank
  cliffs         the cliff penalty per arm, and whether any arm's penalty is
                 smaller than the paper's best strategy's
  drivers        what per-target performance tracks: training-set size, cliff
                 fraction, potency spread
  cost           folds fitted, wall clock, machines

    python 11_summary.py
"""

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

import config as cfg

OUT_JSON = cfg.TABLE_DIR / "summary_stats.json"


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not cfg.FOLD_METRICS_CSV.exists():
        raise SystemExit(f"{cfg.FOLD_METRICS_CSV} not found -- run 09_collect_metrics.py")
    metrics = pd.read_csv(cfg.FOLD_METRICS_CSV)
    metrics = metrics[metrics["method"].isin(cfg.METHODS)]
    published = (pd.read_csv(cfg.PUBLISHED_CSV) if cfg.PUBLISHED_CSV.exists()
                 else pd.DataFrame())
    return metrics, published


def complete_targets(metrics: pd.DataFrame) -> list[str]:
    """Targets where every arm has all 25 folds -- the ones claims are made on."""
    counts = metrics.pivot_table(index=cfg.TARGET_COL, columns="method", values="rmse",
                                 aggfunc="count")
    full = counts.reindex(columns=cfg.METHODS).fillna(0).eq(cfg.N_FOLD_MODELS).all(axis=1)
    return [t for t in cfg.TARGETS if t in full.index and full.loc[t]]


def per_target_means(metrics: pd.DataFrame, targets: list[str]) -> pd.DataFrame:
    part = metrics[metrics[cfg.TARGET_COL].isin(targets)]
    return part.groupby([cfg.TARGET_COL, "method"])[cfg.ALL_METRICS].mean().reset_index()


# --- 1. the bridge -------------------------------------------------------
def bridge(metrics: pd.DataFrame, published: pd.DataFrame, targets: list[str]) -> dict:
    """Published, full-training-set and 25-fold, for the paper's own best arm."""
    if published.empty:
        return {}
    pub = published[published["method"] == cfg.BRIDGE_PUBLISHED]
    full_path = cfg.RESULTS_DIR / "sensitivity" / "svm_full_train.csv"
    full = pd.read_csv(full_path) if full_path.exists() else None

    ours = (metrics[(metrics["method"] == cfg.SVM_METHOD)
                    & metrics[cfg.TARGET_COL].isin(targets)]
            .groupby(cfg.TARGET_COL)[cfg.ALL_METRICS].mean())

    out = {"targets": len(targets), "metrics": {}}
    rows = []
    for metric in cfg.PUBLISHED_METRICS:
        p = pub[pub["metric"] == metric].set_index(cfg.TARGET_COL)["value"].reindex(targets)
        o = ours[metric].reindex(targets)
        entry = {
            "published_mean": float(p.mean()),
            "folds_mean": float(o.mean()),
            "folds_minus_published_mean": float((o - p).mean()),
            "folds_minus_published_median": float((o - p).median()),
            "folds_minus_published_max_abs": float((o - p).abs().max()),
            "spearman_across_targets": float(spearmanr(o, p).statistic),
            "pearson_across_targets": float(np.corrcoef(o, p)[0, 1]),
        }
        if full is not None:
            f = full.set_index(cfg.TARGET_COL)[metric].reindex(targets)
            entry.update({
                "full_train_mean": float(f.mean()),
                # Everything except the fold protocol: library versions, the
                # descriptor implementation, the data as re-read here.
                "full_minus_published_mean": float((f - p).mean()),
                "full_minus_published_median": float((f - p).median()),
                "full_minus_published_max_abs": float((f - p).abs().max()),
                "full_minus_published_pearson": float(np.corrcoef(f, p)[0, 1]),
                # The cost of fitting each fold model on four fifths instead of all.
                "folds_minus_full_mean": float((o - f).mean()),
                "folds_minus_full_median": float((o - f).median()),
            })
            for target in targets:
                rows.append({cfg.TARGET_COL: target, "metric": metric,
                             "published": float(p[target]), "full_train": float(f[target]),
                             "folds": float(o[target])})
        out["metrics"][metric] = entry

    if rows:
        pd.DataFrame(rows).to_csv(cfg.TABLE_DIR / "bridge.csv", index=False)

    print("\n=== the bridge: the paper's SVM on ECFP, three ways ===")
    for metric, e in out["metrics"].items():
        print(f"  {cfg.METRIC_LABELS[metric]:<16} published {e['published_mean']:.4f}", end="")
        if "full_train_mean" in e:
            print(f"   whole training set {e['full_train_mean']:.4f} "
                  f"({e['full_minus_published_mean']:+.4f})", end="")
        print(f"   25 folds {e['folds_mean']:.4f} "
              f"({e['folds_minus_published_mean']:+.4f})")
    if "full_train_mean" in out["metrics"].get("rmse", {}):
        e = out["metrics"]["rmse"]
        print(f"\n  so of the {e['folds_minus_published_mean']:+.4f} RMSE offset between the "
              f"published numbers and this study's fold means,\n  "
              f"{e['full_minus_published_mean']:+.4f} is everything except the folds and "
              f"{e['folds_minus_full_mean']:+.4f} is the four-fifths training set.")
    return out


# --- 2. the curation -----------------------------------------------------
def curation() -> dict:
    if not cfg.CURATION_DRIFT_CSV.exists():
        return {}
    drift = pd.read_csv(cfg.CURATION_DRIFT_CSV).set_index("target")
    totals = drift.sum()
    out = {
        "split_moved": int(totals["split_moved"]),
        "cliff_added": int(totals["cliff_added"]),
        "cliff_removed": int(totals["cliff_removed"]),
        "y_changed": int(totals["y_changed"]),
        "molecules_added": int(totals["only_current"]),
        "molecules_removed": int(totals["only_paper"]),
        "targets_with_cliff_change": int(
            (drift[["cliff_added", "cliff_removed"]].sum(axis=1) > 0).sum()),
        "n_paper": int(totals["n_paper"]),
    }
    out["split_moved_pct"] = round(100 * out["split_moved"] / out["n_paper"], 1)
    print("\n=== the two curations ===")
    print(f"  the version shipped today moves {out['split_moved']:,} of {out['n_paper']:,} "
          f"molecules ({out['split_moved_pct']}%) across the train/test split,")
    print(f"  adds {out['cliff_added']:,} activity-cliff labels and removes "
          f"{out['cliff_removed']:,}, on {out['targets_with_cliff_change']} of 30 targets,")
    print(f"  and changes {out['y_changed']} potency values. The paper's own results table "
          "belongs to the older one, which is what this study ran on.")
    return out


# --- 3. the Tukey tiers --------------------------------------------------
def tiers(targets: list[str]) -> dict:
    path = cfg.TABLE_DIR / "tukey_counts.csv"
    if not path.exists():
        print("\n(no tukey_counts.csv -- run 10_report.py)")
        return {}
    counts = pd.read_csv(path)
    out = {"targets": len(targets), "per_method": {}}
    for method in cfg.METHODS:
        mine = counts[counts["method"] == method].set_index("metric")
        out["per_method"][method] = {
            m: {"best": int(mine.loc[m, "best"]), "tied": int(mine.loc[m, "tied"]),
                "best_or_tied": int(mine.loc[m, "best_or_tied"]),
                "alone_on_top": int(mine.loc[m, "best"])}
            for m in cfg.METRICS if m in mine.index
        }
        total = sum(v["best_or_tied"] for v in out["per_method"][method].values())
        out["per_method"][method]["total_best_or_tied"] = total

    n = len(targets) * len(cfg.METRICS)
    print(f"\n=== Tukey tiers: best or tied, of {n} target x metric calls ===")
    for method in cfg.METHODS:
        per = out["per_method"][method]
        detail = "  ".join(f"{m} {per[m]['best_or_tied']}" for m in cfg.METRICS if m in per)
        print(f"  {cfg.METHOD_LABELS[method]:<34} {per['total_best_or_tied']:>3}/{n}   {detail}")
    return out


# --- 4. the paired comparisons -------------------------------------------
def paired() -> dict:
    path = cfg.TABLE_DIR / "head_to_head.csv"
    if not path.exists():
        return {}
    table = pd.read_csv(path)
    pooled = table[table["scope"] == "pooled"]
    per_target = table[table["scope"] == "target"]

    out = {}
    print("\n=== paired comparisons, over targets ===")
    for _, r in pooled.iterrows():
        key = f"{r['challenger']}_vs_{r['comparator']}_{r['metric']}"
        mine = per_target[(per_target["metric"] == r["metric"])
                          & (per_target["comparator"] == r["comparator"])
                          & (per_target["challenger"] == r["challenger"])]
        higher = cfg.METRIC_HIGHER_IS_BETTER[r["metric"]]
        # A per-target call counts only where the fold-level paired test clears
        # 0.05, so "ahead" and "behind" are separations, not just sign flips.
        ahead = int((((mine["mean_diff"] > 0) == higher) & (mine["p"] < 0.05)).sum())
        behind = int((((mine["mean_diff"] > 0) != higher) & (mine["p"] < 0.05)).sum())
        out[key] = {
            "metric": r["metric"], "comparator": r["comparator"], "challenger": r["challenger"],
            "mean_diff": float(r["mean_diff"]), "p": float(r["p"]),
            "targets_ahead_on_mean": int(round(r["fold_win_rate"] * r["n_folds"])),
            "targets": int(r["n_folds"]),
            "targets_ahead_significant": ahead, "targets_behind_significant": behind,
            "no_call": int(len(mine)) - ahead - behind,
        }
    for metric in cfg.METRICS:
        print(f"\n  {cfg.METRIC_LABELS[metric]}")
        for key, v in out.items():
            if v["metric"] != metric:
                continue
            print(f"    {cfg.METHOD_LABELS[v['challenger']]:<34} vs "
                  f"{cfg.METHOD_LABELS[v['comparator']]:<34} "
                  f"{v['mean_diff']:+.4f}  p={v['p']:.1e}  "
                  f"ahead {v['targets_ahead_significant']}, "
                  f"no call {v['no_call']}, behind {v['targets_behind_significant']}")
    return out


# --- 5. against the paper's field ----------------------------------------
def against_published(metrics: pd.DataFrame, published: pd.DataFrame,
                      targets: list[str]) -> dict:
    """Each fitted arm against the paper's 24 strategies, on the mean over targets.

    An imported strategy is one number per target, so the only honest comparison
    is at the level of the mean over targets, and it carries the bridge's offset
    with it. Both are reported: the raw rank, and the rank after the offset the
    bridge measured is taken off the fitted arms.
    """
    if published.empty:
        return {}
    pub = published[published[cfg.TARGET_COL].isin(targets)]
    ours = per_target_means(metrics, targets)

    bridge_stats = bridge_cache.get("metrics", {})
    out = {}
    for metric in cfg.PUBLISHED_METRICS:
        field = pub[pub["metric"] == metric].groupby("method")["value"].mean()
        mine = ours.groupby("method")[metric].mean()
        offset = bridge_stats.get(metric, {}).get("folds_minus_full_mean", 0.0)

        entry = {"field_best": field.min(), "field_best_method": field.idxmin(),
                 "field_median": float(field.median()), "offset_applied": float(offset),
                 "arms": {}}
        for method in cfg.METHODS:
            if method not in mine.index:
                continue
            value = float(mine[method])
            # Lower is better for both published metrics.
            adjusted = value - offset
            entry["arms"][method] = {
                "mean": value,
                "beats_published": int((field > value).sum()),
                "of_published": int(len(field)),
                "rank": int((field < value).sum() + 1),
                "adjusted_mean": adjusted,
                "adjusted_beats_published": int((field > adjusted).sum()),
                "adjusted_rank": int((field < adjusted).sum() + 1),
            }
        out[metric] = entry

    print("\n=== against the paper's 24 published strategies ===")
    for metric, entry in out.items():
        print(f"\n  {cfg.METRIC_LABELS[metric]}: the paper's best is "
              f"{entry['field_best_method'].replace(cfg.PUBLISHED_PREFIX, '')} at "
              f"{entry['field_best']:.4f}, its median strategy {entry['field_median']:.4f}")
        print(f"  (fold protocol costs {entry['offset_applied']:+.4f}; both the raw and the "
              "offset-corrected rank are shown)")
        for method, a in entry["arms"].items():
            print(f"    {cfg.METHOD_LABELS[method]:<34} {a['mean']:.4f}  beats "
                  f"{a['beats_published']}/{a['of_published']}, rank {a['rank']}"
                  f"   | corrected {a['adjusted_mean']:.4f}, beats "
                  f"{a['adjusted_beats_published']}, rank {a['adjusted_rank']}")
    return out


# --- 6. the cliffs -------------------------------------------------------
def cliffs(metrics: pd.DataFrame, targets: list[str]) -> dict:
    """The cliff penalty per arm, and whether any arm shrinks it.

    The paper's question is not only who has the lowest RMSE_cliff but whether
    anything is actually better *at cliffs* rather than better everywhere. The
    penalty -- RMSE_cliff minus RMSE_noncliff on the same test set -- is what
    separates those, and it is compared between arms paired by target.
    """
    per_target = per_target_means(metrics, targets)
    per_target["penalty"] = per_target["rmse_cliff"] - per_target["rmse_noncliff"]

    out = {"targets": len(targets), "per_method": {}}
    for method in cfg.METHODS:
        mine = per_target[per_target["method"] == method]
        if mine.empty:
            continue
        out["per_method"][method] = {
            "rmse_cliff": float(mine["rmse_cliff"].mean()),
            "rmse_noncliff": float(mine["rmse_noncliff"].mean()),
            "penalty_mean": float(mine["penalty"].mean()),
            "penalty_median": float(mine["penalty"].median()),
            "penalty_min": float(mine["penalty"].min()),
            "penalty_max": float(mine["penalty"].max()),
            "targets_penalty_positive": int((mine["penalty"] > 0).sum()),
        }

    wide = per_target.pivot(index=cfg.TARGET_COL, columns="method", values="penalty")
    out["penalty_vs_bridge"] = {}
    for method in cfg.METHODS:
        if method == cfg.SVM_METHOD or method not in wide.columns:
            continue
        diff = (wide[method] - wide[cfg.SVM_METHOD]).dropna()
        if diff.empty:
            continue
        out["penalty_vs_bridge"][method] = {
            "mean_diff": float(diff.mean()),
            "p": float(wilcoxon(diff).pvalue),
            "targets_smaller": int((diff < 0).sum()),
            "targets": int(len(diff)),
        }

    print("\n=== the cliff penalty: RMSE_cliff minus RMSE_noncliff ===")
    for method, v in out["per_method"].items():
        print(f"  {cfg.METHOD_LABELS[method]:<34} cliff {v['rmse_cliff']:.3f}  "
              f"non-cliff {v['rmse_noncliff']:.3f}  penalty {v['penalty_mean']:+.3f}  "
              f"positive on {v['targets_penalty_positive']}/{out['targets']} targets")
    if out["penalty_vs_bridge"]:
        print(f"\n  against {cfg.METHOD_LABELS[cfg.SVM_METHOD]}, paired by target:")
        for method, v in out["penalty_vs_bridge"].items():
            verdict = ("smaller" if v["mean_diff"] < 0 else "larger")
            print(f"    {cfg.METHOD_LABELS[method]:<34} {v['mean_diff']:+.4f} ({verdict}), "
                  f"p={v['p']:.2e}, smaller on {v['targets_smaller']}/{v['targets']}")
    return out


# --- 7. what drives per-target performance -------------------------------
def drivers(metrics: pd.DataFrame, targets: list[str]) -> dict:
    """What a target's difficulty tracks, per arm.

    If an arm's advantage were only an effect of training-set size, or only of
    how many cliffs a target has, that would show up here.
    """
    datasets = pd.read_csv(cfg.TABLE_DIR / "datasets.csv").set_index("target")
    per_target = per_target_means(metrics, targets).set_index([cfg.TARGET_COL, "method"])

    features = {
        "n_train": datasets["n_train"],
        "pct_cliff": datasets["pct_cliff"],
        "potency_range": datasets["y_max"] - datasets["y_min"],
    }
    out = {}
    for method in cfg.METHODS:
        values = per_target.xs(method, level="method", drop_level=True)
        if values.empty:
            continue
        out[method] = {}
        for name, series in features.items():
            x = series.reindex(values.index)
            for metric in ("rmse", "rmse_cliff"):
                rho = spearmanr(x, values[metric])
                out[method][f"{name}_vs_{metric}"] = {
                    "spearman": float(rho.statistic), "p": float(rho.pvalue)}

    print("\n=== what per-target RMSE_cliff tracks (Spearman over targets) ===")
    for method, v in out.items():
        bits = "  ".join(
            f"{name} {v[f'{name}_vs_rmse_cliff']['spearman']:+.2f}" for name in features)
        print(f"  {cfg.METHOD_LABELS[method]:<34} {bits}")
    return out


# --- 8. cost -------------------------------------------------------------
def cost(metrics: pd.DataFrame) -> dict:
    out = {"fold_models": {}, "targets_complete": len(complete_targets(metrics))}
    for method in cfg.METHODS:
        out["fold_models"][method] = int((metrics["method"] == method).sum())
    out["fold_models_total"] = int(sum(out["fold_models"].values()))

    if cfg.DIAGNOSTICS_CSV.exists():
        diag = pd.read_csv(cfg.DIAGNOSTICS_CSV)
        out["wall_clock"] = {}
        for method, d in diag.groupby("method"):
            entry = {
                "folds": int(len(d)),
                "hours": float(d["seconds"].sum() / 3600),
                "median_minutes": float(d["seconds"].median() / 60),
                "hosts": sorted(d["host"].unique().tolist()),
            }
            if "best_epoch" in d and d["best_epoch"].notna().any():
                entry["median_best_epoch"] = float(d["best_epoch"].median())
            if "gpu" in d:
                entry["gpus"] = sorted(set(d["gpu"].dropna()))
            out["wall_clock"][method] = entry

        print("\n=== cost ===")
        for method, v in out["wall_clock"].items():
            print(f"  {cfg.METHOD_LABELS.get(method, method):<34} {v['folds']:>3} folds, "
                  f"{v['hours']:5.1f} h, median {v['median_minutes']:.1f} min/fold, "
                  f"{', '.join(v['hosts'])}")
    print(f"\n  {out['fold_models_total']:,} fold models scored, "
          f"{out['targets_complete']}/{len(cfg.TARGETS)} targets complete on every arm")
    return out


bridge_cache: dict = {}


def main() -> None:
    cfg.ensure_dirs()
    metrics, published = load()
    targets = complete_targets(metrics)
    if not targets:
        raise SystemExit("no target has all 25 folds on every arm yet")
    print(f"{len(targets)} of {len(cfg.TARGETS)} targets complete on all "
          f"{len(cfg.METHODS)} arms")

    global bridge_cache
    bridge_cache = bridge(metrics, published, targets)

    stats = {
        "targets": targets,
        "n_targets": len(targets),
        "methods": cfg.METHODS,
        "bridge": bridge_cache,
        "curation": curation(),
        "tiers": tiers(targets),
        "paired": paired(),
        "against_published": against_published(metrics, published, targets),
        "cliffs": cliffs(metrics, targets),
        "drivers": drivers(metrics, targets),
        "cost": cost(metrics),
    }

    OUT_JSON.write_text(json.dumps(stats, indent=1, default=float))
    print(f"\nwrote {OUT_JSON.relative_to(cfg.PROJECT_DIR)}")


if __name__ == "__main__":
    main()
