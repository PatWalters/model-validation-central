#!/usr/bin/env python
"""Step 10: the figures and tables of the comparison.

Follows "Even More Thoughts on ML Method Comparisons"
(https://practicalcheminformatics.blogspot.com/2025/03/even-more-thoughts-on-ml-method.html):
the unit of comparison is the distribution of a metric over the 25 folds, not a
single number, and "is this method actually better?" is answered by a test that
corrects for multiple comparisons rather than by bolding the largest value.

Thirty targets rather than a handful of endpoints changes what the figures have
to do. A per-target panel grid is still drawn, because the per-target Tukey call
is what the protocol rests on, but the figures a reader looks at first are the
ones that aggregate over targets -- which is also how the paper itself reports
RMSE_cliff.

Writes to results/figures and results/tables:

  across_targets_<metric>.png  each arm's 30 per-target means, as a strip over a
                               box -- the headline view, the paper's Figure 3a
  tukey_<metric>.png           Tukey HSD against the best arm, one panel per target
  boxplot_<metric>.png         fold distributions per target and arm
  cliff_gap.png                RMSE_cliff against RMSE per arm and target, with
                               the parity line -- the paper's Figure 3c
  cliff_penalty.png            RMSE_cliff minus RMSE_noncliff per arm: what the
                               cliff molecules alone cost, which the paper's two
                               published metrics cannot separate
  vs_published.png             every arm here and all 24 published strategies on
                               one ranked axis of mean RMSE_cliff
  bridge.png                   the re-run SVM against its published self, per
                               target, with the full-training-set control
  summary.csv / summary.md     mean +/- sd per target x arm x metric, annotated
                               with the Tukey grouping (best / equivalent / worse)
  head_to_head.csv             mean difference, fold win rate and paired p value
  tukey_counts.csv             how often each arm is best or tied, per metric

    python 10_report.py
    python 10_report.py --metric rmse_cliff     # one metric's figures only
"""

import argparse
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import wilcoxon

import config as cfg
from model_comparison import best_method, make_tukey_plot, paired_test, tukey_groups

# The questions worth asking, each as (comparator, challenger). The first four
# ask what each modern method buys over the paper's own best strategy, which is
# the study's question. The last two put the three modern arms against each
# other on the axis the paper cared about.
COMPARISONS = [
    (cfg.SVM_METHOD, cfg.CHEMELEON_METHOD),
    (cfg.SVM_METHOD, cfg.MONROE_METHOD),
    (cfg.SVM_METHOD, cfg.FT_METHOD),
    (cfg.LGBM_METHOD, cfg.SVM_METHOD),
    (cfg.CHEMELEON_METHOD, cfg.FT_METHOD),
    (cfg.MONROE_METHOD, cfg.FT_METHOD),
]

PALETTE = {
    cfg.LGBM_METHOD: "#4C72B0",
    # The paper's own arm is grey: it is the reference the others are read
    # against, not a competitor with a colour of its own.
    cfg.SVM_METHOD: "#8C8C8C",
    cfg.CHEMELEON_METHOD: "#55A868",
    cfg.MONROE_METHOD: "#937860",
    cfg.FT_METHOD: "#6A3D9A",
}
PUBLISHED_COLOUR = "#C7C7C7"

# Thirty targets go in a 5 x 6 grid.
N_COLS = 5
PANEL_SIZE = (17 / 3, 14 / 3)
TUKEY_PAD_IN = PANEL_SIZE[1] - 0.5 * 7
TUKEY_ROW_H_IN = 0.5


def tukey_panel_size() -> tuple[float, float]:
    return PANEL_SIZE[0], TUKEY_PAD_IN + TUKEY_ROW_H_IN * len(cfg.METHODS)


def load_metrics() -> pd.DataFrame:
    if not cfg.FOLD_METRICS_CSV.exists():
        raise SystemExit(f"{cfg.FOLD_METRICS_CSV} not found -- run 09_collect_metrics.py first")
    df = pd.read_csv(cfg.FOLD_METRICS_CSV)
    unknown = sorted(set(df["method"]) - set(cfg.ALL_METHODS))
    if unknown:
        raise SystemExit(f"unexpected methods in {cfg.FOLD_METRICS_CSV.name}: {unknown}")
    df = df[df["method"].isin(cfg.METHODS)].copy()
    df["fold_id"] = "r" + df["repeat"].astype(str) + "f" + df["fold"].astype(str)
    return df


def usable(metrics: pd.DataFrame, min_folds: int) -> tuple[pd.DataFrame, list[str]]:
    """Keep the targets where every arm has the same folds.

    Restricting to the folds every arm has keeps the comparison paired and the
    Tukey design balanced while a sweep is still running. With a complete sweep
    this is a no-op.
    """
    keep, targets = [], []
    for target in cfg.TARGETS:
        part = metrics[metrics[cfg.TARGET_COL] == target]
        per_method = part.groupby("method")["fold_id"].apply(set)
        if len(per_method) < len(cfg.METHODS):
            continue
        shared = set.intersection(*per_method)
        if len(shared) < min_folds:
            continue
        keep.append(part[part["fold_id"].isin(shared)])
        targets.append(target)

    if not targets:
        raise SystemExit(
            f"no target has all {len(cfg.METHODS)} arms with at least {min_folds} shared "
            "folds yet -- the sweep is still running"
        )
    if len(targets) < len(cfg.TARGETS):
        print(f"{len(targets)} of {len(cfg.TARGETS)} targets have every arm; the rest are "
              "left out of the figures")
    return pd.concat(keep, ignore_index=True), targets


def panel_grid(targets: list[str], figsize=None):
    rows = (len(targets) + N_COLS - 1) // N_COLS
    size = figsize or PANEL_SIZE
    fig, axes = plt.subplots(rows, N_COLS, figsize=(size[0] * N_COLS, size[1] * rows),
                             squeeze=False)
    return fig, axes.flatten()


def save(fig, name: str, reserve_title: bool = False, h_pad: float = None) -> None:
    fig.tight_layout(rect=(0, 0, 1, 0.97) if reserve_title else None, h_pad=h_pad)
    path = cfg.FIGURE_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {path.relative_to(cfg.PROJECT_DIR)}")


def labels_for(methods: list[str]) -> list[str]:
    return [cfg.METHOD_LABELS[m] for m in methods]


# --- the headline view ---------------------------------------------------
def across_targets(metrics: pd.DataFrame, targets: list[str], metric: str) -> None:
    """Each arm's 30 per-target means, as a strip over a box.

    One point per target, so the spread is across targets rather than across
    folds: the question this answers is how an arm does on the collection, which
    is what the paper's own Figure 3a shows for RMSE_cliff.
    """
    per_target = (
        metrics.groupby([cfg.TARGET_COL, "method"])[metric].mean().reset_index()
    )
    order = (
        per_target.groupby("method")[metric].mean()
        .sort_values(ascending=not cfg.METRIC_HIGHER_IS_BETTER[metric])
        .index.tolist()
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=per_target, x=metric, y="method", order=order, ax=ax,
                palette=PALETTE, showfliers=False, width=0.6, boxprops={"alpha": 0.55})
    sns.stripplot(data=per_target, x=metric, y="method", order=order, ax=ax,
                  color="#333333", size=3.5, alpha=0.8, jitter=0.22)
    ax.set_yticklabels(labels_for(order))
    ax.set_xlabel(cfg.METRIC_LABELS[metric])
    ax.set_ylabel("")
    ax.set_title(f"{cfg.METRIC_LABELS[metric]} over {len(targets)} targets\n"
                 "one point per target, the mean of its 25 folds", fontsize=11)
    ax.grid(axis="x", alpha=0.3)
    save(fig, f"across_targets_{metric}.png")


def cliff_gap(metrics: pd.DataFrame, targets: list[str]) -> None:
    """RMSE_cliff against RMSE, per arm and target -- the paper's Figure 3c.

    Every point above the parity line is a target where the cliff molecules are
    harder than the rest, which is the paper's central observation. What the
    figure adds here is whether the modern arms sit closer to the line.
    """
    per_target = (
        metrics.groupby([cfg.TARGET_COL, "method"])[["rmse", "rmse_cliff"]]
        .mean().reset_index()
    )
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    lo = min(per_target["rmse"].min(), per_target["rmse_cliff"].min()) - 0.05
    hi = max(per_target["rmse"].max(), per_target["rmse_cliff"].max()) + 0.05
    ax.plot([lo, hi], [lo, hi], color="#333333", ls="--", lw=1, zorder=1,
            label="RMSE$_{cliff}$ = RMSE")
    for method in cfg.METHODS:
        part = per_target[per_target["method"] == method]
        ax.scatter(part["rmse"], part["rmse_cliff"], s=26, alpha=0.8,
                   color=PALETTE[method], label=cfg.METHOD_LABELS[method], zorder=2)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("RMSE, all test molecules")
    ax.set_ylabel("RMSE$_{cliff}$, activity-cliff test molecules")
    ax.set_title(f"Activity cliffs cost every arm\n{len(targets)} targets, "
                 "each arm's mean over 25 folds", fontsize=11)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    save(fig, "cliff_gap.png")


def cliff_penalty(metrics: pd.DataFrame, targets: list[str]) -> None:
    """RMSE_cliff minus RMSE_noncliff, per arm.

    The paper publishes RMSE and RMSE_cliff, and RMSE contains the cliff
    molecules, so the difference between them understates the penalty. Against
    the non-cliff molecules instead, this is what the cliff molecules alone cost
    -- and an arm could lead on RMSE_cliff either by being good on cliffs or by
    being good on everything.
    """
    per_target = (
        metrics.groupby([cfg.TARGET_COL, "method"])[["rmse_cliff", "rmse_noncliff"]]
        .mean().reset_index()
    )
    per_target["penalty"] = per_target["rmse_cliff"] - per_target["rmse_noncliff"]
    order = per_target.groupby("method")["penalty"].mean().sort_values().index.tolist()

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=per_target, x="penalty", y="method", order=order, ax=ax,
                palette=PALETTE, showfliers=False, width=0.6, boxprops={"alpha": 0.55})
    sns.stripplot(data=per_target, x="penalty", y="method", order=order, ax=ax,
                  color="#333333", size=3.5, alpha=0.8, jitter=0.22)
    ax.axvline(0, color="#333333", ls="--", lw=1)
    ax.set_yticklabels(labels_for(order))
    ax.set_xlabel("RMSE$_{cliff}$ $-$ RMSE$_{non-cliff}$  (pKi / pEC$_{50}$ units)")
    ax.set_ylabel("")
    ax.set_title(f"What the activity cliffs alone cost\n{len(targets)} targets, "
                 "one point each; zero means cliffs are no harder", fontsize=11)
    ax.grid(axis="x", alpha=0.3)
    save(fig, "cliff_penalty.png")


def vs_published(metrics: pd.DataFrame, targets: list[str], metric: str) -> None:
    """Every arm here and all 24 published strategies on one ranked axis.

    The imported strategies are one number per target, so what is comparable
    between them and the arms fitted here is the mean over targets. They are
    drawn in grey and labelled `pub_`, and the bridge arm is drawn in both
    guises so the offset between the two scales is visible on the figure rather
    than only in the text.
    """
    if not cfg.PUBLISHED_CSV.exists():
        print(f"  {cfg.PUBLISHED_CSV.name} not found, skipping vs_published")
        return
    published = pd.read_csv(cfg.PUBLISHED_CSV)
    published = published[(published["metric"] == metric)
                          & published[cfg.TARGET_COL].isin(targets)]
    if published.empty:
        print(f"  no published values for {metric}, skipping vs_published")
        return

    ours = (
        metrics.groupby([cfg.TARGET_COL, "method"])[metric].mean()
        .reset_index().groupby("method")[metric].agg(["mean", "sem"])
    )
    theirs = published.groupby("method")["value"].agg(["mean", "sem"])
    both = pd.concat([ours, theirs]).sort_values("mean",
                                                 ascending=cfg.METRIC_HIGHER_IS_BETTER[metric])

    colours = [PALETTE.get(m, PUBLISHED_COLOUR) for m in both.index]
    names = [cfg.METHOD_LABELS.get(m, m.replace(cfg.PUBLISHED_PREFIX, "")) for m in both.index]
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(both) + 1.6))
    ax.barh(range(len(both)), both["mean"], xerr=both["sem"], color=colours,
            edgecolor="#555555", linewidth=0.5, error_kw={"lw": 0.8, "ecolor": "#555555"})
    ax.set_yticks(range(len(both)))
    ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(f"{cfg.METRIC_LABELS[metric]}, mean over {len(targets)} targets "
                  "($\\pm$ s.e.m.)")
    ax.set_title(f"{cfg.METRIC_LABELS[metric]}: the arms fitted here against the "
                 f"paper's 24 strategies\ngrey bars are the paper's published numbers, "
                 "not re-run", fontsize=11)
    ax.grid(axis="x", alpha=0.3)
    ax.set_xlim(left=min(both["mean"].min() - 0.08, 0.4))
    save(fig, f"vs_published_{metric}.png")


def bridge(metrics: pd.DataFrame, targets: list[str]) -> None:
    """The re-run SVM against its published self, per target.

    Three numbers per target: the paper's published value, the same model fitted
    here on the whole training set, and this study's 25-fold mean. The first gap
    is everything except the folds; the second is the folds. Without this the
    imported arms could not be read against the fitted ones at all.
    """
    if not cfg.PUBLISHED_CSV.exists():
        print("  no published metrics, skipping bridge")
        return
    published = pd.read_csv(cfg.PUBLISHED_CSV)
    published = published[published["method"] == cfg.BRIDGE_PUBLISHED]
    full_path = cfg.RESULTS_DIR / "sensitivity" / "svm_full_train.csv"
    full = pd.read_csv(full_path) if full_path.exists() else None

    fig, axes = plt.subplots(1, len(cfg.PUBLISHED_METRICS),
                             figsize=(5.6 * len(cfg.PUBLISHED_METRICS), 5.4), squeeze=False)
    for ax, metric in zip(axes.flatten(), cfg.PUBLISHED_METRICS):
        pub = published[published["metric"] == metric].set_index(cfg.TARGET_COL)["value"]
        folds = (metrics[metrics["method"] == cfg.SVM_METHOD]
                 .groupby(cfg.TARGET_COL)[metric].mean())
        shared = [t for t in targets if t in pub.index and t in folds.index]

        lo = min(pub.loc[shared].min(), folds.loc[shared].min()) - 0.04
        hi = max(pub.loc[shared].max(), folds.loc[shared].max()) + 0.04
        if full is not None:
            series = full.set_index(cfg.TARGET_COL)[metric]
            lo, hi = min(lo, series.loc[shared].min() - 0.04), max(hi, series.loc[shared].max() + 0.04)
            ax.scatter(pub.loc[shared], series.loc[shared], s=30, color="#B5452A",
                       alpha=0.85, label="fitted here, whole training set")
        ax.plot([lo, hi], [lo, hi], color="#333333", ls="--", lw=1)
        ax.scatter(pub.loc[shared], folds.loc[shared], s=30, color=PALETTE[cfg.SVM_METHOD],
                   alpha=0.85, label="fitted here, mean of 25 folds")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(f"published {cfg.METRIC_LABELS[metric]}")
        ax.set_ylabel(f"{cfg.METRIC_LABELS[metric]} fitted here")
        ax.set_title(cfg.METRIC_LABELS[metric], fontsize=11)
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(alpha=0.3)
    fig.suptitle("The bridge: the paper's own SVM on ECFP, published and re-run\n"
                 "one point per target", fontsize=12)
    save(fig, "bridge.png", reserve_title=True)


# --- the per-target views ------------------------------------------------
def boxplots(metrics: pd.DataFrame, targets: list[str], metric: str) -> None:
    fig, axes = panel_grid(targets)
    for ax, target in zip(axes, targets):
        part = metrics[metrics[cfg.TARGET_COL] == target]
        sns.boxplot(data=part, x="method", y=metric, order=cfg.METHODS, ax=ax,
                    palette=PALETTE, showfliers=False, width=0.65)
        sns.stripplot(data=part, x="method", y=metric, order=cfg.METHODS, ax=ax,
                      color="#333333", size=2, alpha=0.5)
        ax.set_title(f"{cfg.TARGET_LABEL[target]} ({cfg.TARGET_CLASS[target]})", fontsize=10)
        ax.set_xlabel("")
        ax.set_ylabel(cfg.METRIC_LABELS[metric] if ax in axes[::N_COLS] else "")
        ax.set_xticks(range(len(cfg.METHODS)))
        ax.set_xticklabels([cfg.METHOD_LABELS[m].split(" + ")[0].split(" (")[0]
                            for m in cfg.METHODS], rotation=40, ha="right", fontsize=7)
        ax.grid(axis="y", alpha=0.3)
    for ax in axes[len(targets):]:
        ax.set_visible(False)
    fig.suptitle(f"{cfg.METRIC_LABELS[metric]} over 25 folds, per target", fontsize=14)
    save(fig, f"boxplot_{metric}.png", reserve_title=True)


def tukey_figures(metrics: pd.DataFrame, targets: list[str], metric: str) -> pd.DataFrame:
    """Tukey HSD against the best arm, one panel per target.

    Returns the per-target grouping, which the summary table annotates and
    tukey_counts.csv totals: how often each arm is on top, and how often it
    cannot be told apart from the arm that is.
    """
    higher = cfg.METRIC_HIGHER_IS_BETTER[metric]
    fig, axes = panel_grid(targets, figsize=tukey_panel_size())
    rows = []
    # The arms are the same five in every panel, so their names are drawn once
    # per row and the x label once per column. Repeating them in all 30 panels
    # is what used to make the long labels overrun their neighbours.
    last_row_start = ((len(targets) - 1) // N_COLS) * N_COLS
    for i, (ax, target) in enumerate(zip(axes, targets)):
        part = metrics[metrics[cfg.TARGET_COL] == target]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            make_tukey_plot(part, metric, higher_is_better=higher, ax=ax,
                            title=f"{cfg.TARGET_LABEL[target]} ({cfg.TARGET_CLASS[target]})",
                            xlabel=cfg.METRIC_LABELS[metric])
            groups = tukey_groups(part, metric, higher_is_better=higher)
        if i % N_COLS == 0:
            ax.set_yticklabels([cfg.METHOD_LABELS.get(t.get_text(), t.get_text())
                                for t in ax.get_yticklabels()], fontsize=9)
        else:
            ax.set_yticklabels([])
        if i < last_row_start:
            ax.set_xlabel("")
        for method, group in groups.items():
            rows.append({cfg.TARGET_COL: target, "method": method, "metric": metric,
                         "tukey_group": group})
    for ax in axes[len(targets):]:
        ax.set_visible(False)
    # statsmodels' plot_simultaneous calls fig.set_size_inches((10, 6)) on the
    # figure it is handed, once per panel, so the grid arrives here at 10 x 6
    # whatever panel_grid asked for. Put the intended size back before saving.
    panel_w, panel_h = tukey_panel_size()
    n_rows = (len(targets) + N_COLS - 1) // N_COLS
    fig.set_size_inches(panel_w * N_COLS, panel_h * n_rows)
    fig.suptitle(f"Tukey HSD on {cfg.METRIC_LABELS[metric]}, per target\n"
                 "blue is the best arm, grey an arm it cannot be distinguished from, "
                 "red one that is significantly worse", fontsize=14)
    save(fig, f"tukey_{metric}.png", reserve_title=True)
    return pd.DataFrame(rows)


# --- the tables ----------------------------------------------------------
def summary_table(metrics: pd.DataFrame, targets: list[str], groups: pd.DataFrame) -> pd.DataFrame:
    """Mean +/- sd per target x arm x metric, annotated with the Tukey grouping."""
    rows = []
    for target in targets:
        for method in cfg.METHODS:
            part = metrics[(metrics[cfg.TARGET_COL] == target) & (metrics["method"] == method)]
            row = {cfg.TARGET_COL: target, "abbrev": cfg.TARGET_LABEL[target],
                   "class": cfg.TARGET_CLASS[target], "method": method,
                   "n_folds": len(part)}
            for metric in cfg.ALL_METRICS:
                row[f"{metric}_mean"] = part[metric].mean()
                row[f"{metric}_std"] = part[metric].std()
                match = groups[(groups[cfg.TARGET_COL] == target)
                               & (groups["method"] == method)
                               & (groups["metric"] == metric)]
                row[f"{metric}_tukey"] = match["tukey_group"].iloc[0] if len(match) else ""
            rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(cfg.TABLE_DIR / "summary.csv", index=False)

    lines = [f"# {cfg.METRIC_LABELS[m]}" for m in []]
    for metric in cfg.METRICS:
        wide = summary.pivot(index="abbrev", columns="method", values=f"{metric}_mean")
        sd = summary.pivot(index="abbrev", columns="method", values=f"{metric}_std")
        tuk = summary.pivot(index="abbrev", columns="method", values=f"{metric}_tukey")
        order = [cfg.TARGET_LABEL[t] for t in targets]
        shown = pd.DataFrame(index=order)
        for method in cfg.METHODS:
            mark = {"best": "**", "equivalent": "*", "worse": ""}
            shown[cfg.METHOD_LABELS[method]] = [
                f"{mark[tuk.loc[a, method]]}{wide.loc[a, method]:.3f}"
                f"{mark[tuk.loc[a, method]]} ± {sd.loc[a, method]:.3f}"
                if tuk.loc[a, method] in mark else f"{wide.loc[a, method]:.3f}"
                for a in order
            ]
        lines.append(f"\n## {cfg.METRIC_LABELS[metric]}\n")
        lines.append("**bold** is best after Tukey HSD, *italic* cannot be "
                     "distinguished from it.\n")
        lines.append(shown.to_markdown())
    (cfg.TABLE_DIR / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"  wrote {(cfg.TABLE_DIR / 'summary.csv').relative_to(cfg.PROJECT_DIR)} and "
          "summary.md")
    return summary


def tukey_counts(groups: pd.DataFrame, targets: list[str]) -> pd.DataFrame:
    """How often each arm is best, or tied with the best, per metric."""
    counts = []
    for metric in cfg.METRICS:
        part = groups[groups["metric"] == metric]
        for method in cfg.METHODS:
            mine = part[part["method"] == method]
            counts.append({
                "metric": metric, "method": method,
                "best": int((mine["tukey_group"] == "best").sum()),
                "tied": int((mine["tukey_group"] == "equivalent").sum()),
                "worse": int((mine["tukey_group"] == "worse").sum()),
            })
    table = pd.DataFrame(counts)
    table["best_or_tied"] = table["best"] + table["tied"]
    table.to_csv(cfg.TABLE_DIR / "tukey_counts.csv", index=False)
    print(f"  wrote {(cfg.TABLE_DIR / 'tukey_counts.csv').relative_to(cfg.PROJECT_DIR)}")

    print(f"\nbest or tied, of {len(targets)} targets:")
    wide = table.pivot(index="method", columns="metric", values="best_or_tied")
    print(wide.reindex(index=cfg.METHODS, columns=cfg.METRICS).to_string())
    return table


def head_to_head(metrics: pd.DataFrame, targets: list[str]) -> pd.DataFrame:
    """Paired comparisons, per target and pooled over targets.

    Per target the folds are the pairing, as everywhere else in this repository.
    Pooled over targets, the pairing is the target: a signed-rank test over the
    30 per-target mean differences, which is the level the paper's own claims
    are made at.
    """
    rows = []
    for metric in cfg.METRICS:
        for left, right in COMPARISONS:
            per_target = []
            for target in targets:
                part = metrics[metrics[cfg.TARGET_COL] == target]
                if not {left, right} <= set(part["method"]):
                    continue
                diff, p = paired_test(part, metric, left, right)
                wide = part.pivot(index="fold_id", columns="method", values=metric)
                better = ((wide[right] > wide[left]) if cfg.METRIC_HIGHER_IS_BETTER[metric]
                          else (wide[right] < wide[left]))
                rows.append({
                    "metric": metric, "comparator": left, "challenger": right,
                    cfg.TARGET_COL: target, "scope": "target",
                    "mean_diff": diff, "p": p, "fold_win_rate": float(better.mean()),
                    "n_folds": len(wide),
                })
                per_target.append(diff)

            if len(per_target) > 1:
                stat = wilcoxon(per_target)
                # `per_target` holds challenger minus comparator. The challenger
                # won that target when the difference runs the way the metric
                # does: positive for R2, negative for the three error metrics.
                higher = cfg.METRIC_HIGHER_IS_BETTER[metric]
                wins = [(d > 0) == higher for d in per_target]
                rows.append({
                    "metric": metric, "comparator": left, "challenger": right,
                    cfg.TARGET_COL: "ALL", "scope": "pooled",
                    "mean_diff": float(np.mean(per_target)), "p": float(stat.pvalue),
                    "fold_win_rate": float(np.mean(wins)),
                    "n_folds": len(per_target),
                })

    table = pd.DataFrame(rows)
    table.to_csv(cfg.TABLE_DIR / "head_to_head.csv", index=False)
    print(f"  wrote {(cfg.TABLE_DIR / 'head_to_head.csv').relative_to(cfg.PROJECT_DIR)}")

    pooled = table[table["scope"] == "pooled"]
    print("\npaired over targets (challenger minus comparator, signed-rank over targets):")
    for metric in cfg.METRICS:
        print(f"\n  {metric}")
        for _, r in pooled[pooled["metric"] == metric].iterrows():
            better = "better" if (r["mean_diff"] > 0) == cfg.METRIC_HIGHER_IS_BETTER[metric] \
                else "worse"
            print(f"    {r['challenger']:<12} vs {r['comparator']:<12} "
                  f"{r['mean_diff']:+.4f} ({better}), p={r['p']:.2e}, "
                  f"ahead on {r['fold_win_rate'] * 100:.0f}% of targets")
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metric", nargs="+", default=cfg.METRICS, choices=cfg.ALL_METRICS)
    parser.add_argument("--min-folds", type=int, default=cfg.N_FOLD_MODELS,
                        help="minimum shared folds per target (default: all 25)")
    parser.add_argument("--no-panels", action="store_true",
                        help="skip the 30-panel per-target figures, which are the slow ones")
    parser.add_argument("--arms", nargs="+", default=None, choices=cfg.METHODS,
                        help="restrict the comparison to these arms. The multiplicity "
                             "correction spans every pair on the page, so a subset gives "
                             "different Tukey verdicts than the full page; use it to look "
                             "at a partial sweep, not to report")
    args = parser.parse_args()

    if args.arms:
        # Narrow the comparison in place: every figure, table and Tukey call
        # reads cfg.METHODS, so this is the one place it has to change.
        cfg.METHODS = [m for m in cfg.METHODS if m in set(args.arms)]
        print(f"restricted to {len(cfg.METHODS)} arms: {', '.join(cfg.METHODS)}")

    cfg.ensure_dirs()
    sns.set_theme(style="whitegrid", context="notebook")

    metrics, targets = usable(load_metrics(), args.min_folds)
    print(f"{len(targets)} targets x {len(cfg.METHODS)} arms, "
          f"{metrics.groupby(cfg.TARGET_COL)['fold_id'].nunique().min()} shared folds each")

    print("\naggregate figures:")
    for metric in args.metric:
        across_targets(metrics, targets, metric)
        vs_published(metrics, targets, metric)
    cliff_gap(metrics, targets)
    cliff_penalty(metrics, targets)
    bridge(metrics, targets)

    groups = []
    print("\nper-target figures:")
    for metric in cfg.ALL_METRICS:
        part = tukey_figures(metrics, targets, metric) if not args.no_panels else None
        if part is None:
            # The grouping is still needed for the tables, so compute it without
            # drawing the panels.
            rows = []
            for target in targets:
                sub = metrics[metrics[cfg.TARGET_COL] == target]
                g = tukey_groups(sub, metric,
                                 higher_is_better=cfg.METRIC_HIGHER_IS_BETTER[metric])
                rows += [{cfg.TARGET_COL: target, "method": m, "metric": metric,
                          "tukey_group": v} for m, v in g.items()]
            part = pd.DataFrame(rows)
        groups.append(part)
        if metric in args.metric and not args.no_panels:
            boxplots(metrics, targets, metric)
    groups = pd.concat(groups, ignore_index=True)

    print("\ntables:")
    summary_table(metrics, targets, groups)
    tukey_counts(groups, targets)
    head_to_head(metrics, targets)


if __name__ == "__main__":
    main()
