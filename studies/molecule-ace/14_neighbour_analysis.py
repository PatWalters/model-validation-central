#!/usr/bin/env python
"""Step 14: why are activity cliffs hard? The nearest training neighbour.

Steps 10 and 13 establish that every arm is worse on activity-cliff molecules,
and that it is not an artefact of the labels. This step asks what the mechanism
is, and it is the question MoleculeACE's thesis rests on: the paper argues that
methods which lean on structural similarity are the ones cliffs punish.

For every test molecule, two numbers are computed against that target's
*training* set:

    nn_sim    the highest ECFP4 Tanimoto to any training molecule
    nn_gap    |y - y of that nearest training molecule|

`nn_gap` is the error a pure nearest-neighbour lookup would make. If the arms
here are doing something like smoothed interpolation over structure, their
errors should track `nn_gap`, and cliff molecules should be exactly the test
molecules where `nn_gap` is large while `nn_sim` is also large -- a close
neighbour with a different answer.

What is reported, per arm:

  * the correlation between |error| and `nn_gap`, and between |error| and
    `nn_sim`;
  * the cliff and non-cliff distributions of both;
  * the cliff penalty recomputed with test molecules binned by `nn_gap`, which
    asks whether cliff membership still costs anything once the neighbour gap
    is held fixed. If it does not, "activity cliff" is a name for a large
    neighbour gap and nothing more -- which is a finding either way.

Uses the ECFP4 cache 03_run_svm.py builds, so run that first (or at least its
featurisation step).

    python 14_neighbour_analysis.py
    python 14_neighbour_analysis.py --target CHEMBL2034_Ki   # one target, for a look
"""

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import arm_kit
import config as cfg

OUT_JSON = cfg.TABLE_DIR / "neighbour.json"
OUT_CSV = cfg.TABLE_DIR / "neighbour.csv"
# Bins of |y - y of the nearest training neighbour|, in log units. The last is
# open-ended; a gap above 2 is a hundredfold difference in potency.
GAP_BINS = [0.0, 0.25, 0.5, 1.0, 2.0, np.inf]


def tanimoto_to_train(test_fp: np.ndarray, train_fp: np.ndarray) -> np.ndarray:
    """Dense Tanimoto of every test molecule against every training molecule.

    Binary fingerprints, so the intersection is a dot product and the union is
    |a| + |b| - intersection.
    """
    inter = test_fp @ train_fp.T
    a = test_fp.sum(axis=1)[:, None]
    b = train_fp.sum(axis=1)[None, :]
    union = a + b - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(union > 0, inter / union, 0.0)


def neighbour_table(master: pd.DataFrame, molecules: pd.DataFrame, fps: np.ndarray,
                    targets: list[str]) -> pd.DataFrame:
    """nn_sim and nn_gap for every test molecule of every target."""
    row_of = arm_kit.molecule_rows(molecules)
    rows = []
    for target in targets:
        part = master[master[cfg.TARGET_COL] == target]
        train = part[part[cfg.SET_COL] == "train"]
        test = part[part[cfg.SET_COL] == "test"]
        train_fp = fps[[row_of[n] for n in train[cfg.ID_COL]]]
        test_fp = fps[[row_of[n] for n in test[cfg.ID_COL]]]

        sim = tanimoto_to_train(test_fp, train_fp)
        nearest = sim.argmax(axis=1)
        nn_sim = sim[np.arange(len(test)), nearest]
        nn_y = train[cfg.Y_COL].to_numpy()[nearest]

        rows.append(pd.DataFrame({
            cfg.TARGET_COL: target,
            cfg.ID_COL: test[cfg.ID_COL].to_numpy(),
            cfg.CLIFF_COL: test[cfg.CLIFF_COL].to_numpy(),
            "y": test[cfg.Y_COL].to_numpy(),
            "nn_sim": nn_sim,
            "nn_y": nn_y,
            "nn_gap": np.abs(test[cfg.Y_COL].to_numpy() - nn_y),
        }))
        print(f"  {target:<17} {cfg.TARGET_LABEL[target]:<9} {len(test):>4} test, "
              f"median nn_sim {np.median(nn_sim):.3f}, median nn_gap "
              f"{np.median(np.abs(test[cfg.Y_COL].to_numpy() - nn_y)):.3f}", flush=True)
    return pd.concat(rows, ignore_index=True)


def load_errors() -> pd.DataFrame:
    """Mean absolute error per (target, method, molecule), over the folds."""
    paths = sorted(cfg.PRED_DIR.glob("*/*.csv"))
    if not paths:
        raise SystemExit(f"no prediction files under {cfg.PRED_DIR}")
    preds = pd.concat((pd.read_csv(p) for p in paths), ignore_index=True)
    preds = preds[preds["method"].isin(cfg.METHODS)]
    preds["abs_err"] = (preds["y_true"] - preds["y_pred"]).abs()
    return (preds.groupby([cfg.TARGET_COL, "method", cfg.ID_COL])["abs_err"]
            .mean().reset_index())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", nargs="+", default=cfg.TARGETS, choices=cfg.TARGETS)
    args = parser.parse_args()

    cfg.ensure_dirs()
    if not cfg.ECFP_BITS_NPY.exists():
        raise SystemExit(f"{cfg.ECFP_BITS_NPY} not found -- run 03_run_svm.py first")

    master = arm_kit.load_master()
    molecules = arm_kit.load_molecules()
    fps = np.load(cfg.ECFP_BITS_NPY)

    print(f"nearest training neighbour for {len(args.target)} targets:")
    nn = neighbour_table(master, molecules, fps, args.target)
    nn.to_csv(OUT_CSV, index=False)
    print(f"wrote {OUT_CSV.relative_to(cfg.PROJECT_DIR)} ({len(nn):,} test molecules)")

    out: dict = {"targets": len(args.target), "n_test": int(len(nn))}

    # --- is a cliff molecule a close neighbour with a different answer? ---
    by_cliff = nn.groupby(cfg.CLIFF_COL)[["nn_sim", "nn_gap"]].median()
    out["by_cliff"] = {
        "nn_sim_cliff": float(by_cliff.loc[1, "nn_sim"]),
        "nn_sim_noncliff": float(by_cliff.loc[0, "nn_sim"]),
        "nn_gap_cliff": float(by_cliff.loc[1, "nn_gap"]),
        "nn_gap_noncliff": float(by_cliff.loc[0, "nn_gap"]),
    }
    b = out["by_cliff"]
    print("\n=== what a cliff molecule looks like from the training set ===")
    print(f"  nearest-neighbour similarity: cliff {b['nn_sim_cliff']:.3f}, "
          f"non-cliff {b['nn_sim_noncliff']:.3f}   (medians)")
    print(f"  nearest-neighbour potency gap: cliff {b['nn_gap_cliff']:.3f}, "
          f"non-cliff {b['nn_gap_noncliff']:.3f}")
    print("  -> a cliff molecule has a "
          f"{'closer' if b['nn_sim_cliff'] > b['nn_sim_noncliff'] else 'more distant'} "
          "nearest training neighbour whose potency is "
          f"{'further away' if b['nn_gap_cliff'] > b['nn_gap_noncliff'] else 'closer'}")

    # --- do the arms' errors track the neighbour gap? ---
    errors = load_errors()
    joined = errors.merge(nn, on=[cfg.TARGET_COL, cfg.ID_COL], how="inner")
    methods = [m for m in cfg.METHODS if m in set(joined["method"])]
    out["correlations"] = {}
    print("\n=== does the error track the nearest neighbour? (Spearman, pooled) ===")
    for method in methods:
        part = joined[joined["method"] == method]
        rho_gap = spearmanr(part["nn_gap"], part["abs_err"])
        rho_sim = spearmanr(part["nn_sim"], part["abs_err"])
        out["correlations"][method] = {
            "abs_err_vs_nn_gap": float(rho_gap.statistic),
            "abs_err_vs_nn_sim": float(rho_sim.statistic),
            "n": int(len(part)),
        }
        print(f"  {cfg.METHOD_LABELS[method]:<34} vs nn_gap {rho_gap.statistic:+.3f}   "
              f"vs nn_sim {rho_sim.statistic:+.3f}")

    # --- does cliff membership cost anything at a fixed neighbour gap? ---
    joined["gap_bin"] = pd.cut(joined["nn_gap"], GAP_BINS, right=False)
    out["within_gap_bin"] = {}
    print("\n=== cliff penalty within bins of the neighbour gap ===")
    print("    (if cliff membership is only a large neighbour gap, these are ~0)")
    for method in methods:
        part = joined[joined["method"] == method]
        table = (part.groupby(["gap_bin", cfg.CLIFF_COL], observed=True)["abs_err"]
                 .mean().unstack())
        if not {0, 1} <= set(table.columns):
            continue
        diff = (table[1] - table[0]).dropna()
        counts = part.groupby(["gap_bin", cfg.CLIFF_COL], observed=True).size().unstack()
        out["within_gap_bin"][method] = {
            str(k): {"cliff_minus_noncliff": float(v),
                     "n_cliff": int(counts.loc[k, 1]), "n_noncliff": int(counts.loc[k, 0])}
            for k, v in diff.items()
            if k in counts.index and {0, 1} <= set(counts.columns)
        }
        shown = "  ".join(f"{str(k).replace(' ', '')}:{v:+.3f}" for k, v in diff.items())
        print(f"  {cfg.METHOD_LABELS[method]:<34} {shown}")

    draw(joined, methods)

    OUT_JSON.write_text(json.dumps(out, indent=1, default=float))
    print(f"\nwrote {OUT_JSON.relative_to(cfg.PROJECT_DIR)}")


def draw(joined: pd.DataFrame, methods: list[str]) -> None:
    """Mean error against the nearest-neighbour potency gap, per arm.

    The figure the mechanism section leads with: every arm's error rises with
    the gap, which is what a similarity-weighted interpolator does, and the arm
    that rises most steeply is the one that pays most for a cliff.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="whitegrid", context="notebook")
    palette = {cfg.LGBM_METHOD: "#4C72B0", cfg.SVM_METHOD: "#8C8C8C",
               cfg.CHEMELEON_METHOD: "#55A868", cfg.MONROE_METHOD: "#937860",
               cfg.FT_METHOD: "#6A3D9A"}

    edges = np.arange(0, 3.01, 0.25)
    centres = (edges[:-1] + edges[1:]) / 2
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for method in methods:
        part = joined[joined["method"] == method]
        binned = pd.cut(part["nn_gap"], edges)
        grouped = part.groupby(binned, observed=False)["abs_err"]
        mean, count = grouped.mean(), grouped.size()
        keep = count >= 30
        axes[0].plot(centres[keep.to_numpy()], mean[keep], marker="o", ms=4,
                     color=palette.get(method, "#333"), label=cfg.METHOD_LABELS[method])

        sim_edges = np.arange(0.3, 1.001, 0.05)
        sim_centres = (sim_edges[:-1] + sim_edges[1:]) / 2
        sb = pd.cut(part["nn_sim"], sim_edges)
        sg = part.groupby(sb, observed=False)["abs_err"]
        smean, scount = sg.mean(), sg.size()
        skeep = scount >= 30
        axes[1].plot(sim_centres[skeep.to_numpy()], smean[skeep], marker="o", ms=4,
                     color=palette.get(method, "#333"), label=cfg.METHOD_LABELS[method])

    axes[0].set_xlabel("$|y - y$ of the nearest training molecule$|$")
    axes[0].set_ylabel("mean absolute error")
    axes[0].set_title("Error rises with the neighbour's potency gap", fontsize=11)
    axes[1].set_xlabel("Tanimoto to the nearest training molecule")
    axes[1].set_ylabel("mean absolute error")
    axes[1].set_title("and falls, weakly, with its similarity", fontsize=11)
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle("Every arm behaves like a smoothed nearest-neighbour lookup\n"
                 "bins with at least 30 test molecules", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = cfg.FIGURE_DIR / "neighbour_gap.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {path.relative_to(cfg.PROJECT_DIR)}")


if __name__ == "__main__":
    main()
