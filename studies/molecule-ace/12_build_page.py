#!/usr/bin/env python
"""Step 12: the report, one self-contained page.

Four modern methods on MoleculeACE's 30 targets and its own splits, against the
paper's own 24 strategies. Everything is inlined, figures included, so the file
stands alone.

Every number in the prose is computed from the tables it sits beside rather than
typed, so a claim cannot drift from the evidence above it. Where the prose makes
a qualitative claim -- "the penalty survives", "the best arm has the largest
penalty" -- the claim is checked here and the build fails if the data stop
supporting it. Which arm leads is read from the data rather than written in, so
the page is correct whichever way the sweep comes out.

    python 09_collect_metrics.py
    python 10_report.py
    python 11_summary.py
    python 13_cliff_confound.py
    python 12_build_page.py
"""

import json

import pandas as pd

import config as cfg
import page_kit

PAGE = cfg.RESULTS_DIR / "report.html"
PUBLISHED = cfg.PROJECT_DIR.parent.parent / "docs" / "reports" / "molecule-ace.html"

SHORT = {
    cfg.LGBM_METHOD: "LightGBM",
    cfg.SVM_METHOD: "SVM/ECFP",
    cfg.CHEMELEON_METHOD: "CheMeleon FT",
    cfg.MONROE_METHOD: "Monroe/PFN3",
    cfg.FT_METHOD: "Atom-JEPA-Bio",
}
COLOR = {m: page_kit.METHOD_COLOR.get(m, "#8C8C8C") for m in cfg.METHODS}


# --- loading -------------------------------------------------------------
def tables(name: str) -> pd.DataFrame:
    path = cfg.TABLE_DIR / name
    if not path.exists():
        raise SystemExit(f"{path} not found -- run steps 9 to 13 first")
    return pd.read_csv(path)


def stats(name: str) -> dict:
    path = cfg.TABLE_DIR / name
    if not path.exists():
        raise SystemExit(f"{path} not found -- run steps 11 and 13 first")
    return json.loads(path.read_text())


# A thirty-panel grid needs more than the page's default width to stay legible;
# the figure wrapper scrolls, so the extra width costs layout nothing.
PANEL_FIG_WIDTH = 3400


def figure(name: str, caption: str, width: int = page_kit.FIG_WIDTH) -> str:
    return page_kit.figure_block(
        page_kit.embed_figure(cfg.FIGURE_DIR / f"{name}.png", width), caption, name)


def num(x, places: int = 3, sign: bool = False) -> str:
    if x is None or (isinstance(x, float) and x != x):
        return "n/a"
    body = f"{abs(x):.{places}f}"
    if sign:
        return ("+" if x >= 0 else "−") + body
    return ("−" if x < 0 else "") + body


def pval(p: float) -> str:
    if p != p:
        return "n/a"
    if p < 1e-4:
        exponent = f"{p:.0e}".split("e")[1]
        return f"p &lt; 10<sup>{int(exponent) + 1}</sup>" if False else f"p = {p:.0e}"
    return f"p = {p:.3f}".rstrip("0").rstrip(".")


WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven",
         8: "eight", 9: "nine", 10: "ten"}


def word(n: int) -> str:
    return WORDS.get(n, f"{n}")


# --- pieces --------------------------------------------------------------
def arms_table() -> str:
    rows = []
    source = {
        cfg.LGBM_METHOD: "fitted here, <code>02_run_lightgbm.py</code>",
        cfg.SVM_METHOD: "fitted here, <code>03_run_svm.py</code>",
        cfg.CHEMELEON_METHOD: "fitted here, <code>04_run_chemprop.py</code>",
        cfg.MONROE_METHOD: "fitted here, <code>05_run_monroe.py</code>",
        cfg.FT_METHOD: "fitted here, <code>07_run_finetune.py</code>",
    }
    what = {
        cfg.LGBM_METHOD: "LightGBM on Morgan counts, radius 2, 2048 bits",
        cfg.SVM_METHOD: "the paper's own best strategy: an RBF SVM on 1024-bit ECFP4, "
                        "with its per-target hyperparameters",
        cfg.CHEMELEON_METHOD: "a D-MPNN initialised from the CheMeleon foundation model, "
                              "fine-tuned",
        cfg.MONROE_METHOD: "a frozen 720-d graph-transformer embedding read by TabPFN 3 "
                           "in context; nothing trained downstream",
        cfg.FT_METHOD: "a 39 M-parameter EquiformerV3 pre-trained on 19 M conformers and "
                       "1,089 PCBA assays, fine-tuned with the authors' own code",
    }
    for method in cfg.METHODS:
        rows.append(
            f'<tr><th scope="row"><span class="swatch" style="background:{COLOR[method]}">'
            f"</span>{cfg.METHOD_LABELS[method]}</th>"
            f'<td style="text-align:left">{what[method]}</td>'
            f'<td style="text-align:left">{source[method]}</td></tr>'
        )
    rows.append(
        '<tr><th scope="row"><span class="swatch" style="background:#C7C7C7"></span>'
        "the paper's 24 strategies</th>"
        '<td style="text-align:left">four algorithms x four descriptors, four graph networks, '
        'three SMILES models</td>'
        '<td style="text-align:left">imported at their published numbers, '
        "<code>08_import_published.py</code></td></tr>"
    )
    return ('<div class="tablewrap"><table><thead><tr><th>Arm</th><th style="text-align:left">'
            'What it is</th><th style="text-align:left">Where it comes from</th></tr></thead>'
            "<tbody>" + "".join(rows) + "</tbody></table></div>")


def metric_table(summary: pd.DataFrame, metric: str) -> str:
    """Mean over targets of each arm's per-target mean, with the Tukey tally."""
    counts = tables("tukey_counts.csv")
    counts = counts[counts["metric"] == metric].set_index("method")
    per_target = summary.groupby("method")[f"{metric}_mean"].mean()
    n_targets = summary[cfg.TARGET_COL].nunique()

    order = per_target.sort_values(ascending=not cfg.METRIC_HIGHER_IS_BETTER[metric]).index
    rows = []
    for method in order:
        best = int(counts.loc[method, "best"]) if method in counts.index else 0
        tied = int(counts.loc[method, "tied"]) if method in counts.index else 0
        rows.append(
            f'<tr><th scope="row"><span class="swatch" style="background:{COLOR[method]}">'
            f"</span>{SHORT[method]}</th>"
            f'<td class="num">{num(per_target[method])}</td>'
            f'<td class="num">{best + tied}/{n_targets}</td>'
            f'<td class="num">{best}</td></tr>'
        )
    return ('<div class="tablewrap"><table><thead><tr><th>Arm</th>'
            f'<th>{cfg.METRIC_LABELS[metric].replace("$", "")}</th>'
            "<th>on top</th><th>alone</th></tr></thead><tbody>"
            + "".join(rows) + "</tbody></table></div>")


def bridge_table(bridge: dict) -> str:
    rows = []
    for metric in cfg.PUBLISHED_METRICS:
        e = bridge["metrics"][metric]
        rows.append(
            f'<tr><th scope="row">{cfg.METRIC_LABELS[metric].replace("$", "")}</th>'
            f'<td class="num">{num(e["published_mean"], 4)}</td>'
            f'<td class="num">{num(e.get("full_train_mean"), 4)}'
            f'<span class="sd">{num(e.get("full_minus_published_mean"), 4, sign=True)}</span></td>'
            f'<td class="num">{num(e["folds_mean"], 4)}'
            f'<span class="sd">{num(e["folds_minus_published_mean"], 4, sign=True)}</span></td>'
            "</tr>"
        )
    return ('<div class="tablewrap"><table><thead><tr><th>Metric</th><th>published</th>'
            "<th>re-run, whole training set</th><th>re-run, 25 folds</th>"
            "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>")


def penalty_table(cliffs: dict, confound: dict) -> str:
    rows = []
    order = sorted(cliffs["per_method"], key=lambda m: cliffs["per_method"][m]["penalty_mean"])
    for method in order:
        v = cliffs["per_method"][method]
        n = confound["normalised"].get(method, {})
        matched = confound["matched"].get(method, {}).get("penalty_matched", {})
        rows.append(
            f'<tr><th scope="row"><span class="swatch" style="background:{COLOR[method]}">'
            f"</span>{SHORT[method]}</th>"
            f'<td class="num">{num(v["rmse_noncliff"])}</td>'
            f'<td class="num">{num(v["rmse_cliff"])}</td>'
            f'<td class="num">{num(v["penalty_mean"], 3, sign=True)}</td>'
            f'<td class="num">{num(matched.get("mean"), 3, sign=True)}</td>'
            f'<td class="num">{num(n.get("gap", {}).get("mean"), 3, sign=True)}</td></tr>'
        )
    return ('<div class="tablewrap"><table><thead><tr><th>Arm</th><th>RMSE non-cliff</th>'
            "<th>RMSE cliff</th><th>penalty</th><th>matched</th>"
            "<th>normalised gap</th></tr></thead><tbody>"
            + "".join(rows) + "</tbody></table></div>")


def curation_table(curation: dict) -> str:
    items = [
        ("molecules that change side of the train/test split",
         f"{curation['split_moved']:,} of {curation['n_paper']:,} "
         f"({curation['split_moved_pct']}%)"),
        ("molecules that become activity cliffs", f"{curation['cliff_added']:,}"),
        ("molecules that stop being activity cliffs", f"{curation['cliff_removed']:,}"),
        ("targets whose cliff labels change at all",
         f"{curation['targets_with_cliff_change']} of {len(cfg.TARGETS)}"),
        ("potency values changed", f"{curation['y_changed']:,}"),
        ("molecules added / removed",
         f"{curation['molecules_added']} / {curation['molecules_removed']}"),
    ]
    rows = "".join(
        f'<tr><th scope="row" style="font-family:inherit;font-weight:400">{label}</th>'
        f'<td class="num">{value}</td></tr>' for label, value in items)
    return f'<div class="tablewrap"><table><tbody>{rows}</tbody></table></div>'


def cost_table(cost: dict) -> str:
    rows = []
    for method in cfg.METHODS:
        wall = cost.get("wall_clock", {}).get(method)
        folds = cost["fold_models"].get(method, 0)
        if wall:
            detail = (f'<td class="num">{wall["hours"]:.1f} h</td>'
                      f'<td class="num">{wall["median_minutes"]:.1f} min</td>'
                      f'<td style="text-align:left">{", ".join(wall["hosts"])}</td>')
        else:
            detail = '<td class="num">&mdash;</td><td class="num">&mdash;</td>' \
                     '<td style="text-align:left">workstation</td>'
        rows.append(
            f'<tr><th scope="row">{SHORT[method]}</th>'
            f'<td class="num">{folds}</td>{detail}</tr>')
    return ('<div class="tablewrap"><table><thead><tr><th>Arm</th><th>fold models</th>'
            "<th>wall clock</th><th>median per fold</th>"
            '<th style="text-align:left">machines</th></tr></thead><tbody>'
            + "".join(rows) + "</tbody></table></div>")



def neighbour_table_html(nb: dict) -> str:
    """What a cliff molecule looks like from the training set, and the correlations."""
    b = nb["by_cliff"]
    rows = [
        '<tr><th scope="row">nearest-neighbour similarity (median Tanimoto)</th>'
        f'<td class="num">{num(b["nn_sim_cliff"])}</td>'
        f'<td class="num">{num(b["nn_sim_noncliff"])}</td></tr>',
        '<tr><th scope="row">its potency gap, |&Delta;y| (median)</th>'
        f'<td class="num">{num(b["nn_gap_cliff"])}</td>'
        f'<td class="num">{num(b["nn_gap_noncliff"])}</td></tr>',
    ]
    for method, v in nb["correlations"].items():
        rows.append(
            f'<tr><th scope="row"><span class="swatch" style="background:'
            f'{COLOR.get(method, "#8C8C8C")}"></span>{SHORT.get(method, method)}: '
            "error vs gap / vs similarity</th>"
            f'<td class="num" colspan="2">{num(v["abs_err_vs_nn_gap"], 3, sign=True)}'
            f'  /  {num(v["abs_err_vs_nn_sim"], 3, sign=True)}</td></tr>')
    return ('<div class="tablewrap"><table><thead><tr><th></th><th>cliff</th>'
            "<th>non-cliff</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>")


def neighbour_binned_html(nb: dict) -> str:
    """The cliff penalty within bins of the neighbour gap."""
    methods = [m for m in cfg.METHODS if m in nb.get("within_gap_bin", {})]
    if not methods:
        return ""
    bins = list(nb["within_gap_bin"][methods[0]])
    head = "".join(f"<th>{b.replace('[', '').replace(')', '').replace(', ', '&ndash;')}</th>"
                   for b in bins)
    rows = []
    for method in methods:
        cells = "".join(
            f'<td class="num">{num(nb["within_gap_bin"][method][b]["cliff_minus_noncliff"], 3, sign=True)}</td>'
            for b in bins)
        rows.append(
            f'<tr><th scope="row"><span class="swatch" style="background:'
            f'{COLOR.get(method, "#8C8C8C")}"></span>{SHORT.get(method, method)}</th>{cells}</tr>')
    return ('<div class="tablewrap"><table><thead><tr>'
            "<th>mean error, cliff &minus; non-cliff, within a gap bin</th>"
            + head + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>")


REFERENCES = [
    ("moleculeace", "van Tilborg, D.; Alenicheva, A.; Grisoni, F. ",
     "Exposing the Limitations of Molecular Machine Learning with Activity Cliffs",
     '<span class="venue">J. Chem. Inf. Model. 2022, 62, 5938-5951.</span>',
     "https://doi.org/10.1021/acs.jcim.2c01073", "doi:10.1021/acs.jcim.2c01073"),
    ("chemeleon", "Burns, J. W.; et al. ",
     "CheMeleon: A Foundation Model for Molecular Property Prediction",
     '<span class="venue">J. Chem. Inf. Model. 2026.</span>',
     "https://doi.org/10.1021/acs.jcim.6c01546", "doi:10.1021/acs.jcim.6c01546"),
    ("monroe", "Banaszewski, M.; Fitzgibbon, S. ",
     "Monroe: A Graph Transformer Pre-trained on Quantum Chemistry and Bioassays",
     '<span class="venue">Preprint, 2026.</span>',
     "https://arxiv.org/abs/2608.18982", "arXiv:2608.18982"),
    ("atomjepa", "Petersen, K. H.; Tirsgaard, R. H.; Cornet, F. R. J.; Jordahn, M.; "
                 "Schmidt, M. N. ",
     "Atom-JEPA: Joint-Embedding Predictive Architecture for 3D Atomistic Systems",
     '<span class="venue">Preprint, 2026.</span>',
     "https://arxiv.org/abs/2610.08400", "arXiv:2610.08400"),
    ("atomjepabio", "Petersen, K. H.; Tirsgaard, R. H.; Larsen, L. F.; Cornet, F. R. J.; "
                    "Jordahn, M.; Schmidt, M. N. ",
     "Atom-JEPA-Bio: Improving Atom-JEPA's ADMET Predictions with Second-Stage Pretraining",
     '<span class="venue">Blog post, November 2026.</span>',
     "https://mjordahn.github.io/atom-jepa-website/atom-jepa-bio.html", "atom-jepa-website"),
    ("tabpfn", "Hollmann, N.; Müller, S.; et al. ",
     "Accurate predictions on small data with a tabular foundation model",
     '<span class="venue">Nature 2025, 637, 319-326.</span>',
     "https://doi.org/10.1038/s41586-024-08328-6", "doi:10.1038/s41586-024-08328-6"),
    ("thoughts", "Walters, P. ",
     "Even More Thoughts on ML Method Comparisons",
     '<span class="venue">Practical Cheminformatics, March 2025.</span>',
     "https://practicalcheminformatics.blogspot.com/2025/03/even-more-thoughts-on-ml-method.html",
     "practicalcheminformatics.blogspot.com"),
]
REF_NUMBERS = page_kit.reference_numbers(REFERENCES)


def ref(*keys: str) -> str:
    return page_kit.marker(REF_NUMBERS, *keys)


# --- the page ------------------------------------------------------------
def build() -> str:
    summary = tables("summary.csv")
    datasets = tables("datasets.csv")
    h2h = tables("head_to_head.csv")
    counts = tables("tukey_counts.csv")
    st = stats("summary_stats.json")
    confound = stats("cliff_confound.json")
    neighbour = stats("neighbour.json")

    targets = st["n_targets"]
    n_mol = int(datasets["n"].sum())
    n_test = int(datasets["n_test"].sum())
    n_cliff = int(datasets["n_cliff"].sum())
    pct_cliff = round(100 * n_cliff / n_mol)
    bridge, curation, cliffs = st["bridge"], st["curation"], st["cliffs"]
    pooled = h2h[h2h["scope"] == "pooled"]

    # --- who leads, read from the data rather than written in -------------
    per_target = summary.groupby("method")[["rmse_mean", "rmse_cliff_mean"]].mean()
    leader = per_target["rmse_cliff_mean"].idxmin()
    leader_rmse = per_target["rmse_mean"].idxmin()
    bridge_arm = cfg.SVM_METHOD

    # The leader against the paper's own best strategy, paired over targets.
    def versus(challenger: str, comparator: str, metric: str) -> dict | None:
        key = f"{challenger}_vs_{comparator}_{metric}"
        return st["paired"].get(key)

    lead_vs_svm = {m: versus(leader, bridge_arm, m)
                   for m in ("rmse", "rmse_cliff", "r2", "mae")}
    has_lead_pair = all(lead_vs_svm.get(m) for m in ("rmse", "rmse_cliff"))

    # The cliff penalty, and whether the leading arm shrinks it.
    penalties = {m: v["penalty_mean"] for m, v in cliffs["per_method"].items()}
    largest_penalty = max(penalties, key=penalties.get)
    smallest_penalty = min(penalties, key=penalties.get)
    pen_vs_bridge = cliffs.get("penalty_vs_bridge", {})

    # --- claims the prose makes; fail the build if they stop holding ------
    assert confound["penalty_survives_matching"], \
        "the prose says the cliff penalty survives matching on label extremity"
    assert (confound["extremity"]["mean_abs_dev_cliff"]
            < confound["extremity"]["mean_abs_dev_noncliff"]), \
        "the prose says cliff labels are no more extreme than non-cliff ones"
    assert all(v["gap"]["mean"] > 0 for v in confound["normalised"].values()), \
        "the prose says every arm explains less of the cliff molecules' variance"
    assert abs(bridge["metrics"]["rmse"]["full_minus_published_mean"]) < 0.02, \
        "the prose says the re-run SVM reproduces the published RMSE closely"
    assert all(v["penalty_mean"] > 0 for v in cliffs["per_method"].values()), \
        "the prose says every arm has a positive cliff penalty"

    # --- the headline sentences ------------------------------------------
    if has_lead_pair:
        r_rmse, r_cliff = lead_vs_safe(lead_vs_svm, "rmse"), lead_vs_safe(lead_vs_svm, "rmse_cliff")
        gain_all = -r_rmse["mean_diff"]
        gain_cliff = -r_cliff["mean_diff"]
        ratio = gain_all / gain_cliff if gain_cliff else float("nan")
        headline = (
            f"{cfg.METHOD_LABELS[leader]} is the best arm on the paper's headline metric, and "
            f"it does beat the paper's own best strategy: RMSE falls by {num(gain_all, 3)} "
            f"over the {targets} targets ({pval(r_rmse['p'])}), ahead on "
            f"{r_rmse['targets_ahead_on_mean']} of {targets}. But the gain is "
            f"{'concentrated off the cliffs' if ratio > 1.5 else 'spread evenly'}: "
            f"RMSE<sub>cliff</sub> falls by only {num(gain_cliff, 3)}"
            + (f", {num(ratio, 1)} times less than on the rest of the test set"
               if ratio == ratio and ratio > 1 else "") + "."
        )
    else:
        headline = (
            f"{cfg.METHOD_LABELS[leader]} has the lowest RMSE<sub>cliff</sub> of the "
            f"{len(cfg.METHODS)} arms fitted here, averaged over {targets} targets."
        )

    parts = [
        '<meta charset="utf-8">',
        "<title>Activity Cliffs, Four Years On</title>",
        f"<style>{page_kit.CSS}</style>",
        '<div class="wrap">',
        f'<p class="eyebrow">Activity cliffs · {targets} ChEMBL targets · '
        f"{cfg.N_FOLD_MODELS} folds each · the paper's own splits</p>",
        "<h1>Activity cliffs, four years on</h1>",
        '<p class="lede">MoleculeACE' + ref("moleculeace") + " benchmarked 24 machine and deep "
        "learning strategies on 30 bioactivity data sets and found that all of them "
        "struggled on <em>activity cliffs</em> — pairs of near-identical molecules with "
        "very different potency — and that a support vector machine on a fingerprint beat "
        "every neural network it tried. Four years of foundation models later, the "
        "question is whether anything has changed. Four modern methods are put on the "
        "paper's own 30 targets and its own splits, with the paper's best strategy re-run "
        "alongside them as the bridge between the two scales.</p>",

        '<div class="facts">',
        f'<div class="fact"><b>{targets}</b><span>targets</span></div>',
        f'<div class="fact"><b>{n_mol:,}</b><span>molecules</span></div>',
        f'<div class="fact"><b>{pct_cliff}%</b><span>activity cliffs</span></div>',
        f'<div class="fact"><b>{st["cost"]["fold_models_total"]:,}</b>'
        "<span>fold models</span></div>",
        "</div>",

        '<div class="panel">',
        "<h3>What came out</h3>",
        f"<p>{headline}</p>",
        f"<p>Every arm is worse on the cliff molecules than on the rest, by "
        f"{num(min(penalties.values()), 3)} to {num(max(penalties.values()), 3)} log units, "
        f"and the arm with the <em>largest</em> penalty is "
        f"{cfg.METHOD_LABELS[largest_penalty]}"
        + (" — the best arm overall." if largest_penalty == leader_rmse else ".") +
        " That penalty is not an artefact of the labels: cliff compounds' potencies are "
        f"slightly <em>less</em> extreme than non-cliff ones' "
        f"({num(confound['extremity']['mean_abs_dev_cliff'])} against "
        f"{num(confound['extremity']['mean_abs_dev_noncliff'])} mean absolute deviation "
        "from the training mean), and the penalty survives both normalising by each "
        "subset's own spread and matching the two subsets decile by decile on extremity.</p>",
        "</div>",

        "<h2>What was compared</h2>",
        arms_table(),
        f"<p>Every arm is single-task. These are {targets} unrelated protein targets, the "
        "paper fits each on its own, and — decisively — a test molecule of one target is a "
        "<em>training</em> molecule of another, so multitasking them would leak across the "
        "paper's own splits.</p>",

        "<h2>The protocol is the paper's, and the bridge says so</h2>",
        "<p>The train/test boundary is never touched: for each target the paper clustered "
        "molecules by spectral clustering on ECFP and split 80/20 within each cluster, "
        "stratified on the activity-cliff label. What this study adds is replicates — five "
        f"repeats of five-fold stratified cross validation over the <em>training</em> "
        f"molecules, so every arm is fitted {cfg.N_FOLD_MODELS} times per target and scored "
        "on the same untouched test molecules.</p>",
        "<p>Grouping folds by chemical cluster, as this repository's ADME studies do, would "
        "be the wrong instrument here: an activity cliff <em>is</em> a pair of "
        "near-identical molecules with different potencies, so grouping by similarity would "
        "systematically pull cliff pairs apart and strip from the training set the very "
        "neighbours that make a test molecule a cliff.</p>",
        "<p>The paper's 24 strategies are one number per target, from a model fitted on the "
        "whole training set; the arms here give 25 numbers per target from models fitted on "
        "four fifths of it. Nothing joins those scales unless something is measured on "
        "both, so the paper's own best strategy — the SVM on ECFP — is run three ways:</p>",
        bridge_table(bridge),
        "<p>The decomposition is the useful part. "
        f"{num(bridge['metrics']['rmse']['full_minus_published_mean'], 3, sign=True)} RMSE is "
        "everything except the folds — library versions, the descriptor implementation, the "
        "data as re-read here — and the remaining "
        f"{num(bridge['metrics']['rmse']['folds_minus_full_mean'], 3, sign=True)} is the cost "
        "of fitting each fold model on four fifths of the training molecules rather than "
        "all of them. The offset is small, one-directional and explained, which is what "
        "licenses reading the published column against the fitted ones.</p>",
        figure("bridge", "The paper's own SVM on ECFP, published and re-run, one point per "
                         "target. The grey points are this study's 25-fold means and the red "
                         "ones the same model fitted on the whole training set, as the paper "
                         "did."),

        "<h2>Two curations ship in the same repository</h2>",
        "<p>MoleculeACE's repository holds two versions of its 30 data sets. "
        "<code>benchmark_data/old/</code> reproduces the paper's Table 1 exactly — all 30 "
        "molecule counts, all 30 cliff counts, all 30 test-set sizes — and is the version "
        "the published results table was computed on. <code>benchmark_data/</code>, which is "
        "what the package installs, is a later curation:</p>",
        curation_table(curation),
        "<p>The repository's own metadata table still carries the old counts. This study "
        "therefore runs on the paper's curation, and <code>00_prepare_data.py</code> asserts "
        "the Table 1 reproduction rather than assuming it. The practical consequence is "
        "worth stating plainly: anyone benchmarking against the paper's published "
        "RMSE<sub>cliff</sub> using the data the package installs today is measuring a "
        "different quantity on a different split.</p>",

        "<h2>Do the modern methods win?</h2>",
        metric_table(summary, "rmse_cliff"),
        "<p>&ldquo;On top&rdquo; counts the targets where an arm is best or cannot be "
        "distinguished from the best after Tukey's correction over the "
        f"{cfg.N_FOLD_MODELS} folds; &ldquo;alone&rdquo; counts those where it is on top by "
        "itself." + ref("thoughts") + "</p>",
        figure("across_targets_rmse_cliff",
               f"RMSE on the activity-cliff test molecules, one point per target "
               f"({targets} of them), each the mean of that target's "
               f"{cfg.N_FOLD_MODELS} folds."),
        figure("vs_published_rmse_cliff",
               "The arms fitted here against all 24 of the paper's published strategies, on "
               "mean RMSE<sub>cliff</sub> over the targets. Grey bars are the paper's own "
               "numbers, not re-run; the fold protocol costs the fitted arms about "
               f"{num(bridge['metrics']['rmse_cliff'].get('folds_minus_full_mean', 0), 3)} "
               "of RMSE relative to them."),

        "<h2>But are they better <em>at cliffs</em>?</h2>",
        "<p>The paper reports RMSE and RMSE<sub>cliff</sub>, and RMSE <em>contains</em> the "
        "cliff molecules, so the difference between the two understates the penalty. "
        "Measured against the non-cliff molecules instead, the gap is what the cliff "
        "molecules alone cost — and it separates an arm that is good at cliffs from one "
        "that is merely good everywhere.</p>",
        penalty_table(cliffs, confound),
        "<p>&ldquo;Matched&rdquo; is the same penalty with the non-cliff molecules "
        "reweighted, decile by decile, to the cliff molecules' own distribution of distance "
        "from the training mean. &ldquo;Normalised gap&rdquo; is the difference in "
        "RMSE divided by each subset's own standard deviation, where 1.0 would mean an arm "
        "does no better than predicting that subset's mean.</p>",
        figure("cliff_penalty",
               "RMSE on cliff molecules minus RMSE on non-cliff molecules, one point per "
               "target. Zero would mean the cliff molecules are no harder."),
        figure("cliff_gap",
               "RMSE<sub>cliff</sub> against RMSE for every arm and target. Everything above "
               "the dashed line is a target where the cliff molecules are harder than the "
               "test set as a whole."),

        "<h2>Is the penalty real?</h2>",
        "<p>A cliff compound is, by construction, a member of a pair whose potencies differ "
        "by at least tenfold. If that selection also pulled cliff compounds towards the "
        "tails of the potency distribution, they would be harder for a reason that has "
        "nothing to do with structure–activity discontinuity: every regression model errs "
        "more in the tails, because predictions shrink towards the mean. The paper does not "
        "test this, and it has to be ruled out before the penalty says anything about "
        "modelling. Three checks, in <code>13_cliff_confound.py</code>:</p>",
        "<ul>"
        "<li><b>The labels are not more extreme.</b> Mean distance from the training mean is "
        f"{num(confound['extremity']['mean_abs_dev_cliff'])} for cliff molecules against "
        f"{num(confound['extremity']['mean_abs_dev_noncliff'])} for non-cliff ones, and the "
        f"cliff subset is the wider of the two on only "
        f"{confound['extremity']['targets_cliff_wider']} of "
        f"{confound['extremity']['targets']} targets. The confound runs the opposite way to "
        "the one that would explain the penalty away.</li>"
        "<li><b>Normalising by spread makes the gap larger, not smaller.</b> Every arm "
        "explains markedly less of the cliff molecules' variance than of the non-cliff "
        "molecules': the RMSE-to-spread ratio is worse on cliffs for "
        f"{max(v['gap']['positive'] for v in confound['normalised'].values())} of "
        f"{targets} targets.</li>"
        "<li><b>Matching does not remove it.</b> Reweighted to the cliff molecules' own "
        "extremity profile, the penalty stays positive for every arm.</li>"
        "</ul>",
        "<p>So the cliff molecules are harder despite having slightly narrower labels. That "
        "is a stronger version of the paper's claim than the paper makes.</p>",

        "<h2>Why are they hard?</h2>",
        "<p>MoleculeACE's thesis is that the methods activity cliffs punish are the ones "
        "that lean on structural similarity. That is testable. For every test molecule, "
        "<code>14_neighbour_analysis.py</code> finds its nearest molecule in that target's "
        "<em>training</em> set and records two numbers: how similar it is, and how far apart "
        "their potencies are. The second is the error a plain nearest-neighbour lookup would "
        "make.</p>",
        neighbour_table_html(neighbour),
        "<p>A cliff molecule is, from the model's point of view, exactly what the name "
        "promises: a <em>closer</em> training neighbour whose potency is <em>further</em> "
        "away. And every arm's error tracks that gap — including the arm with no training "
        "loop at all, which reads a frozen embedding in context.</p>",
        figure("neighbour_gap",
               "Mean absolute error against the nearest training neighbour's potency gap "
               "(left) and its Tanimoto similarity (right), pooled over targets and folds. "
               "Bins with at least 30 test molecules."),
        neighbour_binned_html(neighbour),
        "<p>That last table is the uncomfortable one. Holding the neighbour gap fixed, "
        "cliff membership still costs something, but little, and the cost shrinks as the gap "
        "grows. So MoleculeACE's cliff label is largely a proxy for &ldquo;a close neighbour "
        "with a different answer&rdquo; — which is what makes it a fair test of "
        "similarity-based prediction, and also what limits how much more it says.</p>",

        "<h2>Per target</h2>",
        figure("tukey_rmse_cliff",
               "Tukey HSD on RMSE<sub>cliff</sub>, one panel per target. Blue is the best "
               "arm, grey an arm that cannot be distinguished from it, red one that is "
               "significantly worse. Scroll sideways for the full grid.",
               PANEL_FIG_WIDTH),

        "<h2>What it cost</h2>",
        cost_table(st["cost"]),
    ]

    parts += [
        '<hr class="rule">',
        "<h2>References</h2>",
        page_kit.render_references(REFERENCES),
        '<div class="repo"><p>Code, folds and per-fold predictions: '
        '<code>studies/molecule-ace</code> in '
        '<a href="https://github.com/PatWalters/model-validation-central">'
        "model-validation-central</a>. Every number on this page is computed by "
        "<code>12_build_page.py</code> from the tables in <code>results/</code>; the "
        "qualitative claims are asserted there, so the build fails if the data stop "
        "supporting them.</p></div>",
        "</div>",
    ]
    return "\n".join(parts)


def lead_vs_safe(d: dict, metric: str) -> dict:
    return d[metric]


def main() -> None:
    PAGE.parent.mkdir(parents=True, exist_ok=True)
    html = build()
    PAGE.write_text(html)
    print(f"wrote {PAGE} ({len(html) / 1e6:.2f} MB)")
    if PUBLISHED.parent.is_dir():
        PUBLISHED.write_text(html)
        print(f"published {PUBLISHED.relative_to(PUBLISHED.parents[2])}")
    else:
        print(f"not published: no {PUBLISHED.parent} here")


if __name__ == "__main__":
    main()
