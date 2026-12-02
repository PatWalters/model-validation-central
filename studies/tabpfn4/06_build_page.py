#!/usr/bin/env python
"""Step 6: the report, both data sets on one self-contained page.

Three generations of one in-context head over one frozen molecular
representation, and three rulers to read those generations against: a fourth
in-context head from outside the TabPFN family, a second frozen encoder under
the reference's own head, and the best fine-tuned model in the project.
Everything is inlined, figures included, so the file stands alone.

    for ds in expansion biogen; do
      ADME_DATASET=$ds python 02_collect_metrics.py
      ADME_DATASET=$ds python 03_report.py
    done
    python 04_version_summary.py
    python 05_estimator_control.py
    python 06_build_page.py

With ADME_SKIP=monroe_tabpfn4 on every step, the page is built from the arms
that have finished and says which one has not.
"""

import pandas as pd
from scipy.stats import spearmanr

import config as cfg
import page_kit

PAGE = cfg.PROJECT_DIR / "results" / "report.html"
PUBLISHED = cfg.PROJECT_DIR.parent.parent / "docs" / "reports" / "tabpfn4.html"
MAIN, OTHER = "expansion", "biogen"
METHODS = cfg.METHODS
REF = cfg.MONROE_METHOD
V35 = cfg.MONROE35_METHOD
V4 = cfg.TABPFN4_METHOD
ICL = cfg.MONROE_TABICL_METHOD
BIO = cfg.BIO_FT_METHOD
LGBM = cfg.LGBM_METHOD
# The other pre-trained encoder, used both ways: fine-tuned as a D-MPNN, and
# frozen and read in context by the reference's own head.
CHEM = cfg.CHEMELEON_METHOD
CHEMPFN = cfg.CHEMELEON_PFN_METHOD
VERSIONS = [m for m in (REF, V35, V4) if m in METHODS]
# Every distinct in-context head on the page, TabPFN or not. CheMeleon + TabPFN 3
# is not one of them: it is the reference's head over a different encoder.
HEADS = [m for m in (REF, V35, V4, ICL) if m in METHODS]
# The frozen encoders that something reads in context here.
ENCODERS = 1 + int(CHEMPFN in METHODS)

COLOR = {LGBM: "#4C72B0", CHEM: "#55A868", CHEMPFN: "#B7A3D6",
         REF: "#937860", V35: "#61483A", V4: "#B5651D",
         ICL: "#C0A08B", BIO: "#6A3D9A"}
SHORT = {LGBM: "LightGBM", CHEM: "CheMeleon FT", CHEMPFN: "CheMeleon/PFN3",
         REF: "TabPFN 3 (ref)", V35: "TabPFN 3.5", V4: "TabPFN 4",
         ICL: "TabICL", BIO: "AJ-Bio FT"}
LABEL = {**cfg.METHOD_LABELS, REF: "Monroe + TabPFN 3 (reference)"}
METRIC_NAME = {"r2": "R²", "spearman": "Spearman ρ", "mae": "MAE"}
# The endpoint codes, spelled out where the prose names one.
PLAIN = {
    "LogD": "LogD", "LogS": "LogS", "LOG_HLM": "human microsomal stability",
    "LOG_MLM": "mouse microsomal stability", "LOG_RLM": "rat microsomal stability",
    "LOG_Caco_AB": "Caco-2 A→B permeability", "LOG_Caco_Efflux": "Caco-2 efflux",
    "LOG_MPPB": "mouse plasma protein binding", "LOG_MBPB": "mouse brain binding",
    "LOG_MGMB": "mouse muscle binding", "LOG_SOL": "solubility",
    "LOG_MDR1_ER": "MDR1 efflux ratio", "LOG_HPPB": "human plasma protein binding",
    "LOG_RPPB": "rat plasma protein binding",
}


# --- loading -------------------------------------------------------------
def figure(name: str, caption: str, ds: str) -> str:
    path = cfg.paths(ds).figures / f"{name}.png"
    return page_kit.figure_block(page_kit.embed_figure(path), caption, name)


def summary(ds: str) -> pd.DataFrame:
    s = pd.read_csv(cfg.paths(ds).tables / "summary.csv")
    return s[s["method"].isin(METHODS)]


def results(name: str) -> pd.DataFrame:
    return pd.read_csv(cfg.PROJECT_DIR / "results" / name)


# --- tallies -------------------------------------------------------------
def tally_counts(s: pd.DataFrame) -> pd.DataFrame:
    """Best alone / tied for best / worse, with the same tie rule as the site."""
    on_top = s["tukey_group"].isin(("best", "equivalent"))
    sizes = s[on_top].groupby(["endpoint", "metric"]).size()
    shared = s.apply(lambda r: int(sizes.get((r["endpoint"], r["metric"]), 1)) > 1, axis=1)
    kind = pd.Series("worse", index=s.index)
    kind[on_top & shared] = "tied"
    kind[on_top & ~shared] = "alone"
    return pd.crosstab(s["method"], kind).reindex(
        index=METHODS, columns=["alone", "tied", "worse"], fill_value=0)


def tukey_tally(s: pd.DataFrame) -> str:
    counts = tally_counts(s)
    cards = []
    for m in METHODS:
        row = counts.loc[m]
        cards.append(
            f'<div class="tally"><span class="swatch big" style="background:{COLOR[m]}"></span>'
            f'<span class="tallyname">{LABEL[m]}</span>'
            f'<span class="tallynums"><b>{int(row["alone"])}</b> best alone · '
            f'<b>{int(row["tied"])}</b> tied for best · <b>{int(row["worse"])}</b> worse'
            "</span></div>")
    return '<div class="tallies">' + "".join(cards) + "</div>"


def on_top(s: pd.DataFrame) -> dict:
    t = tally_counts(s)
    return {m: int(t.loc[m, "alone"] + t.loc[m, "tied"]) for m in METHODS}


# --- tables --------------------------------------------------------------
def metric_table(s: pd.DataFrame, metric: str, ds: str) -> str:
    """Mean +/- sd per endpoint and method, the Tukey grouping as a chip."""
    sub = s[s["metric"] == metric]
    top = sub[sub["tukey_group"].isin(("best", "equivalent"))]
    sizes = top.groupby("endpoint").size()
    rows = []
    for endpoint in cfg.paths(ds).dataset.targets:
        g = sub[sub["endpoint"] == endpoint].set_index("method")
        cells = [f'<th scope="row">{endpoint}</th>']
        for m in METHODS:
            r = g.loc[m]
            is_top = r["tukey_group"] in ("best", "equivalent")
            note = ("tied" if sizes.get(endpoint, 1) > 1 else "best") if is_top else ""
            chip = f'<span class="chip {note}">{note}</span>' if note else ""
            cells.append(f'<td class="{"best" if is_top else "worse"}">'
                         f'<span class="num">{r["mean"]:.3f}</span>'
                         f'<span class="sd">±{r["sd"]:.3f}</span>{chip}</td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    head = "".join(
        f'<th><span class="swatch" style="background:{COLOR[m]}"></span>{SHORT[m]}</th>'
        for m in METHODS)
    return ('<div class="bleed tablewrap"><table>'
            f'<thead><tr><th scope="col">Endpoint</th>{head}</tr></thead>'
            f"<tbody>{''.join(rows)}</tbody></table></div>")


def calls_table(calls: pd.DataFrame) -> str:
    """Wins / no call / losses against the reference, per arm and data set."""
    arms = [m for m in METHODS if m != REF]
    rows = []
    for arm in arms:
        cells = [f'<th scope="row"><span class="swatch" style="background:{COLOR[arm]}"></span>'
                 f"{LABEL[arm]}</th>"]
        for ds in (MAIN, OTHER):
            g = calls[(calls["arm"] == arm) & (calls["dataset"] == cfg.DATASETS[ds].label)]
            n = g["call"].value_counts()
            cells.append(f'<td class="num"><span class="chip win">{n.get("win", 0)}</span></td>'
                         f'<td class="num">{n.get("no call", 0)}</td>'
                         f'<td class="num"><span class="chip loss">{n.get("loss", 0)}</span></td>')
        g = calls[calls["arm"] == arm]
        r2 = g[g["metric"] == "r2"]["gain"].mean()
        mae = g[g["metric"] == "mae"]["gain"].mean()
        cells.append(f'<td class="num">{r2:+.3f}</td><td class="num">{mae:+.4f}</td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return (
        '<div class="bleed tablewrap"><table><thead>'
        '<tr><th scope="col" rowspan="2">Arm, against the reference</th>'
        '<th colspan="3">ExpansionRx, 27</th><th colspan="3">Biogen, 18</th>'
        '<th colspan="2">Mean over 15 endpoints</th></tr>'
        "<tr><th>wins</th><th>no call</th><th>losses</th>"
        "<th>wins</th><th>no call</th><th>losses</th>"
        "<th>Δ R²</th><th>Δ MAE</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>")


def progression_table(prog: pd.DataFrame) -> str:
    """Mean R2 of each generation per endpoint, and the step from v3 to v4."""
    rows = []
    for _, r in prog.iterrows():
        step = r.get("v3_to_v4", float("nan"))
        cells = [f'<th scope="row">{r["endpoint"]}</th>']
        best = max(r[m] for m in VERSIONS)
        for m in VERSIONS:
            lead = ' class="best"' if r[m] == best else ""
            cells.append(f'<td{lead}><span class="num">{r[m]:.3f}</span></td>')
        cells.append(f'<td class="num"><b>{step:+.3f}</b></td>')
        if BIO in prog.columns:
            cells.append(f'<td class="num">{r[BIO]:.3f}</td>'
                         f'<td class="num">{r["v4_to_bio"]:+.3f}</td>')
        rows.append(f'<tr data-ds="{r["dataset"]}">' + "".join(cells) + "</tr>")
    head = "".join(f'<th><span class="swatch" style="background:{COLOR[m]}"></span>'
                   f"{SHORT[m]}</th>" for m in VERSIONS)
    bio_head = (f'<th><span class="swatch" style="background:{COLOR[BIO]}"></span>'
                f"{SHORT[BIO]}</th><th>Δ to Bio</th>" if BIO in prog.columns else "")
    return ('<div class="bleed tablewrap"><table><thead><tr>'
            f'<th scope="col">Endpoint</th>{head}<th>Δ 3→4</th>{bio_head}'
            f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>")


def pval(p: float) -> str:
    """Small p values as a bound rather than as five insignificant digits."""
    return "&lt;0.001" if p < 0.001 else f"{p:.3f}"


def paired_r2_table(rows: pd.DataFrame, base: str, arm: str, delta: str) -> str:
    """One arm against one baseline on R2, endpoint by endpoint.

    `rows` is the slice of a paired-call table for that arm and metric, so the
    means, the fold win count and the p value are the ones 04_version_summary.py
    computed on the 25 shared folds rather than anything recomputed here.
    """
    body = []
    for _, r in rows.iterrows():
        body.append(
            f'<tr><th scope="row">{r["endpoint"]}</th><td>{r["dataset"]}</td>'
            f'<td class="num">{r["ref_mean"]:.3f}</td>'
            f'<td class="num">{r["arm_mean"]:.3f}</td>'
            f'<td class="num"><b>{r["gain"]:+.3f}</b></td>'
            f'<td class="num">{int(r["folds_won"])}/{cfg.N_REPEATS * cfg.N_SPLITS}</td>'
            f'<td class="num">{pval(r["p"])}</td>'
            "</tr>")
    return ('<div class="bleed tablewrap"><table><thead><tr>'
            '<th scope="col">Endpoint</th><th>Data set</th>'
            f'<th><span class="swatch" style="background:{COLOR[base]}"></span>'
            f"{SHORT[base]}</th>"
            f'<th><span class="swatch" style="background:{COLOR[arm]}"></span>'
            f"{SHORT[arm]}</th>"
            f"<th>{delta}</th><th>Folds won</th><th><i>p</i></th>"
            f"</tr></thead><tbody>{''.join(body)}</tbody></table></div>")


# Every comparison the page makes, on one scale: what was changed, which pair
# measures it, and the column of version_progression.csv that holds the
# per-endpoint difference. Signed so that positive is the better arm winning.
LADDER = [
    ("The head's version", "Monroe + TabPFN 3 → TabPFN 4", "v3_to_v4"),
    ("The head's version, last step", "Monroe + TabPFN 3.5 → TabPFN 4", "v35_to_v4"),
    ("The head's family", "Monroe + TabICL → Monroe + TabPFN 4", "icl_to_v4"),
    ("How one encoder is used", "CheMeleon frozen → CheMeleon fine-tuned",
     "chem_ft_over_icl"),
    ("A fine-tuned 3D model instead", "Monroe + TabPFN 4 → Atom-JEPA-Bio",
     "v4_to_bio"),
    ("The encoder, same head", "CheMeleon → Monroe, both read in context",
     "ref_over_chem_icl"),
    ("Representation and model together", "Morgan + LightGBM → Monroe + TabPFN 3",
     "ref_over_lgbm"),
]


def ladder_table(prog: pd.DataFrame) -> str:
    """Every change the page prices, smallest median first."""
    have = [(what, pair, col) for what, pair, col in LADDER if col in prog.columns]
    have.sort(key=lambda row: prog[row[2]].median())
    body = []
    for what, pair, col in have:
        s = prog[col]
        body.append(
            f'<tr><th scope="row">{what}</th><td>{pair}</td>'
            f'<td class="num"><b>{s.median():+.3f}</b></td>'
            f'<td class="num">{int((s > 0).sum())}/{len(s)}</td></tr>')
    return ('<div class="bleed tablewrap"><table><thead><tr>'
            '<th scope="col">What changes</th><th>The pair that measures it</th>'
            "<th>Median Δ R²</th><th>Endpoints in favour</th>"
            f"</tr></thead><tbody>{''.join(body)}</tbody></table></div>")


def control_table(control: pd.DataFrame) -> str:
    rows = []
    for _, r in control.iterrows():
        rows.append(
            f'<tr><th scope="row">{r["endpoint"]}</th>'
            f'<td>{r["dataset"]}</td>'
            f'<td class="num">{METRIC_NAME[r["metric"]]}</td>'
            f'<td class="num">{r["arm_mean"]:.3f}</td>'
            f'<td class="num">{r["control_mean"]:.3f}</td>'
            f'<td class="num"><b>{r["gain"]:+.4f}</b></td>'
            f'<td class="num">{r["folds_improved"]}/{int(r["folds"])}</td>'
            f'<td class="num">{r["p"]:.2f}</td></tr>')
    return ('<div class="bleed tablewrap"><table><thead><tr>'
            '<th scope="col">Endpoint</th><th>Data set</th><th>Metric</th>'
            f'<th>{cfg.N_ESTIMATORS} est. (the arm)</th><th>8 est.</th>'
            "<th>Δ</th><th>Folds improved</th><th><i>p</i></th>"
            f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>")


def cost_table(cost: pd.DataFrame, sizes: pd.DataFrame) -> str:
    """What each endpoint's 25 folds cost in credits and wall clock."""
    rows = []
    for _, r in sizes.iterrows():
        rows.append(
            f'<tr><th scope="row">{r["endpoint"]}</th><td>{r["dataset"]}</td>'
            f'<td class="num">{int(r["n_fit"]):,}</td>'
            f'<td class="num">{int(r["n_test"]):,}</td>'
            f'<td class="num">{r["median_s"]:.1f}</td>'
            f'<td class="num">{int(r["credits"]):,}</td>'
            f'<td class="num">{r["credits_per_fold"]:,.0f}</td></tr>')
    return ('<div class="bleed tablewrap"><table><thead><tr>'
            '<th scope="col">Endpoint</th><th>Data set</th><th>Train rows</th>'
            "<th>Test rows</th><th>Median s / fold</th><th>25 folds, credits</th>"
            f"<th>Per fold</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>")


def fold_sizes() -> pd.DataFrame:
    """Per endpoint: fold size, median seconds and credits, from timing.csv."""
    frames = []
    for name in cfg.DATASETS:
        path = cfg.paths(name).timing
        if not path.exists():
            continue
        t = pd.read_csv(path)
        t = t[t["method"] == V4]
        if t.empty:
            continue
        g = t.groupby("endpoint").agg(
            n_fit=("n_fit", "mean"), n_test=("n_test", "first"),
            median_s=("seconds", "median"), credits=("credits", "sum"),
            folds=("credits", "size"))
        g["credits_per_fold"] = g["credits"] / g["folds"]
        g["dataset"] = cfg.DATASETS[name].label
        frames.append(g.reset_index())
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# --- references ----------------------------------------------------------
REFERENCES = [
    ("tabpfn4", "Prior Labs. ", "TabPFN-4.",
     "Changelog and documentation, November 2026. API-exclusive at launch; run here "
     "through <code>tabpfn-client</code> 0.11.2 as <code>v4_default</code>.",
     "https://docs.priorlabs.ai/changelog/tabpfn-4", "docs.priorlabs.ai"),
    ("tabpfn", "Hollmann, N.; Müller, S.; Purucker, L.; <i>et al.</i> ",
     "Accurate Predictions on Small Data with a Tabular Foundation Model.",
     '<span class="venue">Nature</span> 2025, 637 (8045), 319–326. The model family; '
     "TabPFN 3 is the reference head.",
     "https://doi.org/10.1038/s41586-024-08328-6", "10.1038/s41586-024-08328-6"),
    ("tabicl", "Qu, J.; <i>et al.</i> ",
     "TabICLv2: A Better, Faster, Scalable, and Open Tabular Foundation Model.",
     "ICML 2026; the first generation is arXiv:2502.05564. The non-TabPFN head on "
     "this page, run from the authors' <code>tabicl</code> 2.1.1 on checkpoint "
     "<code>tabicl-regressor-v2-20260212.ckpt</code>.",
     "https://arxiv.org/abs/2602.11139", "arXiv:2602.11139"),
    ("chemeleon", "Burns, J. W.; Zalte, A. S.; Abreu, C. R. A.; <i>et al.</i> ",
     "Deep Learning Foundation Models for Low-Data Regimes from Classical Molecular "
     "Descriptors.",
     '<span class="venue">J. Chem. Inf. Model.</span> 2026, articles ASAP. '
     "Introduces CheMeleon, the descriptor-pretrained D-MPNN that <code>chemprop</code> "
     "ships as <code>--from-foundation CHEMELEON</code>; the second frozen encoder on "
     'this page, and the fine-tuned arm beside it. Preprint at '
     '<a href="https://arxiv.org/abs/2506.15792">arXiv:2506.15792</a>.',
     "https://doi.org/10.1021/acs.jcim.6c01546", "10.1021/acs.jcim.6c01546"),
    ("molpair", "Lee, J.; Lee, D.; Jeong, M.; Yoo, J. ",
     "Molecular Property Prediction under Structural Shift with Tabular Foundation "
     "Models.",
     "Preprint, 2026. The study of this method is where CheMeleon + TabPFN 3 was run; "
     "it is that paper's own global baseline, imported here unchanged.",
     "https://arxiv.org/abs/2609.38744", "arXiv:2609.38744"),
    ("monroe", "Banaszewski, B.; Fitzgibbon, A. W. ",
     "Monroe: A Molecular Foundation Model for In-Context Probabilistic Inference.",
     "Preprint, 2026. The frozen encoder the four in-context heads on this page "
     "read, and the reference arm's representation.",
     "https://arxiv.org/abs/2608.18982", "arXiv:2608.18982"),
    ("atomjepabio", "Petersen, K. H.; Tirsgaard, R. H.; Larsen, L. F.; <i>et al.</i> ",
     "Atom-JEPA-Bio: Improving Atom-JEPA's ADMET Predictions with Second-Stage "
     "Pretraining.",
     "Blog post, November 2026. The fine-tuned arm carried here from its own study.",
     "https://mjordahn.github.io/atom-jepa-website/atom-jepa-bio.html",
     "atom-jepa-website"),
    ("atomjepa", "Petersen, K. H.; Tirsgaard, R. H.; Cornet, F. R. J.; <i>et al.</i> ",
     "Atom-JEPA: Joint-Embedding Predictive Architecture for 3D Atomistic Systems.",
     "Preprint, 2026. The encoder Atom-JEPA-Bio continues.",
     "https://arxiv.org/abs/2610.08400", "arXiv:2610.08400"),
    ("expansion", "OpenADMET; Expansion Therapeutics. ",
     "OpenADMET–ExpansionRx Blind Challenge Data.",
     "Hugging Face, 2026, CC BY 4.0.",
     "https://doi.org/10.57967/hf/9687", "10.57967/hf/9687"),
    ("biogen", "Fang, C.; Wang, Y.; Grater, R.; <i>et al.</i> ",
     "Prospective Validation of Machine Learning Algorithms for Absorption, "
     "Distribution, Metabolism, and Excretion Prediction: An Industrial Perspective.",
     '<span class="venue">J. Chem. Inf. Model.</span> 2023, 63 (11), 3263–3274.',
     "https://doi.org/10.1021/acs.jcim.3c00160", "10.1021/acs.jcim.3c00160"),
    ("tukey", "Ash, J. R.; Wognum, C.; Rodríguez-Pérez, R.; <i>et al.</i> ",
     "Practically Significant Method Comparison Protocols for Machine Learning in "
     "Small Molecule Drug Discovery.",
     '<span class="venue">J. Chem. Inf. Model.</span> 2025, 65 (18), 9398–9411.',
     "https://doi.org/10.1021/acs.jcim.5c01609", "10.1021/acs.jcim.5c01609"),
]
REF_NUMBER = page_kit.reference_numbers(REFERENCES)


def ref(*keys: str) -> str:
    return page_kit.marker(REF_NUMBER, *keys)


LINK_BLOG = ('<a href="https://practicalcheminformatics.blogspot.com/2025/03/'
             'even-more-thoughts-on-ml-method.html">“Even More Thoughts on ML Method '
             "Comparisons”</a>")
LINK_SOURCE = ('<a href="expansion-ml-comparison.html">the nine-method '
               "foundation-model comparison</a>")
LINK_HEADS = '<a href="sdm-tabular.html">swapping the head</a>'
LINK_BIO = '<a href="atom-jepa-bio.html">its own study</a>'
LINK_MOLPAIR = '<a href="molpair.html">the MolPAIR study</a>'


def count(calls: pd.DataFrame, arm: str, call: str, dataset: str | None = None) -> int:
    g = calls[(calls["arm"] == arm) & (calls["call"] == call)]
    if dataset:
        g = g[g["dataset"] == dataset]
    return int(len(g))


def build() -> str:
    s_main, s_other = summary(MAIN), summary(OTHER)
    calls = results("arm_vs_reference.csv")
    prog = results("version_progression.csv")
    sizes = fold_sizes()
    # Every arm against TabICL rather than against the reference: the width of
    # the gap between two families of in-context model, on the same folds.
    fam_path = cfg.PROJECT_DIR / "results" / "v4_vs_tabicl.csv"
    fam = pd.read_csv(fam_path) if (ICL in METHODS and fam_path.exists()) else None
    # The same again against CheMeleon read in context: one head, two encoders.
    chem_path = cfg.PROJECT_DIR / "results" / "ref_vs_chemeleon.csv"
    chem = pd.read_csv(chem_path) if (CHEMPFN in METHODS and chem_path.exists()) else None

    top_m, top_o = on_top(s_main), on_top(s_other)
    v4_top = top_m.get(V4, 0) + top_o.get(V4, 0)
    ref_top = top_m.get(REF, 0) + top_o.get(REF, 0)
    bio_top = top_o.get(BIO, 0) + top_m.get(BIO, 0)

    v4_w, v4_l = count(calls, V4, "win"), count(calls, V4, "loss")
    v4_w_m = count(calls, V4, "win", cfg.DATASETS[MAIN].label)
    v4_l_m = count(calls, V4, "loss", cfg.DATASETS[MAIN].label)
    v4_w_o = count(calls, V4, "win", cfg.DATASETS[OTHER].label)
    v4_l_o = count(calls, V4, "loss", cfg.DATASETS[OTHER].label)
    v35_w, v35_l = count(calls, V35, "win"), count(calls, V35, "loss")
    bio_w, bio_l = count(calls, BIO, "win"), count(calls, BIO, "loss")
    n_calls = int((calls["arm"] == V4).sum())

    # TabICL: against the reference, and the reference and TabPFN 4 against it.
    icl_w, icl_l = count(calls, ICL, "win"), count(calls, ICL, "loss")
    icl_w_o = count(calls, ICL, "win", cfg.DATASETS[OTHER].label)
    icl_l_o = count(calls, ICL, "loss", cfg.DATASETS[OTHER].label)
    icl_w_m = count(calls, ICL, "win", cfg.DATASETS[MAIN].label)
    icl_l_m = count(calls, ICL, "loss", cfg.DATASETS[MAIN].label)
    icl_top = top_m.get(ICL, 0) + top_o.get(ICL, 0)

    # The CheMeleon arms against the reference: frozen-and-read, and fine-tuned.
    cpfn_w, cpfn_l = count(calls, CHEMPFN, "win"), count(calls, CHEMPFN, "loss")
    chem_w, chem_l = count(calls, CHEM, "win"), count(calls, CHEM, "loss")
    chem_w_m = count(calls, CHEM, "win", cfg.DATASETS[MAIN].label)
    chem_w_o = count(calls, CHEM, "win", cfg.DATASETS[OTHER].label)
    chem_top = top_m.get(CHEM, 0) + top_o.get(CHEM, 0)
    cpfn_top = top_m.get(CHEMPFN, 0) + top_o.get(CHEMPFN, 0)

    gain = calls[calls["arm"] == V4].pivot_table(index="dataset", columns="metric",
                                                 values="gain", aggfunc="mean")
    step = prog["v3_to_v4"]
    step35 = prog["v35_to_v4"]
    step_icl = prog["icl_to_v4"] if "icl_to_v4" in prog else None
    step_enc = prog["ref_over_chem_icl"] if "ref_over_chem_icl" in prog else None
    step_tune = prog["chem_ft_over_icl"] if "chem_ft_over_icl" in prog else None
    step_chem_ft = prog["ref_over_chem_ft"] if "ref_over_chem_ft" in prog else None
    icl_lede = "" if step_icl is None else (
        " And the whole distance from TabICL to TabPFN 4 — a change of model family, "
        f"not of version — is {step_icl.median():+.3f} R², about what the three TabPFN "
        "generations are worth put together.")
    enc_lede = "" if step_enc is None else (
        " Change the representation under the reference's own head instead — "
        f"CheMeleon's frozen fingerprint in place of Monroe's embedding — and R² moves "
        f"by a median {step_enc.median():.3f} — ten times the gap between the two "
        "families of head, and twelve times a generation of TabPFN.")
    to_bio = prog["v4_to_bio"]
    lead = prog["ref_over_lgbm"]

    # Where TabPFN 4 gains and loses most, by R2, for the prose.
    best_ep = prog.loc[step.idxmax()]
    worst_ep = prog.loc[step.idxmin()]

    # Does the generation step track how little training data an endpoint has?
    size = results("size_effect.csv")
    rho = spearmanr(size["n_fit"], size["v3_to_v4"])
    rho_size, p_size = rho.statistic, rho.pvalue
    small_step = size.nsmallest(3, "n_fit")["v3_to_v4"].median()
    large_step = size.nlargest(3, "n_fit")["v3_to_v4"].median()

    # The folds the protocol asks for, which is what the arm actually ran; the
    # timing log covers fewer, for the reasons the cost section gives.
    n_protocol = (sum(len(d.targets) for d in cfg.DATASETS.values())
                  * cfg.N_REPEATS * cfg.N_SPLITS)
    credits = int(sizes["credits"].sum()) if not sizes.empty else 0
    folds_run = int(sizes["folds"].sum()) if not sizes.empty else 0
    at_floor = int((sizes["credits_per_fold"] <= cfg.CREDIT_FLOOR + 1).sum()) if not sizes.empty else 0
    total_min = 0.0
    if not sizes.empty:
        total_min = sum(
            pd.read_csv(cfg.paths(n).timing).query("method == @V4")["seconds"].sum()
            for n in cfg.DATASETS if cfg.paths(n).timing.exists()) / 60

    pending = ""
    if V4 not in METHODS:
        pending = ('<div class="panel howto"><h3>The arm is still running</h3>'
                   "<p>The TabPFN 4 arm is still being fitted. This page covers the "
                   "imported arms and will be rebuilt when it lands.</p></div>")

    family_block = []
    if fam is not None:
        fam_r2 = fam[(fam["arm"] == V4) & (fam["metric"] == "r2")]
        v4_icl_w = count(fam, V4, "win")
        v4_icl_l = count(fam, V4, "loss")
        ref_icl_w = count(fam, REF, "win")
        ref_icl_l = count(fam, REF, "loss")
        icl_best = prog.loc[step_icl.idxmax()]
        icl_worst = prog.loc[step_icl.idxmin()]
        family_block = [
            "<h2>How wide is a generation, next to a different family?</h2>",
            f"<p>A median step of {step.median():+.3f} R² is hard to read on its own. "
            "It needs a ruler, and the natural one is a head that is not a TabPFN at "
            "all. TabICL" + ref("tabicl") + " is an in-context tabular model from a "
            "different group and a different architecture, and it has been run over "
            "these exact embeddings and these exact folds — by the same script that "
            "fitted the TabPFN 3 and 3.5 arms, from the authors' own package at its own "
            "defaults, one of which is the eight ensemble members every arm here but "
            "TabPFN 4 uses. The study on " + LINK_HEADS + " ran that same TabICL "
            "checkpoint again through NVIDIA's independent port, and the two "
            "implementations landed within 0.008 R² of each other, so what follows is a "
            "property of the model rather than of one wrapper.</p>",
            paired_r2_table(fam_r2, ICL, V4, "Δ, 4 − ICL"),
            f"<p>TabPFN 4 is ahead of TabICL on {v4_icl_w} of {n_calls} paired calls "
            f"and behind on {v4_icl_l}, for a median {step_icl.median():+.3f} R², "
            f"positive on {int((step_icl > 0).sum())} of {len(step_icl)} endpoints. "
            "Set that against the generation steps on the same endpoints: TabPFN 3 to 4 "
            f"is {step.median():+.3f} and 3.5 to 4 is {step35.median():+.3f}. Crossing "
            "from one family of in-context model to another is worth about what three "
            "generations of TabPFN are worth, and both are small beside the "
            f"{to_bio.median():+.3f} R² that fine-tuning a 3D encoder is worth"
            + ("" if step_enc is None else
               f" and the {step_enc.median():.3f} that changing the representation "
               "under one head is, which is the next section")
            + ".</p>",
            f"<p>The gap is not evenly spread. TabPFN 4's largest margin is "
            f"{PLAIN.get(icl_best['endpoint'], icl_best['endpoint'])} on "
            f"{icl_best['dataset']} at {icl_best['icl_to_v4']:+.3f} R² — the same "
            "permeability endpoint where it also beats the fine-tuned model — and "
            "TabICL's largest is "
            f"{PLAIN.get(icl_worst['endpoint'], icl_worst['endpoint'])} on "
            f"{icl_worst['dataset']} at {abs(icl_worst['icl_to_v4']):.3f}, which is one "
            "of the two endpoints where TabPFN 4 also loses to its own reference. That "
            "endpoint is not evidence for a family; it is an endpoint that dislikes "
            "TabPFN 4 in particular.</p>",
            f"<p>Against the TabPFN 3 reference, TabICL wins {icl_w} of {n_calls} calls "
            f"and loses {icl_l} — the only head on this embedding that comes out "
            f"behind the reference overall, and the split is by data set rather than by "
            f"endpoint: {icl_w_m} wins and {icl_l_m} losses on ExpansionRx against "
            f"{'no wins' if icl_w_o == 0 else str(icl_w_o) + ' wins'} and {icl_l_o} "
            "losses on Biogen. A head can be competitive on one collection of molecules "
            "and clearly behind on another, which is the same warning the two data sets "
            "give about the TabPFN generations.</p>",
        ]

    encoder_block = []
    if chem is not None and step_enc is not None:
        chem_r2 = chem[(chem["arm"] == REF) & (chem["metric"] == "r2")]
        ref_cpfn_w = count(chem, REF, "win")
        ref_cpfn_l = count(chem, REF, "loss")
        tune_w = count(chem, CHEM, "win")
        tune_l = count(chem, CHEM, "loss")
        enc_best = prog.loc[step_enc.idxmax()]
        enc_worst = prog.loc[step_enc.idxmin()]
        encoder_block = [
            "<h2>And next to a different encoder?</h2>",
            "<p>TabICL changes the head's family. The other thing this comparison can "
            "change is the representation beneath it, and the table below changes it "
            "while holding the head fixed at the reference's own: TabPFN 3 over "
            "CheMeleon's" + ref("chemeleon") + " frozen fingerprint instead of Monroe's "
            "frozen embedding, same eight ensemble members, same temperature, same "
            "folds, same test molecules. It is not a new run — it is the global baseline "
            "of " + LINK_MOLPAIR + ref("molpair") + ", imported at its per-fold "
            "metrics, because that study regenerates its predictions rather than "
            "tracking them and re-running the arm would change its seeds.</p>",
            paired_r2_table(chem_r2, CHEMPFN, REF, "Δ, Monroe − CheMeleon"),
            f"<p>Monroe's representation wins {ref_cpfn_w} of {n_calls} paired calls "
            f"against CheMeleon's and loses {ref_cpfn_l}, for a median "
            f"{step_enc.median():.3f} R², ahead on {int((step_enc > 0).sum())} of "
            f"{len(step_enc)} endpoints. That is the number every other comparison on "
            f"this page should be read against: about ten times the family gap "
            f"({step_icl.median():+.3f} from TabICL to TabPFN 4) and about twelve times "
            f"a generation of head ({step.median():+.3f} from TabPFN 3 to 4). The "
            "widest single endpoint is "
            f"{PLAIN.get(enc_best['endpoint'], enc_best['endpoint'])} on "
            f"{enc_best['dataset']} at {enc_best['ref_over_chem_icl']:+.3f} R², and "
            f"CheMeleon's frozen fingerprint is ahead on only "
            f"{int((step_enc < 0).sum())}, both ExpansionRx binding endpoints, the "
            "wider being "
            f"{PLAIN.get(enc_worst['endpoint'], enc_worst['endpoint'])} at "
            f"{abs(enc_worst['ref_over_chem_icl']):.3f}.</p>",
            f"<p>The same encoder fine-tuned rather than read in context recovers part "
            f"of that: training CheMeleon's message passing end to end is worth a median "
            f"{step_tune.median():+.3f} R² over reading it frozen, and it wins "
            f"{tune_w} of {n_calls} calls against its own frozen self. It does not close "
            f"the gap. Fine-tuned CheMeleon is still a median {step_chem_ft.median():.3f} "
            f"R² behind the frozen Monroe embedding read in context, wins {chem_w} of "
            f"{n_calls} calls against the reference and loses {chem_l} — and all "
            f"{chem_w_m} of those wins are on ExpansionRx, "
            f"{'none' if chem_w_o == 0 else str(chem_w_o)} of 18 on Biogen. Pick the "
            "better representation and freeze it, or pick the weaker one and spend "
            "gradients on it: on these endpoints the first is the better trade.</p>",
            "<h3>Everything this page prices, on one scale</h3>",
            "<p>Median difference in R² over the 15 endpoints, each from the pair that "
            "isolates it, smallest first.</p>",
            ladder_table(prog),
            "<p>The ordering is the argument. A generation of head and a change of head "
            "family are the two smallest things on the list, and they are the two things "
            "a model release is about. Fine-tuning a whole 3D encoder, and fine-tuning "
            "the other pre-trained encoder instead of reading it in context, are worth "
            "three to four times as much. Changing which frozen encoder the head reads "
            "is worth ten times as much, and changing representation and model together "
            "— Morgan counts and LightGBM for Monroe and TabPFN 3 — twenty.</p>",
        ]

    control_block = []
    control_path = cfg.PROJECT_DIR / "results" / "estimator_control.csv"
    if control_path.exists():
        control = pd.read_csv(control_path)
        ctl_r2 = control[control["metric"] == "r2"]
        ctl_sig = int((control["p"] < 0.05).sum())
        control_block = [
            "<h2>The one setting that is not the reference's</h2>",
            "<p>Every other in-context arm here ran at eight ensemble members: TabPFN "
            "3 and 3.5 at Monroe's own <code>n_estimators = 8</code>, TabICL at the "
            "eight its own package defaults to, and CheMeleon + TabPFN 3 at the eight "
            "MolPAIR's recipe specifies. This arm runs at four. That is TabPFN 4's "
            "own default, and it is also the only count the credit budget covers: at "
            "720 features the full protocol costs 4.5 million credits of a 5 million "
            "monthly allowance at four estimators, and 6.0 million at eight. So a "
            "difference between TabPFN 4 and the reference on this page is a difference "
            "in two things, and the question is how much of it the second one "
            "explains.</p>",
            "<p>There is a corner of the protocol where the answer is free. A request is "
            f"charged at least {cfg.CREDIT_FLOOR:,} credits whatever its size, and on the "
            "smallest endpoints every fold prices at exactly that floor at both counts. "
            "So eight estimators were run there too, on the same folds the arm was "
            "scored on, at no extra cost:</p>",
            control_table(control),
            f"<p>Doubling the ensemble moves the mean R² by "
            f"{ctl_r2['gain'].mean():+.4f} on these endpoints, with the largest single "
            f"shift {ctl_r2['gain'].abs().max():.4f}, and "
            + (f"{ctl_sig} of {len(control)} endpoint × metric combinations reach "
               "p &lt; 0.05" if ctl_sig else
               f"none of the {len(control)} endpoint × metric combinations reaches "
               "p &lt; 0.05")
            + ". That is a bound from the smallest endpoints, where in-context "
            "learning has the least context to ensemble over, so it does not "
            "license an extrapolation to LogD. Nothing on this page is corrected by "
            "it; it is reported so a reader can see the size of what is not being "
            "held fixed.</p>",
        ]

    parts = [
        "<title>The Fourth TabPFN</title>",
        f"<style>{page_kit.CSS}</style>",
        '<div class="wrap">',
        '<p class="eyebrow">Tabular foundation models · 5×5 cross validation · two data sets</p>',
        "<h1>The fourth TabPFN</h1>",
        '<p class="lede">The strongest arm this project has run is not a fine-tuned '
        "network. It is a frozen molecular encoder, Monroe" + ref("monroe")
        + ", read in context by TabPFN" + ref("tabpfn") + " — and in "
        + LINK_HEADS + ", exchanging it for any of six other in-context models moved R² "
        "by a median of 0.042 per endpoint, against 0.208 for the representation. The "
        "head is the small lever. So what does the newest one do with it? TabPFN 4"
        + ref("tabpfn4") + " reads the same 720-dimensional embedding of the same "
        f"molecules on the same {n_protocol} folds as TabPFN 3 and 3.5, with TabICL"
        + ref("tabicl") + " — an in-context head from outside the TabPFN family, over "
        "the same embedding again — as the ruler a generation step has to be measured "
        "against, and Atom-JEPA-Bio" + ref("atomjepabio") + ", the best arm in the "
        "project, beside them to ask whether three generations of head are enough to "
        f"catch a fine-tuned 3D encoder. Against the TabPFN 3 reference TabPFN 4 wins "
        f"{v4_w} of {n_calls} paired calls and loses {v4_l} — but TabPFN 3.5, the "
        f"generation before it, wins {v35_w} and loses {v35_l} against the same "
        f"reference, and the step from 3.5 to 4 has a median of "
        f"{step35.median():+.3f} R². On this problem the fourth generation is where the "
        f"series stops moving.{icl_lede}{enc_lede}</p>",
        '<div class="facts">'
        f'<div class="fact"><b>{len(VERSIONS)}</b><span>TabPFN generations</span></div>'
        f'<div class="fact"><b>{len(HEADS)}</b><span>in-context heads</span></div>'
        f'<div class="fact"><b>{ENCODERS}</b>'
        f"<span>frozen encoder{'s' if ENCODERS > 1 else ''}</span></div>"
        '<div class="fact"><b>15</b><span>endpoints</span></div>'
        f'<div class="fact"><b>{n_protocol}</b><span>API folds</span></div>'
        f'<div class="fact"><b>{cfg.BILLED_AFTER_ARM / 1e6:.2f}M</b>'
        "<span>credits spent</span></div>"
        "</div>",
        pending,

        '<div class="panel howto"><h3>What differs between the arms, and what does not</h3>'
        "<p>Every arm is handed the same training molecules in every fold — the four "
        "fifths of the training set outside the held-out fifth that have a value for the "
        "endpoint — and is scored on the same untouched test set. Nothing is trained "
        "downstream in the in-context arms: each takes the labelled training rows as "
        "context and predicts the test rows in one forward pass, with no weight updates "
        "anywhere. So two arms that differ in one thing differ in one thing, and the "
        "page is built out of those pairs.</p>"
        "<p>Four heads read Monroe's frozen 720-dimensional embedding, cached once. "
        "Three are TabPFN generations: TabPFN 3, "
        "the reference the Monroe paper itself was written against; TabPFN 3.5; and "
        "TabPFN 4. The fourth is TabICL" + ref("tabicl") + ", which is not a TabPFN — a "
        "different group's in-context tabular model, run from its own package at its "
        "own defaults, carried in from " + LINK_SOURCE + ", where the first two were "
        "fitted as well. It is on the page to give the generation steps a scale.</p>"
        "<p>A second frozen encoder is read in context beside Monroe's, and it is on the "
        "page twice. CheMeleon" + ref("chemeleon") + " is a D-MPNN pre-trained on "
        "classical molecular descriptors, and a pre-trained encoder can be used two "
        "ways. Frozen, its 2,048-dimensional fingerprint — cut to 2,000 features by "
        "variance — is read by the reference's own head: TabPFN 3, eight ensemble "
        "members, the same 0.9 softmax temperature, imported from "
        + LINK_MOLPAIR + ref("molpair") + ", where it is that paper's own global "
        "baseline. Fine-tuned, the same pre-trained message passing becomes a multitask "
        "D-MPNN trained end to end on each assay family, carried in from "
        + LINK_SOURCE + ". One encoder against the other under one head is the "
        "page's longest ruler; one encoder used both ways prices fine-tuning against "
        "reading in context.</p>"
        "<p>Nothing is tuned. The TabPFN arms run at Monroe's own "
        "<code>default_ensemble_specs()</code>, which the reference arm was fitted at: "
        "the softmax temperature of 0.9 and the <code>output_type=\"mean\"</code> point "
        "estimate are carried over unchanged, and TabICL runs at its own package's "
        "defaults. One setting could not be carried over, and it has a "
        "section of its own below. LightGBM on Morgan counts is the floor every arm has "
        "to clear, and Atom-JEPA-Bio — a 39-million-parameter 3D encoder fine-tuned on "
        "ten conformers per molecule, carried unchanged from " + LINK_BIO + " — is the "
        "ceiling.</p></div>",

        "<h2>The scoreboard</h2>",
        "<p>Tukey HSD per endpoint and metric, counted the way every page on this site "
        "counts: a method is on top if the correction cannot separate it from the best "
        "mean, and it is only <em>best alone</em> if nothing else is on top with it. The "
        "tables show MAE, in the units of each endpoint.</p>",
        "<h3>ExpansionRx" + ref("expansion") + "</h3>",
        tukey_tally(s_main),
        metric_table(s_main, "mae", MAIN),
        figure("tukey_mae", "Tukey HSD on MAE, ExpansionRx. Each bar is a method's mean "
               "over 25 folds with an interval widened to cover every pairwise "
               "comparison at once. Blue is the best mean, grey cannot be separated from "
               "it, red is worse.", MAIN),
        "<h3>Biogen ADME" + ref("biogen") + "</h3>",
        tukey_tally(s_other),
        metric_table(s_other, "mae", OTHER),
        figure("tukey_mae", "Tukey HSD on MAE, Biogen ADME.", OTHER),
        f"<p>Atom-JEPA-Bio is on top of {bio_top} of the 45 endpoint × metric "
        f"combinations and alone on top of "
        f"{int(tally_counts(s_main).loc[BIO, 'alone'] + tally_counts(s_other).loc[BIO, 'alone'])} "
        f"of them. TabPFN 4 reaches the top of {v4_top}, the TabPFN 3 reference of "
        f"{ref_top} and TabPFN 3.5 of {top_m.get(V35, 0) + top_o.get(V35, 0)}; TabICL, "
        f"the head from outside the family, of {icl_top}. Of the arms that do not read "
        f"Monroe's embedding, fine-tuned CheMeleon is on top of {chem_top}, the same "
        f"encoder frozen and read in context of {cpfn_top}, and LightGBM "
        f"on Morgan counts of {top_m.get(LGBM, 0) + top_o.get(LGBM, 0)}. The two data "
        "sets do not agree about the head, and the disagreement is the shape of the "
        f"whole page: on ExpansionRx the three generations are on top of "
        f"{top_m.get(REF, 0)}, {top_m.get(V35, 0)} and {top_m.get(V4, 0)} of the 27 "
        "combinations in version order, so the correction separates them almost nowhere "
        f"— while on Biogen TabPFN 4 reaches {top_o.get(V4, 0)} of 18 "
        f"against the reference's {top_o.get(REF, 0)}, and is alone on top of "
        f"{int(tally_counts(s_other).loc[V4, 'alone'])}.</p>",

        "<h2>Against the reference</h2>",
        "<p>The scoreboard asks who is best. The question here is narrower: does "
        "swapping TabPFN 3 for a later generation help? The folds are the pairing, which "
        "is legitimate because every arm saw identical training molecules in all 25. A "
        "win or a loss is a paired <i>t</i>-test at p &lt; 0.05 on one endpoint and one "
        "metric, uncorrected, so read the counts as a direction rather than a verdict on "
        "any single cell.</p>",
        calls_table(calls),
        figure("delta_vs_reference_mae", "Each arm against Monroe + TabPFN 3 on "
               "ExpansionRx: mean paired MAE difference over 25 folds with a 95% "
               "interval, signed so that right of zero is better than the reference.",
               MAIN),
        figure("delta_vs_reference_mae", "The same on Biogen ADME.", OTHER),
        f"<p>TabPFN 4 is ahead of the reference on {v4_w_m} of 27 ExpansionRx "
        f"combinations and behind on {v4_l_m}, ahead on {v4_w_o} of 18 Biogen ones and "
        f"behind on {'none' if v4_l_o == 0 else v4_l_o}, for a mean gain of "
        f"{gain.loc[cfg.DATASETS[MAIN].label, 'r2']:+.3f} R² on ExpansionRx and "
        f"{gain.loc[cfg.DATASETS[OTHER].label, 'r2']:+.3f} on Biogen. TabPFN 3.5, the "
        f"intermediate generation, wins {v35_w} and loses {v35_l}; TabICL wins "
        f"{icl_w} and loses {icl_l}, the one head on Monroe's embedding that is behind "
        f"the reference on balance. Of the arms that read something else, fine-tuned "
        f"CheMeleon wins {chem_w} and loses {chem_l}, and the same encoder frozen and "
        f"read in context wins {cpfn_w} and loses {cpfn_l}. Atom-JEPA-Bio wins {bio_w} "
        f"and loses {bio_l}.</p>",

        "<h2>Three generations of one head</h2>",
        "<p>The three TabPFN arms differ in nothing but the checkpoint behind them, so "
        "the column of differences below is what a generation of tabular foundation "
        "model was worth on this problem. Mean R² over 25 folds; the leading generation "
        "on each endpoint is marked.</p>",
        progression_table(prog),
        f"<p>From TabPFN 3 to TabPFN 4 the median step is {step.median():+.3f} R², "
        f"positive on {int((step > 0).sum())} of {len(step)} endpoints. From 3.5 it is "
        f"{step35.median():+.3f}, positive on {int((step35 > 0).sum())}. The largest "
        f"single gain is {PLAIN.get(best_ep['endpoint'], best_ep['endpoint'])} on "
        f"{best_ep['dataset']} at {best_ep['v3_to_v4']:+.3f}, and the largest loss "
        f"{PLAIN.get(worst_ep['endpoint'], worst_ep['endpoint'])} on "
        f"{worst_ep['dataset']} at {worst_ep['v3_to_v4']:+.3f}. For scale, the "
        f"reference's own lead over LightGBM on Morgan counts — a change of both "
        f"representation and model — has a median of {lead.median():.3f} R² on the same "
        "endpoints. Three generations of head move this problem by a fraction of what "
        "the representation is worth, which is the same conclusion "
        + LINK_HEADS + " reached by swapping heads sideways rather than forward.</p>",
        f"<p>The series also stops improving before it ends. TabPFN 3.5 is ahead of the "
        f"reference on {v35_w} of {n_calls} calls and behind on {v35_l}, where TabPFN 4 "
        f"is ahead on {v4_w} and behind on {v4_l}; measured head to head, the step from "
        f"3.5 to 4 is {step35.median():+.3f} R² and positive on only "
        f"{int((step35 > 0).sum())} of {len(step35)} endpoints. Both newer generations "
        "beat TabPFN 3, and neither clearly beats the other. All six of TabPFN 4's "
        "losses to the reference are two ExpansionRx endpoints taken on every metric — "
        "mouse microsomal stability and mouse plasma protein binding, where it gives "
        f"back {abs(prog.loc[prog['endpoint'] == 'LOG_MLM', 'v3_to_v4'].iloc[0]):.3f} "
        f"and {abs(prog.loc[prog['endpoint'] == 'LOG_MPPB', 'v3_to_v4'].iloc[0]):.3f} "
        "R² — and TabPFN 3.5 is the better arm on both.</p>",
        "<p>One hypothesis worth ruling out: an in-context model is handed its training "
        "rows at prediction time rather than fitted to them, so a newer checkpoint might "
        "be expected to help most where there is least to go on. It is not what "
        f"happens. The step from TabPFN 3 to 4 has a Spearman ρ of {rho_size:+.2f} "
        f"(p = {p_size:.2f}) against an endpoint's mean training-set size, and the three "
        f"smallest endpoints move by a median {small_step:+.3f} R² against "
        f"{large_step:+.3f} for the three largest. Whatever the new checkpoint is doing, "
        "it is not rescuing the low-data endpoints.</p>",

        *family_block,
        *encoder_block,

        "<h2>Does the newest head catch the fine-tuned model?</h2>",
        "<p>Atom-JEPA-Bio" + ref("atomjepa", "atomjepabio") + " is the best arm in this "
        "project: a 3D equivariant encoder, pre-trained on 19 million conformers and "
        "then on 1,089 PCBA bioassays, fine-tuned end to end on each endpoint. It is "
        "carried here at its own per-fold predictions, so the comparison is on the same "
        "folds as everything else. The last two columns of the generations table are "
        "the answer.</p>",
        f"<p>The median gap from TabPFN 4 to Atom-JEPA-Bio is {to_bio.median():+.3f} R², "
        f"and Atom-JEPA-Bio is ahead on {int((to_bio > 0).sum())} of {len(to_bio)} "
        f"endpoints. Against the reference the fine-tuned arm wins {bio_w} of 45 calls "
        f"and loses {bio_l}, where TabPFN 4 wins {v4_w} and loses {v4_l}. "
        "Freezing an encoder and changing the head in front of it is cheap — no "
        "gradients, no conformers, one forward pass per fold — and three generations of "
        "that head have not closed the distance to fine-tuning a 3D model on this "
        "problem.</p>",
        "<p>The exception is worth naming, because it is not small. On the two "
        "ExpansionRx Caco-2 endpoints the ordering reverses hard: TabPFN 4 is ahead of "
        f"Atom-JEPA-Bio by "
        f"{abs(prog.loc[prog['endpoint'] == 'LOG_Caco_AB', 'v4_to_bio'].iloc[0]):.3f} R² "
        "on A→B permeability and "
        f"{abs(prog.loc[prog['endpoint'] == 'LOG_Caco_Efflux', 'v4_to_bio'].iloc[0]):.3f} "
        "on efflux, the largest gaps either way on the page, and it takes ExpansionRx "
        "mouse microsomal stability and Biogen MDR1 efflux ratio as well. The frozen "
        "encoder is not uniformly behind; it is behind on most endpoints and well ahead "
        "on permeability, which is where the fine-tuned 3D model is weakest.</p>",

        *control_block,

        "<h2>What it cost, and what the cost is made of</h2>",
        "<p>TabPFN 4 is API-only at launch" + ref("tabpfn4") + ": there are no local "
        "weights, so unlike every other head this project has run, this arm is a client "
        "of someone else's service and each fold is a metered request. That makes the "
        "cost structure worth printing, because it is not the one a GPU study has.</p>",
        cost_table(sizes, sizes) if not sizes.empty else "",
        f"<p>All {n_protocol} folds, {cfg.BILLED_AFTER_ARM:,} credits of a "
        f"{cfg.CREDIT_BUDGET:,} monthly budget by the account's own reckoning, and "
        f"{total_min:.0f} minutes of wall clock on a laptop-grade client — no GPU is "
        f"involved at this end. The table covers the {folds_run} folds the timing log "
        f"records, {credits:,} credits of that total; the rest is 17 folds run before "
        "the log existed and one request the service abandoned, which was charged "
        f"without returning a prediction. The striking line is the last column: "
        f"every one of the {len(sizes)} endpoints prices at "
        f"exactly the {cfg.CREDIT_FLOOR:,}-credit minimum per request, whatever its "
        "size — a 188-molecule endpoint and a 4,031-molecule one cost the same. Cost "
        "here is set by the number of requests, not the number of molecules, and the "
        f"number of requests is set by the protocol: {cfg.N_REPEATS}×{cfg.N_SPLITS} "
        "replicates per endpoint. Rigour is the line item. A single fit per endpoint, "
        "which is what most papers report, would have cost a twenty-fifth of this and "
        "told us far less. At eight estimators the floor stops binding on all but three "
        "endpoints, which is both why the full protocol costs 6.0 million there and why "
        "the control above was free.</p>",

        "<h2>What this does and does not say</h2>",
        '<div class="panel howto">'
        "<h3>Scope</h3>"
        "<p><b>Two representations, not a survey.</b> Every head comparison here "
        "happens over Monroe's embedding, and the second encoder is one other encoder, "
        "used both ways. Whether TabPFN 4's margin over TabPFN 3 holds on fingerprints, "
        "descriptors or a third encoder is not tested, and heads can rank differently on "
        "different inputs — which is the point of putting a representation step on the "
        "same scale as the head steps rather than asserting one is bigger.</p>"
        "<p><b>Four estimators, not eight.</b> The one setting that differs from the "
        "reference, for the budget reason given above, bounded on the endpoints where "
        "the bound is free and not extrapolated past them.</p>"
        "<p><b>One head from outside the family.</b> TabICL is a single point of "
        "comparison, run at its own defaults and imported rather than re-fitted. It "
        "gives the generation steps a scale; it does not make the TabPFN family's "
        "position a general fact about in-context models. "
        "The study on " + LINK_HEADS + " puts six more of them on the same "
        "folds.</p>"
        "<p><b>One arm imported at the fold level.</b> Every other arm here is carried "
        "in as its per-fold predictions, which is what lets this study recompute the "
        "metrics itself. CheMeleon + TabPFN 3 is carried in as the per-fold metrics "
        "instead, because the study that ran it treats its prediction files as "
        "regenerable and does not keep them. Every figure, tally and test on this page "
        "consumes fold-level numbers, and each imported fold is checked against this "
        "study's own — same endpoint, same 25 folds, same test-set size — so nothing "
        "downstream is weaker for it. What is missing is the per-molecule residuals for "
        "that one arm.</p>"
        "<p><b>Defaults only, and no Thinking mode.</b> Nothing is tuned. TabPFN 4 also "
        "ships a higher-effort <em>Thinking</em> mode with its own token budget and a "
        "ten-per-minute fit limit; running it over 375 folds does not fit in the same "
        "allowance, so it is not an arm and nothing here speaks to it.</p>"
        "<p><b>A service, not a checkpoint.</b> Every other arm in this project can be "
        "re-run from weights on disk. This one cannot: it is whatever "
        "<code>v4_default</code> served on the day it ran, and a provider may change "
        "that behind the name. The per-fold predictions in the repository are the "
        "record. Open weights are promised" + ref("tabpfn4") + " and would make this "
        "arm reproducible in the ordinary sense.</p>"
        "</div>",

        f'<p class="footnote">Reported the way {LINK_BLOG} and the protocol paper it '
        "points at" + ref("tukey") + " argue comparisons should be: distributions over "
        "folds, simultaneous confidence intervals, paired tests on the folds, and no "
        "bolded maxima. Where two methods cannot be separated, both are reported as "
        "tied.</p>",
        '<p class="repo">Code, per-fold metrics and every figure: '
        '<a href="https://github.com/patwalters/model-validation-central/tree/main/studies/tabpfn4">'
        "studies/tabpfn4</a>.</p>",
        "<h2>References</h2>",
        page_kit.render_references(REFERENCES),
        "</div>",
    ]
    return "\n".join(p for p in parts if p)


def main() -> None:
    PAGE.parent.mkdir(parents=True, exist_ok=True)
    html = build()
    PAGE.write_text(html)
    print(f"wrote {PAGE} ({len(html) / 1e6:.1f} MB)")
    if V4 in METHODS:
        PUBLISHED.write_text(html)
        print(f"published {PUBLISHED.relative_to(PUBLISHED.parents[2])}")
    else:
        print("not published: an interim page, built with the API arm skipped")


if __name__ == "__main__":
    main()
