"""Shared configuration for the TabPFN 4 comparison.

TabPFN 4 (Prior Labs, November 2026) is the fourth generation of the tabular
foundation model that reads a table of labelled rows and a table of unlabelled
ones and predicts the second from the first in one forward pass, with no weights
updated. It is the head in the strongest arm this project has run: `monroe`, the
frozen 720-d Monroe encoder read by TabPFN 3, which is on top of 21 of 27
ExpansionRx combinations and all 18 Biogen ones in
`expansion-ml-comparison`.

So this study changes one thing. Every arm reads the same frozen Monroe
embedding of the same molecules, on the same 5x5 folds, with the same fit and
test masks as every other study here, and the question is whether the newer
head reads that embedding better -- and whether a frozen encoder plus the newest
in-context head catches the best fine-tuned model in the project,
Atom-JEPA-Bio.

  imported from earlier studies, not re-run
    lgbm           LightGBM on Morgan count fingerprints -- the floor
    chemprop_st    single-task D-MPNN                  } carried for the
    chemprop       multitask D-MPNN                    } cross-study overview
                                                       } table only
    chemeleon      CheMeleon's message passing, fine-tuned as a multitask D-MPNN
    molpair_global CheMeleon frozen, read in context by TabPFN 3
    monroe         Monroe + TabPFN 3, the reference
    monroe35       Monroe + TabPFN 3.5
    monroe_tabicl  Monroe + TabICL, an in-context head from outside TabPFN
    bio_ft         Atom-JEPA-Bio, fine-tuned -- the best arm in the project

  fitted here, over the same embeddings
    monroe_tabpfn4  Monroe + TabPFN 4

`monroe`, `monroe35` and `monroe_tabpfn4` are three generations of one head on
one representation, which is what makes the progression readable: v3 and v3.5
were run locally from the `tabpfn` package by `09_run_monroe.py` in
`expansion-ml-comparison`, and v4 runs here.

`monroe_tabicl` is the fourth in-context arm and the one that is not a TabPFN:
TabICL, run from the authors' own `tabicl` 2.1.1 package by the same
`09_run_monroe.py --head tabicl`, over the same cached embeddings and the same
folds. It is here because the generation question has a scale problem on its
own -- a step of a few thousandths of R^2 means little with nothing to measure
it against -- and the distance to a head from a different family is the natural
ruler. `sdm-tabular` ran the same TabICL checkpoint through NVIDIA's `sdm` port
and put the two implementations within 0.008 R^2, so this arm's position is not
an artefact of one wrapper.

The two CheMeleon arms are the second ruler, and the longer one. `molpair_global`
is CheMeleon frozen and read in context by TabPFN 3 -- the same head as the
reference, over a different representation -- so the pair `monroe` against
`molpair_global` changes the encoder and nothing else, where the TabPFN
generations change the head and nothing else. `chemeleon` is the same
pre-trained encoder used the other way, as the initialisation of a D-MPNN that
is then fine-tuned, so the pair `chemeleon` against `molpair_global` prices
fine-tuning an encoder against reading it in context. Both are imported:
`chemeleon` from `expansion-ml-comparison`, where it was fitted, and
`molpair_global` from `molpair`, where it is that paper's own global baseline.

Where TabPFN 4 is not the only thing that changed
-------------------------------------------------
TabPFN 4 is API-only at launch -- there are no local weights -- so this arm is
computed by Prior Labs' service through `tabpfn-client`, and it is metered. At
720 features the full protocol costs 4.5M of a 5M monthly credit budget with
`n_estimators=4`, and 6.0M with 8, so 8 does not fit. The reference arms ran at
Monroe's own `default_ensemble_specs()`: `n_estimators=8`,
`softmax_temperature=0.9`. This arm keeps that temperature and that
`output_type`, so the estimator count is the one setting that differs, and 4 is
TabPFN 4's own default.

That confound is measured rather than argued about. `--n-estimators 8` on the
three endpoints whose folds price at the metering floor -- where 4 and 8 cost
the same 12,000 credits a request -- gives an estimator-count control at no
extra cost per fold, and `05_estimator_control.py` reports it.

Evaluation protocol
-------------------
Unchanged from the source repository. The `ds` column fixes a train/test split.
The 25 replicates come from 5 repeats of 5-fold `GroupKFold` over the
`ds == 'train'` molecules, grouped by cluster: four fifths are the training set
and every model is scored on the *same* held-out `ds == 'test'` molecules. The
held-out fifth is unused, as it is for LightGBM and Monroe -- an in-context
model has no training loop to stop early.
"""

import os
from dataclasses import dataclass
from pathlib import Path

# --- data sets -----------------------------------------------------------
#     python 01_run_tabpfn4.py                      # expansion
#     ADME_DATASET=biogen python 01_run_tabpfn4.py  # Biogen


@dataclass(frozen=True)
class DataSet:
    """One collection of molecules and endpoints, and how to group them."""

    name: str
    label: str
    targets: list[str]
    groups: dict[str, list[str]]

    @property
    def group_of(self) -> dict[str, str]:
        return {t: g for g, ts in self.groups.items() for t in ts}


DATASETS = {
    "expansion": DataSet(
        name="expansion",
        label="ExpansionRx",
        targets=[
            "LogD",
            "LogS",
            "LOG_HLM",
            "LOG_MLM",
            "LOG_Caco_AB",
            "LOG_Caco_Efflux",
            "LOG_MPPB",
            "LOG_MBPB",
            "LOG_MGMB",
        ],
        groups={
            "physchem_binding": ["LogD", "LogS", "LOG_MPPB", "LOG_MBPB", "LOG_MGMB"],
            "metabolism": ["LOG_HLM", "LOG_MLM"],
            "permeability": ["LOG_Caco_AB", "LOG_Caco_Efflux"],
        },
    ),
    "biogen": DataSet(
        name="biogen",
        label="Biogen ADME",
        targets=[
            "LOG_SOL",
            "LOG_HLM",
            "LOG_RLM",
            "LOG_MDR1_ER",
            "LOG_HPPB",
            "LOG_RPPB",
        ],
        groups={
            "physchem_binding": ["LOG_SOL", "LOG_HPPB", "LOG_RPPB"],
            "metabolism": ["LOG_HLM", "LOG_RLM"],
            "permeability": ["LOG_MDR1_ER"],
        },
    ),
}

DATASET = os.environ.get("ADME_DATASET", "expansion")
if DATASET not in DATASETS:
    raise SystemExit(
        f"unknown ADME_DATASET {DATASET!r} -- choose from {', '.join(DATASETS)}"
    )
ACTIVE = DATASETS[DATASET]

# --- paths ---------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent

# Where the folds, the molecule table, the Monroe embeddings and most of the
# imported arms come from. 00_import_baselines.py copies them in once.
SOURCE_REPO = Path(
    os.environ.get("ADME_SOURCE_REPO", PROJECT_DIR.parent / "expansion-ml-comparison")
).expanduser()
# Atom-JEPA-Bio's fine-tuned arm lives in its own study.
BIO_SOURCE_REPO = Path(
    os.environ.get("ADME_BIO_REPO", PROJECT_DIR.parent / "atom-jepa-bio")
).expanduser()
# The embedding cache is written by `09_run_monroe.py --embed` in
# expansion-ml-comparison, but it is a regenerated artefact that no study
# tracks, so it is copied from whichever study still has it on disk rather
# than re-encoding 11,129 molecules to get a file that already exists.
EMBED_SOURCE_REPO = Path(
    os.environ.get("ADME_EMBED_REPO", PROJECT_DIR.parent / "sdm-tabular")
).expanduser()
# The MolPAIR study, where a frozen CheMeleon fingerprint was read in context by
# TabPFN 3 as that paper's own global baseline. That study does not track its
# per-fold predictions, so this arm arrives as per-fold metrics; see
# METRICS_ONLY below.
MOLPAIR_SOURCE_REPO = Path(
    os.environ.get("ADME_MOLPAIR_REPO", PROJECT_DIR.parent / "molpair")
).expanduser()

DATA_DIR = PROJECT_DIR / "data" / DATASET
FOLD_DIR = PROJECT_DIR / "folds" / DATASET
PRED_DIR = PROJECT_DIR / "predictions" / DATASET
RESULTS_DIR = PROJECT_DIR / "results" / DATASET
LOG_DIR = PROJECT_DIR / "logs" / DATASET
# Runs that are controls rather than arms live outside predictions/, so
# 02_collect_metrics.py does not sweep them into every figure.
CONTROL_DIR = PROJECT_DIR / "controls" / DATASET

FIGURE_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"

MASTER_CSV = DATA_DIR / "master.csv"
FOLD_CSV = FOLD_DIR / "fold_assignments.csv"
# One 720-d Monroe embedding per molecule, in master.csv row order, written by
# `09_run_monroe.py --embed` in the source repository. Every head here reads it.
MONROE_NPZ = DATA_DIR / "monroe_embeddings.npz"

PREDICTIONS_PARQUET = RESULTS_DIR / "predictions_all.parquet"
FOLD_METRICS_CSV = RESULTS_DIR / "fold_metrics.csv"
# Wall clock and credits per fold, one row per (method, endpoint, repeat, fold).
TIMING_CSV = RESULTS_DIR / "timing.csv"


@dataclass(frozen=True)
class Paths:
    """Where one data set's outputs live, for the page builder."""

    dataset: DataSet
    results: Path

    @property
    def figures(self) -> Path:
        return self.results / "figures"

    @property
    def tables(self) -> Path:
        return self.results / "tables"

    @property
    def fold_metrics(self) -> Path:
        return self.results / "fold_metrics.csv"

    @property
    def timing(self) -> Path:
        return self.results / "timing.csv"


def paths(name: str) -> Paths:
    if name not in DATASETS:
        raise SystemExit(f"unknown data set {name!r} -- choose from {', '.join(DATASETS)}")
    return Paths(DATASETS[name], PROJECT_DIR / "results" / name)


# --- data columns --------------------------------------------------------
SMILES_COL = "SMILES"
ID_COL = "Name"
SET_COL = "ds"
CLUSTER_COL = "cluster"

TARGET_COLS = list(ACTIVE.targets)
TARGET_GROUPS = {group: list(targets) for group, targets in ACTIVE.groups.items()}
GROUPS = list(TARGET_GROUPS)
GROUP_OF = dict(ACTIVE.group_of)

assert sorted(GROUP_OF) == sorted(TARGET_COLS), "TARGET_GROUPS must cover TARGET_COLS exactly"

# --- methods -------------------------------------------------------------
LGBM_METHOD = "lgbm"
# The two ways of using one other pre-trained encoder: CheMeleon's message
# passing fine-tuned as a D-MPNN, and the same encoder frozen and read in
# context by the reference head.
CHEMELEON_METHOD = "chemeleon"
CHEMELEON_PFN_METHOD = "molpair_global"
MONROE_METHOD = "monroe"
MONROE35_METHOD = "monroe35"
# Not a TabPFN: TabICL over the same embeddings, imported from the study where
# the three TabPFN generations were fitted.
MONROE_TABICL_METHOD = "monroe_tabicl"
BIO_FT_METHOD = "bio_ft"
TABPFN4_METHOD = "monroe_tabpfn4"

# The arms imported from earlier studies, and whether each writes one
# prediction file per endpoint (single-task) or one per assay family.
# bio_ft writes one file per endpoint although it is one multitask model.
BASELINE_IS_SINGLE_TASK = {
    LGBM_METHOD: True,
    "chemprop_st": True,
    "chemprop": False,
    CHEMELEON_METHOD: False,
    MONROE_METHOD: True,
    MONROE35_METHOD: True,
    MONROE_TABICL_METHOD: True,
    BIO_FT_METHOD: True,
}
BASELINE_METHODS = list(BASELINE_IS_SINGLE_TASK)
# Which study each imported arm is copied from.
BASELINE_SOURCE = {m: "source" for m in BASELINE_METHODS}
BASELINE_SOURCE[BIO_FT_METHOD] = "bio"

# Arms that arrive as per-fold metrics rather than as per-fold predictions,
# and the study each is read from. The MolPAIR study regenerates its prediction
# files and does not track them, so re-running that arm is the only way to get
# them back -- and re-running it would answer a different question, since two
# runs differ by their seeds. Its `fold_metrics.csv` is tracked, and the 25
# per-fold numbers are what every figure and test on this page consumes, so the
# arm is imported at that level and nothing downstream can tell the difference.
# 02_collect_metrics.py checks each imported fold against the arms computed
# here: same endpoints, same 25 folds, same test-set size.
METRICS_ONLY = {CHEMELEON_PFN_METHOD: "molpair"}
METRICS_ONLY_SOURCE = {"molpair": MOLPAIR_SOURCE_REPO}
# Where 00_import_baselines.py leaves them for 02_collect_metrics.py.
IMPORTED_METRICS_CSV = DATA_DIR / "imported_fold_metrics.csv"

METHOD_LABELS = {
    LGBM_METHOD: "LightGBM + Morgan",
    "chemprop_st": "ChemProp single-task",
    "chemprop": "ChemProp multi-task",
    CHEMELEON_METHOD: "ChemProp + CheMeleon",
    CHEMELEON_PFN_METHOD: "CheMeleon + TabPFN 3",
    MONROE_METHOD: "Monroe + TabPFN 3",
    MONROE35_METHOD: "Monroe + TabPFN 3.5",
    TABPFN4_METHOD: "Monroe + TabPFN 4",
    MONROE_TABICL_METHOD: "Monroe + TabICL",
    BIO_FT_METHOD: "Atom-JEPA-Bio fine-tuned",
}

ALL_METHODS = list(METHOD_LABELS)

# What the report compares. The two from-scratch chemprop arms are carried for
# the cross-study overview, not for this page's question; LightGBM stays as the
# floor. The order is the page's argument: the floor, then the other encoder
# used both ways, then the heads over Monroe, then the fine-tuned ceiling.
METHODS = [LGBM_METHOD, CHEMELEON_METHOD, CHEMELEON_PFN_METHOD,
           MONROE_METHOD, MONROE35_METHOD, TABPFN4_METHOD,
           MONROE_TABICL_METHOD, BIO_FT_METHOD]

# Arms to leave off the report while they are still running, so an interim page
# can be built from the ones that are finished:
#
#     ADME_SKIP=monroe_tabpfn4 python 03_report.py
SKIP = [m for m in os.environ.get("ADME_SKIP", "").split(",") if m]
unknown_skip = set(SKIP) - set(METHODS)
if unknown_skip:
    raise SystemExit(f"ADME_SKIP names unknown arms: {', '.join(sorted(unknown_skip))}")
METHODS = [m for m in METHODS if m not in SKIP]

# --- TabPFN 4 ------------------------------------------------------------
EMBEDDING_DIM = 720

# TabPFN 4 is API-only at launch, so the arm is a client of Prior Labs'
# service. The model is named by `model_path`, not by an installed checkpoint.
TABPFN4_MODEL = "v4_default"
MIN_CLIENT = (0, 11, 2)

# Monroe's own `default_ensemble_specs()` is
# `[{"pca_evr": 1.0, "n_estimators": 8, "softmax_temperature": 0.9}]`, and the
# v3 and v3.5 arms ran at it. `pca_evr=1.0` keeps every component, so it asks
# for nothing the client has to do. The temperature is carried over unchanged.
# The estimator count is 4 -- TabPFN 4's own default, and what the metering
# budget allows over 375 folds. See the module docstring.
SOFTMAX_TEMPERATURE = 0.9
N_ESTIMATORS = 4
OUTPUT_TYPE = "mean"

# Each request is charged at least this many credits whatever its size, so on a
# small endpoint the estimator count is free. The three endpoints whose every
# fold prices at the floor, measured by `fold_cost_estimates.csv`:
CREDIT_FLOOR = 12_000
# What the account was actually billed, read from `get_api_usage()` at the end of
# each phase. `timing.csv` under-counts it: 17 folds were run before the timing
# log existed, and one request the service abandoned was charged without
# returning a prediction, so the account is the figure of record.
BILLED_AFTER_ARM = 4_524_000
BILLED_AFTER_CONTROL = 4_704_000
CREDIT_BUDGET = 5_000_000
FLOOR_ENDPOINTS = {
    "expansion": ["LOG_MGMB"],
    "biogen": ["LOG_HPPB", "LOG_RPPB"],
}

# --- cross validation ----------------------------------------------------
N_REPEATS = 5
N_SPLITS = 5
RANDOM_SEED = 0xF00D

REPEATS = list(range(N_REPEATS))
FOLDS = list(range(N_SPLITS))


def fold_seed(repeat: int, fold: int) -> int:
    """A distinct, reproducible seed for each of the 25 fold models."""
    return RANDOM_SEED + 100 * repeat + fold


# --- tidy prediction schema ---------------------------------------------
PRED_COLUMNS = [
    "method",
    "endpoint",
    "repeat",
    "fold",
    ID_COL,
    SMILES_COL,
    "y_true",
    "y_pred",
]

METRICS = ["r2", "spearman", "mae"]
METRIC_HIGHER_IS_BETTER = {"r2": True, "spearman": True, "mae": False}
METRIC_LABELS = {"r2": "$R^2$", "spearman": "Spearman $\\rho$", "mae": "MAE"}


def pred_csv(method: str, name: str, repeat: int, fold: int) -> Path:
    """Tidy predictions for one method and fold -- also the resume point."""
    return PRED_DIR / method / f"{name}_r{repeat}_f{fold}.csv"


def ensure_dirs() -> None:
    for path in (DATA_DIR, FOLD_DIR, PRED_DIR, RESULTS_DIR, LOG_DIR,
                 FIGURE_DIR, TABLE_DIR):
        path.mkdir(parents=True, exist_ok=True)
