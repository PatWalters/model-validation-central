"""Shared configuration for the MoleculeACE activity-cliff comparison.

MoleculeACE (van Tilborg, Alenicheva and Grisoni, J. Chem. Inf. Model. 2022,
62, 5938-5951, doi:10.1021/acs.jcim.2c01073) asks a question the ADME studies
in this repository cannot: not how well a method predicts potency, but how well
it predicts the potency of molecules whose close structural neighbours have a
very different potency. Those are activity cliffs, and the paper's finding was
that every one of 24 machine and deep learning strategies struggled on them,
with descriptor-based methods -- an SVM on ECFP above all -- ahead of the
graph and SMILES neural networks.

Four modern methods are put on those 30 data sets, on the paper's own splits:

  lgbm       LightGBM on Morgan count fingerprints, radius 2, 2048 bits --
             the floor every other study here is measured against
  chemeleon  ChemProp D-MPNN, message passing initialised from CheMeleon and
             fine-tuned (Burns et al., J. Chem. Inf. Model. 2026,
             doi:10.1021/acs.jcim.6c01546)
  monroe     Monroe's frozen 720-d encoder read by TabPFN 3 in context, with
             nothing trained downstream (Banaszewski and Fitzgibbon,
             arXiv 2608.18982)
  bio_ft     Atom-JEPA-Bio, the 39 M-parameter EquiformerV3 pre-trained on 19 M
             conformers and then on 1,089 PCBA bioassays, fine-tuned with the
             authors' own code (Petersen et al., November 2026)

Two reference arms come with them:

  svm_ecfp   the paper's strongest arm, an RBF SVM on 1024-bit ECFP4, re-run
             here on these folds with the per-target hyperparameters the paper
             selected. This is the bridge: it is the one arm that exists both
             as a published number and as a number measured on our folds, and
             it is what licenses reading the two scales against each other.
  pub_*      the paper's own 24 strategies, imported from its released
             per-target RMSE and RMSE_cliff. Not re-run, and named so
             everywhere they appear.

Evaluation protocol
-------------------
This study does not use the repository's two ADME collections, and does not
appear in the cross-study table on the site index, for the same reason
`split-fragility` does not: the claim being tested is about which *molecules*
are hard, so the molecules and the train/test boundary have to be the paper's.

Each of the 30 data sets ships a fixed 80/20 train/test split, made by
spectral clustering on ECFP and then stratified sampling on the activity-cliff
label within each cluster. That split is used exactly as shipped. The 25
replicates per target come from 5 repeats of 5-fold `StratifiedKFold` over the
training molecules, stratified on the same cliff label the paper stratified its
own split on, so each held-out fifth carries the target's cliff proportion.
Every model of every arm fits on four fifths of the training molecules and is
scored on the *same* untouched test molecules, so a difference in the metrics is
a difference in the method. The fine-tuned arms use the held-out fifth to pick
the epoch; LightGBM, the SVM and Monroe have nothing to stop early and leave it
unused rather than training on molecules the other arms do not see.

30 targets x 25 folds = 750 fold models per fitted arm.

Metrics
-------
The paper's two, plus the two this repository scores everything else with:

  rmse        RMSE over all test molecules -- the paper's eq 1
  rmse_cliff  RMSE over the test molecules flagged `cliff_mol` -- the paper's
              eq 2, and its headline
  r2, mae     the house metrics, so a reader coming from the other cards knows
              what scale they are on

`rmse_noncliff` is computed alongside them and reported as a diagnostic rather
than an arm-ranking metric: the paper reports only RMSE and RMSE_cliff, so the
cliff-versus-non-cliff gap has to be derived, and deriving it is what shows
whether a method is good on cliffs or merely good everywhere.
"""

import os
from pathlib import Path

# --- paths ---------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent

# The authors' checkout, read once by 00_prepare_data.py for the 30 curated
# CSVs, the per-target tuned hyperparameters and the published results table.
# Nothing is vendored: the molecules and the splits are copied into
# data/master.csv, and upstream/ keeps the two files the study reads later.
MOLECULEACE_HOME = Path(
    os.environ.get("MOLECULEACE_HOME", Path.home() / "software" / "MoleculeACE")
).expanduser().resolve()
MOLECULEACE_DATA = MOLECULEACE_HOME / "MoleculeACE" / "Data"

# Two curations of the 30 data sets ship in the same repository, and they are
# not the same data. `benchmark_data/old/` reproduces the paper's Table 1
# exactly -- every one of the 30 molecule counts and all 30 cliff counts -- and
# is the version the published results table was computed on.
# `benchmark_data/` is a later curation: against `old/` it moves 11,372
# train/test assignments, flags 1,625 molecules as activity cliffs that were
# not and unflags 114 that were, changes 325 potency values and adds or removes
# 7 molecules. Its own metadata/datasets.csv still carries the old counts.
#
# This study runs on the paper's version. The point of importing the paper's 24
# strategies is to read them against ours, and RMSE_cliff is only the same
# quantity in both if the cliff labels, the molecules and the train/test
# boundary are the same. The later curation is read too, by
# 00_prepare_data.py, to measure and report the drift.
BENCHMARK_DATA = MOLECULEACE_DATA / "benchmark_data" / "old"
CURRENT_DATA = MOLECULEACE_DATA / "benchmark_data"
# One directory of .yml files per target: the hyperparameters the paper selected
# for each of its 24 strategies, by Bayesian optimisation on the training set.
BENCHMARK_CONFIGS = MOLECULEACE_DATA / "configures" / "benchmark"

UPSTREAM_DIR = PROJECT_DIR / "upstream"
# The paper's own per-target RMSE and RMSE_cliff for all 24 strategies, copied
# verbatim so the imported arms travel with the study.
UPSTREAM_RESULTS = UPSTREAM_DIR / "MoleculeACE_results.csv"
UPSTREAM_METADATA = UPSTREAM_DIR / "datasets.csv"
# What the later curation would have changed, written by 00_prepare_data.py.
CURATION_DRIFT_CSV = UPSTREAM_DIR / "curation_drift.csv"

DATA_DIR = PROJECT_DIR / "data"
FOLD_DIR = PROJECT_DIR / "folds"
PRED_DIR = PROJECT_DIR / "predictions"
# Per-fold bookkeeping for the fine-tuned arms: best epoch, validation loss,
# wall clock, host. Kept out of predictions/ so 07_collect_metrics.py does not
# read it as another arm.
DIAG_DIR = PROJECT_DIR / "diagnostics"
RESULTS_DIR = PROJECT_DIR / "results"
LOG_DIR = PROJECT_DIR / "logs"
SCRATCH_DIR = PROJECT_DIR / "scratch"   # chemprop model dirs, deleted after use

FIGURE_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"

# One row per (target, molecule): SMILES, the measured value, the paper's
# train/test flag and the paper's cliff flag. A molecule measured on two
# targets appears twice, with its own label and its own split each time -- the
# arms are all single-task, so the two rows never meet inside a model.
MASTER_CSV = DATA_DIR / "master.csv"
# The unique molecules, one row each, in the order every cached featurisation
# uses: fingerprints, Monroe embeddings, conformers.
MOLECULES_CSV = DATA_DIR / "molecules.csv"
FOLD_CSV = FOLD_DIR / "fold_assignments.csv"

# Cached featurisations, all in MOLECULES_CSV row order.
MORGAN_COUNTS_NPY = DATA_DIR / "morgan_counts.npy"   # LightGBM
ECFP_BITS_NPY = DATA_DIR / "ecfp4_bits.npy"          # the paper's SVM
MONROE_NPZ = DATA_DIR / "monroe_embeddings.npz"      # Monroe + TabPFN

# Ten conformers per molecule, built once by 04_conformers.py with the authors'
# own builder and copied between machines rather than rebuilt: RDKit's ETKDG is
# not stable across releases, and the atom-jepa-bio study measured frozen
# embeddings moving by up to 0.10 R2 when the conformers were rebuilt under a
# different RDKit. CONFORMER_MD5 is filled in once the cache exists and
# 04_conformers.py refuses any other.
# MOLECULEACE_CONFORMER_DIR points this elsewhere, which is how a smoke test
# runs against a one-target cache without disturbing the study's own.
CONFORMER_DIR = Path(
    os.environ.get("MOLECULEACE_CONFORMER_DIR", DATA_DIR / "conformers")
).expanduser()
CONFORMER_MD5: str | None = "947a82cf9fcea039cd113e326afa402c"

PREDICTIONS_PARQUET = RESULTS_DIR / "predictions_all.parquet"
FOLD_METRICS_CSV = RESULTS_DIR / "fold_metrics.csv"
DIAGNOSTICS_CSV = RESULTS_DIR / "diagnostics.csv"
TIMING_CSV = RESULTS_DIR / "timing.csv"
# The paper's 24 strategies, reshaped into one row per (target, method, metric).
PUBLISHED_CSV = RESULTS_DIR / "published_metrics.csv"

# Other checkouts the fitted arms need.
MONROE_HOME = Path(
    os.environ.get("MONROE_HOME", Path.home() / "software" / "monroe")
).expanduser().resolve()
ATOMJEPA_HOME = Path(
    os.environ.get("ATOMJEPA_HOME", Path.home() / "software" / "atom-jepa")
).expanduser().resolve()

# --- the 30 data sets ----------------------------------------------------
# Keyed as upstream names them, `CHEMBL<id>_<assay>`, which is also the file
# name in benchmark_data/ and the directory name in configures/benchmark/.
# Each is one single-target regression problem on pKi or pEC50, so there is no
# multitask grouping to make: every arm here is single-task by construction,
# and a target's model never sees another target's molecules.
#
# (abbreviation, receptor class) per the paper's Table 1. Ordered as the paper
# orders it, alphabetically by target name.
TARGET_INFO = {
    "CHEMBL1871_Ki": ("AR", "NR"),
    "CHEMBL218_EC50": ("CB1", "GPCR"),
    "CHEMBL244_Ki": ("FX", "Protease"),
    "CHEMBL236_Ki": ("DOR", "GPCR"),
    "CHEMBL234_Ki": ("D3R", "GPCR"),
    "CHEMBL219_Ki": ("D4R", "GPCR"),
    "CHEMBL238_Ki": ("DAT", "Other"),
    "CHEMBL4203_Ki": ("CLK4", "Kinase"),
    "CHEMBL2047_EC50": ("FXR", "NR"),
    "CHEMBL4616_EC50": ("GHSR", "GPCR"),
    "CHEMBL2034_Ki": ("GR", "NR"),
    "CHEMBL262_Ki": ("GSK3", "Kinase"),
    "CHEMBL231_Ki": ("HRH1", "GPCR"),
    "CHEMBL264_Ki": ("HRH3", "GPCR"),
    "CHEMBL2835_Ki": ("JAK1", "Kinase"),
    "CHEMBL2971_Ki": ("JAK2", "Kinase"),
    "CHEMBL237_EC50": ("KOR-EC50", "GPCR"),
    "CHEMBL237_Ki": ("KOR-Ki", "GPCR"),
    "CHEMBL4792_Ki": ("OX2R", "GPCR"),
    "CHEMBL239_EC50": ("PPARa", "NR"),
    "CHEMBL3979_EC50": ("PPARd", "NR"),
    "CHEMBL235_EC50": ("PPARy", "NR"),
    "CHEMBL4005_Ki": ("PIK3CA", "Transferase"),
    "CHEMBL2147_Ki": ("PIM1", "Kinase"),
    "CHEMBL214_Ki": ("5-HT1A", "GPCR"),
    "CHEMBL228_Ki": ("SERT", "Other"),
    "CHEMBL287_Ki": ("SOR", "Other"),
    "CHEMBL204_Ki": ("F2", "Protease"),
    "CHEMBL1862_Ki": ("ABL1", "Kinase"),
    "CHEMBL233_Ki": ("MOR", "GPCR"),
}

TARGETS = list(TARGET_INFO)
TARGET_LABEL = {t: abbrev for t, (abbrev, _) in TARGET_INFO.items()}
TARGET_CLASS = {t: cls for t, (_, cls) in TARGET_INFO.items()}
RECEPTOR_CLASSES = ["GPCR", "Kinase", "NR", "Protease", "Transferase", "Other"]

# --- data columns --------------------------------------------------------
# Upstream's own column names, read only by 00_prepare_data.py.
UP_SMILES_COL = "smiles"
# Upstream's label is log10 of a nanomolar concentration, negated. The paper
# quotes its RMSE values in pKi / pEC50, which is that plus 9 -- upstream's own
# README says so, and the later curation ships both columns. A constant shift
# changes no model's RMSE, MAE or R2; it is applied so the numbers here read in
# the units the paper's tables use.
UP_Y_COL = "y"
UP_Y_SHIFT = 9.0
UP_CLIFF_COL = "cliff_mol"
UP_SPLIT_COL = "split"

# What this study calls them. SMILES / Name match the rest of the repository,
# which is also what chemprop is handed on the command line.
SMILES_COL = "SMILES"
ID_COL = "Name"
TARGET_COL = "target"      # which of the 30 data sets a row belongs to
Y_COL = "y"                # pKi or pEC50
SET_COL = "ds"             # train | test, the paper's own split
CLIFF_COL = "cliff"        # 1 where the paper flags the molecule an activity cliff
SPLIT_COL = "split"        # train | val | test, what chemprop is given per fold

# --- methods -------------------------------------------------------------
LGBM_METHOD = "lgbm"
SVM_METHOD = "svm_ecfp"
CHEMELEON_METHOD = "chemeleon"
MONROE_METHOD = "monroe"
FT_METHOD = "bio_ft"

# The arms fitted here, in the order figures and tables list them: the floor,
# the paper's own best strategy, then the three modern methods.
METHODS = [LGBM_METHOD, SVM_METHOD, CHEMELEON_METHOD, MONROE_METHOD, FT_METHOD]

# Every arm that may legitimately appear in a prediction file. `METHODS` is what
# the active report compares and can be narrowed, so the validity check in step
# 10 reads this instead.
ALL_METHODS = list(METHODS)

# MOLECULEACE_ARMS narrows the comparison to a subset, for looking at a sweep
# that is still running. It is not a way to report: the multiplicity correction
# spans every pair on the page, so a subset gives different Tukey verdicts than
# the full set, and every figure and table would be drawn for that subset.
_ARMS_ENV = os.environ.get("MOLECULEACE_ARMS")
if _ARMS_ENV:
    chosen = [a.strip() for a in _ARMS_ENV.replace(",", " ").split()]
    unknown = [a for a in chosen if a not in ALL_METHODS]
    if unknown:
        raise SystemExit(f"unknown arm(s) in MOLECULEACE_ARMS: {unknown}; "
                         f"choose from {ALL_METHODS}")
    METHODS = [m for m in METHODS if m in set(chosen)]

METHOD_LABELS = {
    LGBM_METHOD: "LightGBM + Morgan",
    SVM_METHOD: "SVM + ECFP (the paper's best)",
    CHEMELEON_METHOD: "ChemProp + CheMeleon",
    MONROE_METHOD: "Monroe + TabPFN 3",
    FT_METHOD: "Atom-JEPA-Bio fine-tuned",
}

# Arms that need a GPU, and so a machine split; recorded for the README.
GPU_METHODS = [CHEMELEON_METHOD, MONROE_METHOD, FT_METHOD]

# --- ChemProp + CheMeleon ------------------------------------------------
# The same recipe `studies/expansion-ml-comparison` fine-tunes CheMeleon with,
# unchanged, so this is the same arm as on every other card: 50 epochs, batch
# 64, one model per fold, the held-out fifth for early stopping. The only
# difference is that each model here is single-task -- these are 30 unrelated
# targets, so there is no assay family to multitask over.
CHEMELEON_FOUNDATION = "CHEMELEON"
EPOCHS = 50
BATCH_SIZE = 64
ENSEMBLE_SIZE = 1
REMOVE_LIGHTNING_CHECKPOINTS = True

# --- Monroe + TabPFN -----------------------------------------------------
# The width of Monroe's graph-level embedding, asserted after loading: a
# silently different checkpoint would still produce vectors and still fit.
MONROE_EMBEDDING_DIM = 720

# --- Atom-JEPA-Bio -------------------------------------------------------
# Which released encoder the fine-tuned arm reads, on the Hub repository
# atom-jepa/atom-jepa, and the revision it was downloaded at.
ATOMJEPA_CKPT = "bio"
HF_REVISION_USED = "bf14d025fc864d689dbad1ac9c55b8b7054af11e"
ATOMJEPA_COMMIT = "64d539b"
# Conformers per molecule, and the builder's settings -- the authors' own, from
# their conf/finetune_expansionrx.yaml.
N_CONFORMERS = 10
CONFORMER_SEED = 42
CONFORMER_PRUNE_RMS = -1.0

# --- the paper's 24 published strategies ---------------------------------
# `algorithm` x `descriptor` as MoleculeACE_results.csv spells them. Imported
# at the paper's own numbers by 06_import_published.py, never re-run, and
# prefixed `pub_` everywhere so no figure can imply otherwise.
PUBLISHED_PREFIX = "pub_"

# The paper's strongest strategy, and the one arm re-run here on our folds.
# SVM on ECFP is best on RMSE_cliff averaged over the 30 targets in the paper's
# own Figure 3a; `svm_ecfp` reproduces it with the per-target hyperparameters in
# configures/benchmark/<target>/SVM_ECFP.yml.
BRIDGE_ALGORITHM = "SVM"
BRIDGE_DESCRIPTOR = "ECFP"
BRIDGE_PUBLISHED = f"{PUBLISHED_PREFIX}SVM_ECFP"

# The paper's ECFP: 1024 bits, radius 2, as MoleculeACE's Descriptors.ECFP
# computes it. Distinct from the house Morgan counts LightGBM reads, which are
# 2048 counts at the same radius -- `lgbm` has to stay the same arm it is in
# every other study here, so the two featurisations are both kept.
PAPER_ECFP_BITS = 1024
PAPER_ECFP_RADIUS = 2

FP_SIZE = 2048
FP_RADIUS = 2

# --- cross validation ----------------------------------------------------
N_REPEATS = 5
N_SPLITS = 5
RANDOM_SEED = 0xF00D

REPEATS = list(range(N_REPEATS))
FOLDS = list(range(N_SPLITS))
N_FOLD_MODELS = N_REPEATS * N_SPLITS


def fold_seed(repeat: int, fold: int) -> int:
    """A distinct, reproducible seed for each of the 25 fold models."""
    return RANDOM_SEED + 100 * repeat + fold


# --- tidy prediction schema ---------------------------------------------
# One row per scored test molecule. `cliff` travels with the prediction so that
# 07_collect_metrics.py can split a fold's test set without re-joining against
# master.csv, and so a prediction file is self-contained.
PRED_COLUMNS = [
    "method",
    TARGET_COL,
    "repeat",
    "fold",
    ID_COL,
    SMILES_COL,
    CLIFF_COL,
    "y_true",
    "y_pred",
]

# The paper's two metrics first, then the house two. `rmse_noncliff` is carried
# in the per-fold table but is not in METRICS: it is a diagnostic for reading
# the cliff gap, not another axis to rank arms on.
METRICS = ["rmse", "rmse_cliff", "r2", "mae"]
DIAGNOSTIC_METRICS = ["rmse_noncliff"]
ALL_METRICS = METRICS + DIAGNOSTIC_METRICS

METRIC_HIGHER_IS_BETTER = {
    "rmse": False,
    "rmse_cliff": False,
    "rmse_noncliff": False,
    "r2": True,
    "mae": False,
}
METRIC_LABELS = {
    "rmse": "RMSE",
    "rmse_cliff": "RMSE$_{cliff}$",
    "rmse_noncliff": "RMSE$_{non-cliff}$",
    "r2": "$R^2$",
    "mae": "MAE",
}
# The two the paper published, and so the only two the imported arms have.
PUBLISHED_METRICS = ["rmse", "rmse_cliff"]


def pred_csv(method: str, target: str, repeat: int, fold: int) -> Path:
    """Tidy predictions for one method, target and fold -- also the resume point."""
    return PRED_DIR / method / f"{target}_r{repeat}_f{fold}.csv"


def diag_json(method: str, target: str, repeat: int, fold: int) -> Path:
    return DIAG_DIR / method / f"{target}_r{repeat}_f{fold}.json"


def ensure_dirs() -> None:
    for path in (DATA_DIR, FOLD_DIR, PRED_DIR, DIAG_DIR, RESULTS_DIR, LOG_DIR,
                 FIGURE_DIR, TABLE_DIR, CONFORMER_DIR, UPSTREAM_DIR):
        path.mkdir(parents=True, exist_ok=True)
