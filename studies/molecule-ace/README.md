# molecule-ace

[MoleculeACE](https://doi.org/10.1021/acs.jcim.2c01073) (van Tilborg, Alenicheva
and Grisoni, *J. Chem. Inf. Model.* 2022, 62, 5938-5951) asks a question the
ADME studies in this repository cannot. Not how well a method predicts potency,
but how well it predicts the potency of molecules whose nearest structural
neighbours have a very different potency. Those are activity cliffs, and the
paper's finding was that all 24 machine and deep learning strategies it tried
struggled on them, with descriptor-based classical models -- an SVM on ECFP
above all -- ahead of every graph and SMILES neural network.

This study puts four modern methods on the paper's 30 targets, on the paper's
own splits, and asks whether any of them has changed that.

**Status: complete, 16 November 2026.** All five arms are at 750 of 750 folds,
3,750 fold models in all. `results/tables/summary_stats.json` is the source for
every number quoted here.

## What is being compared

| Arm | What it is | Fitted here |
| --- | --- | --- |
| `lgbm` | LightGBM on Morgan counts, radius 2, 2048 bits -- the floor every other card in this repository is measured against | yes, `02_run_lightgbm.py` |
| `svm_ecfp` | the paper's own best strategy: an RBF SVM on 1024-bit ECFP4, with the per-target hyperparameters the paper selected | yes, `03_run_svm.py` |
| `chemeleon` | ChemProp D-MPNN initialised from CheMeleon and fine-tuned | yes, `04_run_chemprop.py` |
| `monroe` | Monroe's frozen 720-d encoder read by TabPFN 3 in context, nothing trained downstream | yes, `05_run_monroe.py` |
| `bio_ft` | Atom-JEPA-Bio, a 39 M-parameter EquiformerV3, fine-tuned with the authors' own code | yes, `07_run_finetune.py` |
| `pub_*` | the paper's own 24 strategies, at their published per-target RMSE and RMSE_cliff | no, imported, `08_import_published.py` |

30 targets x 25 folds = 750 fold models per fitted arm, 3,750 in all.

Every arm is single-task. The ADME studies in this repository multitask over an
assay family because their endpoints are related measurements; these are 30
unrelated protein targets, the paper fits each on its own, and -- decisively --
a test molecule of one target is a *training* molecule of another, so
multitasking them would leak across the paper's own splits.

## Why this study is not on the site's cross-study axis

For the same reason `split-fragility` is not: the claim being tested is about
which *molecules* are hard, so the molecules and the train/test boundary have to
be the paper's, not this repository's two ADME collections. The numbers here are
comparable within this card and not with the others.

What makes it comparable *within* itself is `svm_ecfp`. The paper's own best
strategy is re-run on these folds, so it exists both as a published number and
as a number measured on our protocol, and the gap between the two is measured
rather than assumed. See **The bridge** below.

## Two curations ship in the same repository, and they are not the same data

`benchmark_data/old/` reproduces the paper's Table 1 exactly: all 30 molecule
counts, all 30 activity-cliff counts, all 30 test-set sizes. `benchmark_data/`
is a later curation, and `00_prepare_data.py` measures what it changed:

| | |
| --- | --- |
| molecules that change side of the train/test split | 11,372 of 48,707 (23.3%) |
| molecules that become activity cliffs | 1,625 |
| molecules that stop being activity cliffs | 114 |
| targets whose cliff labels change at all | 28 of 30 |
| potency values changed | 325 |
| molecules added / removed | 7 / 0 |

The repository's own `metadata/datasets.csv` still carries the old counts, and
`Data/results/MoleculeACE_results.csv` -- the published results table, and the
source of the `pub_*` arms here -- was computed on the old curation.

**This study runs on the paper's curation**, `benchmark_data/old/`. Importing
the published arms is the point, and RMSE_cliff is only the same quantity in
both if the cliff labels, the molecules and the train/test boundary are the
same. `00_prepare_data.py` asserts the Table 1 reproduction rather than assuming
it: if a count moves, the step fails.

The practical consequence is worth stating plainly: anyone running MoleculeACE's
own code today, against the data the package installs, is measuring RMSE_cliff
on a different cliff set and a different split from the one the paper's numbers
describe.

## The evaluation protocol

The train/test boundary is the paper's and is never touched: for each target,
molecules were clustered by spectral clustering on ECFP and split 80/20 within
each cluster by stratified sampling on the activity-cliff label.

What this study decides is how the *training* molecules are divided, which is
what gives the comparison replicates:

    fit   four fifths of the target's training molecules
    val   the held-out fifth -- used only to pick the epoch, by the arms that
          have an epoch to pick
    test  every test molecule of that target, the same 25 times, the same for
          every arm

Five repeats of five-fold `StratifiedKFold`, stratified on the paper's own cliff
label. That stratification matters more here than it usually would: on the
sparsest targets -- JAK1 at 7% cliffs, CLK4 at 9% -- an unstratified fifth could
hold almost no cliff molecules, and the fine-tuned arms select their epoch on
that fifth.

Grouping by chemical cluster, as the ADME studies here do, is deliberately *not*
used. Those studies group to keep a chemotype out of both sides of a fold. Here
that would be the wrong instrument: an activity cliff *is* a pair of
near-identical molecules with different potencies, so grouping by similarity
would systematically pull cliff pairs apart and strip from the training set the
very neighbours that make a test molecule a cliff. The paper's own split
preserves train-test similarity on purpose.

`arm_kit.fold_rows` is the single definition of a fold's molecules, called by
every arm, so no arm can quietly train on a different set.

### What is scored

| Metric | |
| --- | --- |
| `rmse` | over all test molecules -- the paper's eq 1 |
| `rmse_cliff` | over the test molecules flagged as activity cliffs -- its eq 2, and its headline |
| `rmse_noncliff` | over the rest. The paper does not report this |
| `r2`, `mae` | the metrics the other cards here carry, so a reader knows the scale |

`rmse_noncliff` earns its place: the paper reports RMSE and RMSE_cliff, and RMSE
*contains* the cliff molecules, so the difference between the two understates
the penalty. Against the non-cliff molecules instead, `rmse_cliff -
rmse_noncliff` is what the cliff molecules alone cost -- and it is what
separates an arm that is good *at cliffs* from one that is merely good
everywhere.

## The bridge

The imported arms are one number per target, from a model fitted on the whole
training set. The arms fitted here are 25 numbers per target, each from a model
fitted on four fifths of it. Nothing joins those two scales unless something is
measured on both, so the paper's own best strategy is run three ways:

| | RMSE | RMSE_cliff |
| --- | --- | --- |
| the paper's published value | 0.6712 | 0.7511 |
| re-run here on the whole training set (`--full-train`) | 0.6752 (+0.0040) | 0.7615 (+0.0104) |
| re-run here, mean of 25 folds | 0.6988 (+0.0276) | 0.7828 (+0.0317) |

Means over the 30 targets. The decomposition is the useful part: **+0.004 RMSE
is everything except the folds** -- library versions, the descriptor
implementation, the data as re-read here -- and the remaining **+0.024 is the
cost of fitting each fold model on four fifths of the training molecules rather
than all of them**. The offset is small, one-directional and explained, which is
what licenses reading the published column against the fitted ones; `11_summary.py`
reports each fitted arm's rank against the paper's field both raw and with that
offset taken off.

The featurisation is checked rather than trusted: `03_run_svm.py` verifies that
its ECFP matches upstream's own `GetMorganFingerprintAsBitVect(mol, 2,
nBits=1024)` bit for bit on sampled molecules.

## Results

All five arms, 30 targets, means over targets of the per-fold metrics.

| Arm | RMSE | RMSE_cliff | RMSE_noncliff | Cliff penalty | Best or tied |
| --- | --- | --- | --- | --- | --- |
| `lgbm` | 0.7122 | 0.8037 | 0.6691 | +0.135 | 6 of 120 |
| `svm_ecfp` | 0.6988 | 0.7828 | 0.6562 | +0.127 | 12 of 120 |
| `chemeleon` | 0.6708 | 0.7763 | 0.6199 | +0.156 | 26 of 120 |
| `monroe` | 0.6625 | 0.7680 | 0.6098 | +0.158 | 50 of 120 |
| `bio_ft` | **0.6518** | **0.7371** | 0.6119 | +0.125 | **92 of 120** |

"Best or tied" counts target x metric combinations across RMSE, RMSE_cliff, R²
and MAE under Tukey HSD, 120 in all. `bio_ft` is alone on top of 69 of them.

### The paper's ordering does not survive

The paper's finding was that descriptor models beat every graph and SMILES
network. Here every learned arm beats the re-fitted SVM, paired over targets:

| Comparison | ΔRMSE | p | targets ahead |
| --- | --- | --- | --- |
| `chemeleon` vs `svm_ecfp` | -0.0280 | 1.8e-05 | 25 of 30 |
| `monroe` vs `svm_ecfp` | -0.0363 | 1.0e-07 | 27 of 30 |
| `bio_ft` vs `svm_ecfp` | -0.0470 | 1.0e-07 | 27 of 30 |
| `svm_ecfp` vs `lgbm` | -0.0134 | 1.2e-02 | 21 of 30 |
| `bio_ft` vs `chemeleon` | -0.0190 | 3.9e-05 | 25 of 30 |
| `bio_ft` vs `monroe` | -0.0107 | 5.2e-02 | 18 of 30 |

Against the paper's own 24 strategies, with the +0.024 fold offset removed,
`chemeleon`, `monroe` and `bio_ft` each beat all 24 on RMSE; `bio_ft` beats all
24 on RMSE_cliff as well, where the paper's field best is its SVM at 0.7511.

`bio_ft`'s edge over `monroe` is marginal overall (p=0.052) and clear on cliffs:
-0.0308 RMSE_cliff, p=5.6e-04, ahead on 24 of 30 targets.

### The penalty is not

Every arm is worse on cliff molecules than on the rest, on 27 to 30 of the 30
targets. More pointedly, the two arms that gained most overall gained *less* on
cliffs than elsewhere: against the SVM baseline, paired by target,

| Arm | penalty vs `svm_ecfp` | p |
| --- | --- | --- |
| `lgbm` | +0.0080 larger | 0.48 |
| `chemeleon` | +0.0298 larger | 0.009 |
| `monroe` | +0.0316 larger | 0.004 |
| `bio_ft` | -0.0013 smaller | 0.87 |

`bio_ft` is the only arm whose cliff penalty is not larger than the baseline's.
Four years of modelling progress moved the whole curve down without closing the
gap the paper named.

### Three controls

`13_cliff_confound.py` asks whether the penalty is an artefact of cliff
molecules being potency outliers. Matching non-cliff molecules to the cliff
molecules' label-extremity profile leaves it intact: +0.132 to +0.167 per arm,
positive on 29 or 30 of 30 targets.

`14_neighbour_analysis.py` asks whether it is just nearest-neighbour distance.
Per-molecule error does track the potency gap to the nearest training neighbour
(Spearman +0.40 to +0.46), but the penalty stays positive inside every bin of
that gap below 2 log units, so cliff membership carries information the gap
alone does not.

`15_provenance.py` and `16_provenance_report.py` ask whether it is
inter-laboratory variance, since the benchmark pools a median of 140 ChEMBL
publications per target. It is not. Cliff pairs *are* more cross-publication
than equally similar non-cliff pairs (30.6% vs 13.5%, odds ratio 0.354, 27 of 30
targets), but the penalty lives in the same-publication cliffs: restricted to
11,818 molecules with exactly one measurement whose cliff partner was measured
in the same publication, it is +0.128 to +0.165, worse on 25 to 29 of 30
targets.

### Cost

| Arm | Folds | Wall clock | Median per fold |
| --- | --- | --- | --- |
| `bio_ft` | 750 | 218.5 h | 17.3 min |
| `chemeleon` | 750 | 21.8 h | 1.2 min |

Across apollo, mercury and spark-4950; GB10, RTX 5070 Ti and RTX PRO 5000
Blackwell. `bio_ft` costs ten times what `chemeleon` costs for -0.019 RMSE.

## Running it

### The CPU arms, on the workstation

```bash
python 00_prepare_data.py      # reads both curations, asserts Table 1, measures the drift
python 01_make_folds.py
python 02_run_lightgbm.py
python 03_run_svm.py
python 03_run_svm.py --full-train     # the bridge control
python 08_import_published.py
```

### The GPU arms

Three CUDA machines ran these, and they are not interchangeable:

| | GPU | measured, bio_ft | notes |
| --- | --- | --- | --- |
| **mercury** | RTX PRO 5000 Blackwell, 48 GB | 9.5 s/epoch | the fastest; runs the recipe as written |
| **apollo** | RTX 5070 Ti, 16 GB | 19.5 s/epoch | needs gradient checkpointing |
| **spark** | GB10, aarch64, 121 GB unified | 44 s/epoch | needs `ATOMJEPA_NUM_WORKERS=0` |

Per-epoch times are after the encoder unfreezes at epoch 10, on the smallest
target. The two machine settings are *execution*, not recipe:

- **apollo** OOMs at exactly epoch 10, where the 39 M encoder starts needing
  gradients: 15.4 GB of a 15.47 GB card. `ATOMJEPA_GRAD_CHECKPOINTING=1`
  recomputes block activations instead of storing them, which is numerically
  identical, so apollo's folds stay comparable with the others'. A smaller
  batch would have changed the optimisation and therefore the arm. Each fold's
  diagnostics record which lever it ran under.
- **spark** deadlocks when the data loader forks workers after cuEquivariance
  has started its threads.

One queue, three machines
-------------------------
A fixed split by repeat would leave the fast machine idle for days. Instead all
three run the whole sweep and skip what the others have claimed, reading
`folds/claimed_<arm>.txt` before every fold:

```bash
# on the workstation, for the duration of the sweep
python coordinate.py --arm bio_ft --loop 300 --revive
```

Every five minutes that asks each machine what it has finished and what it is
running, writes the union of *the others'* work into each machine's claim file,
copies finished folds back, and restarts `run_sweep.sh` on any machine that has
lost it. Markers older than three hours are treated as stale, so a killed run
cannot retire a fold from the sweep permanently.

Because the machines differ fivefold in speed, they enter the queue from
opposite ends of the *cost* of a fold, which is the target's training-set size:
mercury takes `--order size-desc`, spark `--order size-asc`, and they meet in
the middle. apollo runs ChemProp first and is moved to `bio_ft` by the
coordinator when that finishes.

On each machine the sweep runs under a watchdog, which restarts the step script
if it dies; every fold is a resume point, so a crash costs at most the fold in
flight:

```bash
# mercury
SWEEP_CONDA_ENV=atomjepa ./run_sweep.sh bio_ft --order size-desc
# spark
SWEEP_CONDA_ENV=atomjepa ATOMJEPA_NUM_WORKERS=0 ./run_sweep.sh bio_ft --order size-asc
# apollo
SWEEP_CONDA_ENV=chemprop ./run_sweep.sh chemeleon
SWEEP_CONDA_ENV=atomjepa_bio ATOMJEPA_GRAD_CHECKPOINTING=1 \
  ./run_sweep.sh bio_ft --order size-desc
```

Monroe needs no watchdog: the encoder is embedded once and the 750 in-context
fits take about twenty minutes in total.

```bash
MONROE_HOME=~/software/monroe python 05_run_monroe.py --embed   # mercury
python 05_run_monroe.py
```

A warning worth recording, because it cost an afternoon: `pkill -f <pattern>`
run over ssh matches the *ssh command line carrying the pattern*, and kills the
shell that is running it. Every mysterious half-executed restart here was that.
Kill by pid, or use a bracketed pattern (`'[0]7_run_finetune'`).

### The conformers are built once and copied

Atom-JEPA reads coordinates, so all 35,632 unique molecules need a geometry
first, built by the authors' own `build_or_load_conformers`: RDKit ETKDGv3, ten
conformers, seed 42, no RMS pruning, MMFF94 optimisation, largest fragment only.

RDKit's ETKDG is not reproducible across RDKit *releases* even with a fixed
seed. The atom-jepa-bio study measured the cost: rebuilt under a different
RDKit, 1,255 of 3,521 Biogen molecules came out different and the frozen
embedding moved by up to 0.10 R2 on two endpoints. So one cache is built, copied
to every machine, and checked there against `CONFORMER_MD5`.

The build is sharded, which is safe because a molecule's geometry is a pure
function of its SMILES and those four settings -- the authors pass the same
constant seed for every molecule, so order, worker count and batching do not
enter. Both shards were built under RDKit 2026.03.6, the one thing that must
match:

```bash
python 06_conformers.py --shards 5 --shard 0 1 2   # apollo
python 06_conformers.py --shards 5 --shard 3 4     # spark
python 06_conformers.py --merge                    # refuses overlapping shards
python 06_conformers.py --check                    # on every machine, before fine-tuning
```

Molecules are assigned to shards by row in `molecules.csv`, which interleaves
the handful of 200-to-316-atom peptides that dominate the wall clock instead of
letting them pile into one shard. Each shard is built in chunks because the
authors' builder writes its pickle only when it returns; a chunk boundary is a
resume point.

### The analysis

```bash
python 09_collect_metrics.py   # also verifies every arm is scored on identical molecules
python 10_report.py            # figures and tables
python 11_summary.py           # the numbers the report quotes
python 13_cliff_confound.py    # is the cliff penalty an artefact of the labels?
python 14_neighbour_analysis.py  # what makes a cliff molecule hard
python 12_build_page.py        # -> results/report.html and docs/reports/molecule-ace.html
```

`MOLECULEACE_ARMS="lgbm svm_ecfp monroe"` narrows every analysis step to a subset
of the arms, for looking at a sweep that is still running. It is not a way to
report: Tukey's correction spans every pair on the page, so a subset gives
different verdicts than the full set.

### Two checks the paper does not make

**Is the penalty an artefact of the labels?** A cliff compound is selected for
being in a pair whose potencies differ at least tenfold, so if that also pushed
cliff compounds into the tails of the potency distribution, their higher RMSE
would be ordinary regression-to-the-mean rather than structure-activity
discontinuity. `13_cliff_confound.py` rules it out three ways: cliff labels are
*less* extreme than non-cliff ones, normalising by each subset's own spread makes
the gap larger rather than smaller, and reweighting the non-cliff molecules
decile by decile onto the cliff extremity profile leaves the penalty intact.

**What makes them hard?** `14_neighbour_analysis.py` finds each test molecule's
nearest molecule in that target's *training* set and records the Tanimoto and
the potency gap — the error a plain nearest-neighbour lookup would make. A cliff
molecule has a closer neighbour whose potency is further away, every arm's error
tracks that gap, and within a fixed gap bin cliff membership costs little. The
cliff label is largely a proxy for "a close neighbour with a different answer",
which is what makes it a fair test of similarity-based prediction and also what
bounds what it can show.

## The fine-tuned arm is the authors' code

Nothing is reimplemented. `07_run_finetune.py` calls `train_multitask` from
[khelverskovp/atom-jepa](https://github.com/khelverskovp/atom-jepa) at commit
`64d539b`, with the authors' dataset class, collate function and encoder
factory, the `bio` encoder from
[atom-jepa/atom-jepa](https://huggingface.co/atom-jepa/atom-jepa) at Hub
revision `bf14d02`, and their `conf/finetune_biogen_adme.yaml` recipe: 50
epochs, encoder frozen for 10 and ramped in over 10, Huber loss, L2-SP towards
the pre-trained weights, an EMA of the weights, cosine schedule, a random one of
ten conformers per molecule each epoch, and the test prediction averaged over
all ten.

**One deviation, and the authors' code is what forces it.** Their `MTLLoss`
asserts `num_tasks > 1`; Kendall per-task uncertainty weighting has nothing to
weight when a model has one task. So `++finetune.mtl_loss=false` is in the
overrides, and the plain loss is used -- which is what one task's weighted loss
is anyway, up to a constant. Every other override is the atom-jepa study's, and
none of them changes what is trained.

## Licence

The study's code is MIT; see [LICENSE](LICENSE). MoleculeACE is MIT, the
Atom-JEPA code is MIT and its weights are CC BY 4.0, CheMeleon and Monroe carry
their own. None is vendored here; `upstream/` holds only MoleculeACE's published
results table, its Table 1 metadata, and the curation drift measured from them.
