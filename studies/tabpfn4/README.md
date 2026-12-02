# tabpfn4

[TabPFN 4](https://docs.priorlabs.ai/) is the fourth generation of the tabular
foundation model behind the strongest arm this project has run. In
[`expansion-ml-comparison`](../expansion-ml-comparison/), a frozen 720-d Monroe
encoder read by **TabPFN 3** is on top of 21 of 27 ExpansionRx combinations and
all 18 Biogen ones, beating four fine-tuned graph networks and three other
foundation models. In [`sdm-tabular`](../sdm-tabular/), swapping that head among
five other in-context models moved R² by a median of 0.042 per endpoint, against
0.208 for the representation.

So the head is the small lever. This study asks what the newest one does with
it: the same frozen Monroe embedding, the same 5×5 folds, the same held-out test
sets, the same fit and test masks, read by TabPFN 3, TabPFN 3.5 and TabPFN 4 in
turn — and set beside **Atom-JEPA-Bio fine-tuned**, the best arm in the project,
to ask whether three generations of head are enough to catch a fine-tuned 3D
encoder.

A generation step of a few thousandths of R² needs something to be measured
against, so a fourth in-context head is carried alongside: **TabICL**, which is
not a TabPFN at all, over the same embedding and the same folds. The distance to
it is the width of the gap between two families of in-context model, and it
turns out to be about the same width as the three TabPFN generations put
together.

The longer ruler is the representation, and the two **CheMeleon** arms are it.
`molpair_global` is CheMeleon's fingerprint frozen and read in context by the
reference's own head, TabPFN 3, so it differs from the reference in its
representation and nothing else; `chemeleon` is the same pre-trained encoder
used the other way, fine-tuned end to end as a multitask D-MPNN. Those two pairs
— one head over two encoders, one encoder used two ways — put a representation
step and a fine-tuning step on the same scale as the generation steps: the
fine-tuning step is about four times a generation, and the representation step
an order of magnitude.

<!-- FINDINGS:BEGIN -->
**It beats TabPFN 3, and it does not beat TabPFN 3.5.** Against the reference,
TabPFN 4 is ahead on 25 of 45 endpoint × metric calls and behind on 6, a median
+0.011 R². TabPFN 3.5, the generation before it, is ahead on 27 and behind on 4,
and the step from 3.5 to 4 is +0.002 R², positive on 9 of 15 endpoints. All six
of TabPFN 4's losses are two ExpansionRx endpoints taken on every metric — mouse
microsomal stability and mouse plasma protein binding — and 3.5 is the better arm
on both. The two data sets disagree about the head, which is the shape of the
whole result: on ExpansionRx the three generations are on top of 9, 10 and 9 of
the 27 combinations in version order, while on Biogen TabPFN 4 reaches 12 of 18
against the reference's 6.

**The estimator handicap does not explain it.** This arm runs at 4 ensemble
members where the reference ran at Monroe's 8. On the three endpoints where the
metering floor makes 8 free, doubling the ensemble moves mean R² by +0.0001, with
the largest single shift 0.0015, and 0 of 9 endpoint × metric combinations reach
p < 0.05.

**The gain does not go where the hypothesis says.** An in-context model is handed
its training rows rather than fitted to them, so the obvious guess is that a new
checkpoint helps most on the smallest endpoints. Spearman ρ between the step and
an endpoint's training-set size is +0.26 (p = 0.35); the three smallest endpoints
move by a median +0.004 R² against −0.003 for the three largest.

**Fine-tuning is still ahead, except on permeability.** Atom-JEPA-Bio is ahead of
TabPFN 4 by a median 0.042 R² and on 11 of 15 endpoints. But on the two
ExpansionRx Caco-2 endpoints the ordering reverses by 0.216 and 0.188 R² in the
frozen encoder's favour — the largest gaps either way in the study.

**A whole change of family is worth one generation.** TabPFN 4 is ahead of
TabICL on 24 of 45 calls and behind on 6, a median +0.013 R² — the same size as
the +0.011 from TabPFN 3 to TabPFN 4. Its largest margin is ExpansionRx Caco-2
A→B at +0.124 R², the same permeability endpoint where it also beats the
fine-tuned model; TabICL's largest is mouse plasma protein binding at 0.067,
which is one of the two endpoints where TabPFN 4 loses to its own reference as
well. Against the reference TabICL wins 11 of 45 and loses 21 — the only head on
Monroe's embedding that is behind on balance, and the split is by data set
rather than by endpoint: 11 wins and 7 losses on ExpansionRx against none and 14
on Biogen.

**The representation is worth ten heads.** Hold the head at the reference's own
TabPFN 3 and change only what it reads — CheMeleon's frozen fingerprint instead
of Monroe's embedding — and Monroe wins 38 of 45 calls, loses 6, and is ahead by
a median 0.129 R² on 13 of 15 endpoints. Fine-tuning CheMeleon rather than
reading it frozen recovers +0.047 of that, and leaves it a median 0.094 behind
the frozen Monroe embedding read in context; fine-tuned CheMeleon wins 11 of 45
calls against the reference and loses 34, all 11 wins on ExpansionRx and none of
18 on Biogen.

**And the head is still the small lever.** Everything this study prices, as a
median difference in R² over the 15 endpoints: the last generation step 0.002,
a generation 0.011, a change of head family 0.013, fine-tuning a 3D encoder
instead 0.042, fine-tuning CheMeleon instead of reading it in context 0.047,
changing which frozen encoder the head reads 0.129, and changing representation
and model together — Morgan counts and LightGBM for Monroe and TabPFN 3 — 0.208.
The two things a model release is about are the two smallest numbers on that
list.
<!-- FINDINGS:END -->

The report is at [docs/reports/tabpfn4.html](../../docs/reports/tabpfn4.html),
or on the
[web](https://patwalters.github.io/model-validation-central/reports/tabpfn4.html).
`06_build_page.py` publishes it directly.

## What was compared

| Method | What it is | Where it comes from |
| --- | --- | --- |
| `lgbm` | LightGBM on Morgan counts, the floor | imported |
| `chemprop_st`, `chemprop` | the two from-scratch D-MPNN arms | imported, for the site overview only |
| `chemeleon` | ChemProp + CheMeleon, fine-tuned | imported |
| `molpair_global` | CheMeleon frozen + TabPFN 3, not a Monroe arm | imported, as fold metrics |
| `monroe` | Monroe + TabPFN 3, **the reference** | imported |
| `monroe35` | Monroe + TabPFN 3.5 | imported |
| `monroe_tabpfn4` | Monroe + TabPFN 4 | **fitted here** |
| `monroe_tabicl` | Monroe + TabICL, not a TabPFN | imported |
| `bio_ft` | Atom-JEPA-Bio, fine-tuned | imported |

`monroe`, `monroe35` and `monroe_tabpfn4` are three generations of one head over
one representation, which is what makes the progression readable. The first two
were fitted locally from the `tabpfn` package by `09_run_monroe.py` in
`expansion-ml-comparison`; the third runs here. `bio_ft` is carried from
[`atom-jepa-bio`](../atom-jepa-bio/) unchanged, and the two from-scratch
ChemProp arms are carried so the study can enter the cross-study table, which
refuses a study that does not reproduce them exactly.

`monroe_tabicl` is the fourth in-context arm and the one that is not a TabPFN:
[TabICL](https://arxiv.org/abs/2602.11139), run from the authors' own `tabicl`
2.1.1 on checkpoint `tabicl-regressor-v2-20260212.ckpt` by the same
`09_run_monroe.py --head tabicl`, over the same cached embeddings and the same
folds, at the package's own defaults — among them the `n_estimators = 8` the
TabPFN 3 and 3.5 arms also ran at. It is imported rather than re-fitted for the
same reason every other arm is: two runs of one method differ by their seeds
even when nothing else does. `sdm-tabular` ran that same checkpoint again
through NVIDIA's independent `sdm` port and the two implementations landed
within 0.008 R² of each other, so its position here is a property of the model
rather than of one wrapper. Its per-fold predictions reproduce that study's
published fold metrics exactly, which is checked by rebuilding them from the
imported files.

The two [CheMeleon](https://doi.org/10.1021/acs.jcim.6c01546) arms are the same
pre-trained encoder used both ways, and neither is re-run here either.
`chemeleon` is the fine-tuned one: `chemprop`'s `--from-foundation CHEMELEON`,
trained end to end per assay family, imported from `expansion-ml-comparison`
with the rest. `molpair_global` is the frozen one: CheMeleon's 2,048-d
fingerprint cut to 2,000 features by variance and read in context by TabPFN 3 at
eight estimators, which is MolPAIR's own global baseline, imported from
[`molpair`](../molpair/). Its head is the reference's head — TabPFN 3, eight
estimators, the same 0.9 softmax temperature, the predictive mean as the point
estimate — so `monroe` against it changes the representation and nothing else.

That one arm is imported at the fold-metric level rather than as per-fold
predictions, because `molpair` treats its prediction files as regenerable and
does not track them, and re-running the arm would change its seeds. Every
figure, tally and test here consumes fold-level numbers, so nothing downstream
is weaker for it; `00_import_baselines.py` copies the rows into
`data/<ds>/imported_fold_metrics.csv` and `02_collect_metrics.py` checks each
one against the folds computed here — same endpoint, same 25 folds, same
test-set size — before appending it to `fold_metrics.csv`. The arms that study
shares with this one (`monroe`, `chemeleon`, `lgbm`) reproduce this study's fold
metrics to 2e-16, which is what makes the import safe to pair on.

## How TabPFN 4 is run

Nothing is tuned, and almost nothing is this project's choice. Monroe's own
`default_ensemble_specs()` in `monroe/eval/tabpfn.py` is

```python
[{"pca_evr": 1.0, "n_estimators": 8, "softmax_temperature": 0.9}]
```

and the TabPFN 3 and 3.5 arms ran at it. This arm keeps `softmax_temperature =
0.9` and the `output_type="mean"` point estimate — the mean of the predictive
distribution, as upstream — and `pca_evr = 1.0` asks for nothing, since it keeps
every component. The fit and test masks are the ones every other arm in the
project uses: the four fifths of `ds == 'train'` outside the held-out fold that
have a value for the endpoint, scored on every `ds == 'test'` molecule that has
one. The held-out fifth is unused, since there is no training loop to stop.

One setting differs from the reference, and it is not a free choice.

### TabPFN 4 is API-only, and it is metered

There are no local weights. The
[changelog](https://docs.priorlabs.ai/changelog/tabpfn-4) says TabPFN 4 "is
API-exclusive at launch with open-weights and VPC releases to come soon", so
every fold is a request to Prior Labs' service through `tabpfn-client`, and
every request is charged against a monthly credit budget. At 720 features the
full protocol costs

| Estimators | 375 folds | of a 5,000,000 budget |
| --- | --- | --- |
| 4 | 4,500,000 | 90% |
| 8 | 6,033,154 | 121% |

so eight does not fit and this arm runs at **four**, which is TabPFN 4's own
default. The quotes come from the service's own `estimate_cost`, which prices
the shapes without uploading data or spending credits, so the whole protocol can
be costed before any of it is sent. `price_folds.py` does that and writes
`fold_cost_estimates.csv`, every fold priced both ways.

Cost here is dominated by the floor, not by the data: a request is charged at
least 12,000 credits whatever its size, and at four estimators every one of the
375 folds prices at exactly that — a 188-molecule endpoint and a 4,031-molecule
one cost the same, which is why the total is exactly 375 × 12,000. So the
protocol's 25 replicates, not the molecule count, are what the budget pays for.
At eight estimators the floor stops binding on all but three endpoints, which is
both why the protocol costs 6.0M there and why the control below is free.

### The confound, and where it is measured

A difference between this arm and the reference is therefore a difference in two
things: the model generation, and 8 estimators against 4. That is measured
rather than argued about. On the endpoints whose folds price at the floor, 8
estimators cost exactly what 4 do, so the control is free there and
`05_estimator_control.py` reports how far it moves the same folds the arm was
scored on. It is a bound from the smallest endpoints, and nothing is subtracted
from any headline number.

## Running it

TabPFN 4 needs no GPU — the model runs at Prior Labs — only an API key, from
[platform.priorlabs.ai](https://platform.priorlabs.ai/account/api-keys). Set
`TABPFN_TOKEN`; `01_run_tabpfn4.py` also reads it out of `~/.bashrc`, because a
non-interactive `ssh` session does not source that file and the run is usually
started over `ssh`. The key is never printed.

```bash
conda create -n tabpfn4 python=3.12
pip install --upgrade "tabpfn-client>=0.11.2" pandas numpy scipy scikit-learn pyarrow

# The molecule table, the folds and the Monroe embeddings, from the source studies
for ds in expansion biogen; do
  ADME_DATASET=$ds python 00_import_baselines.py --inputs-only
done

python 01_run_tabpfn4.py --dry-run     # price every fold, send nothing
nohup ./run_tabpfn4.sh >> logs/tabpfn4.log 2>&1 &    # all 375 folds
```

Every fold is a resume point, which matters more here than in the GPU studies:
an interrupted run has already spent the credits for what it finished, so
restarting re-runs nothing. The run also refuses to start work it cannot pay
for — `--max-credits` is a ceiling on cumulative account usage, checked against
`get_api_usage()` and the fold's own quote before each request, so a fold that
costs more than expected cannot overrun the budget.

Failures that say nothing about the fold are waited out rather than allowed to
end the run: the rate limit, and the service abandoning a request in its own
worker queue. That second one is not hypothetical. On the run reported here, one
ExpansionRx request came back as

```
PredictFailedError: ... request failed after 4 retries and was abandoned by the
worker queue (error code INTERNAL_ERROR)
```

after 325 of the 375 folds, and the client had already made its own four
attempts by the time it surfaced. The run was restarted and finished the
remaining folds; `RETRY_PATTERNS` in `01_run_tabpfn4.py` is what now waits that
out. Anything that is an answer rather than a transport failure — a rejected
request, a bad token, a fold over the credit ceiling — is still raised, because
a run that carries on past a real error produces a page whose numbers nobody can
account for.

The estimator-count control, on the endpoints where it is free:

```bash
ADME_DATASET=biogen python 01_run_tabpfn4.py --n-estimators 8 \
    --endpoint LOG_HPPB LOG_RPPB
ADME_DATASET=expansion python 01_run_tabpfn4.py --n-estimators 8 \
    --endpoint LOG_MGMB
```

Then, on a machine with the report environment (`requirements.txt`) and the
predictions synced over:

```bash
for ds in expansion biogen; do
  ADME_DATASET=$ds python 00_import_baselines.py   # the nine imported arms
  ADME_DATASET=$ds python 02_collect_metrics.py    # -> fold_metrics.csv
  ADME_DATASET=$ds python 03_report.py             # Tukey, paired, delta figures
done
python 04_version_summary.py       # every arm against the reference
python 05_estimator_control.py     # 8 estimators against 4, where it is free
python 06_build_page.py            # -> results/report.html and docs/reports/tabpfn4.html
```

## What each phase costs

<!-- COST:BEGIN -->
All 375 folds, on no GPU at this end — the model runs at Prior Labs and the arm
is an HTTP client.

| | Folds | Median s / fold | Slowest fold | Wall clock | Credits |
| --- | --- | --- | --- | --- | --- |
| ExpansionRx | 225 | 6.2 | 94 s | 44 min | 2,700,000 |
| Biogen ADME | 150 | 5.6 | 93 s | 18 min | 1,800,000 |
| Estimator control | 15 | 6.0 | — | 3 min | 180,000 |

The account was billed 4,524,000 credits for the arm and 4,704,000 including the
control, against a 5,000,000 monthly budget. `results/*/timing.csv` accounts for
4,296,000 of that over 358 folds: 17 folds were run before the timing log
existed, and the request the service abandoned was charged without returning a
prediction. The account is the figure of record, and
`results/cost.csv` is what the pipeline measured.

Latency is the service's, not the protocol's: the median fold takes six seconds
and the slowest ninety-four, with no relationship to fold size. The whole study
is an hour of wall clock, which is the one place an API arm beats a GPU arm
outright — the comparable fine-tuned studies in this repository cost 27 to 219
GPU hours.
<!-- COST:END -->
