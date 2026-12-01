#!/usr/bin/env python
"""Step 1: TabPFN 4 over the frozen Monroe embeddings, one request per fold.

TabPFN 4 is an in-context learner: handed the fold's labelled training rows and
the unlabelled test rows, it returns the test predictions from one forward pass,
with no weight updates and nothing tuned per task. That is exactly what TabPFN 3
does in the `monroe` arm of the source comparison, so this drops into the same
slot -- the same cached 720-d Monroe embedding per molecule, the same folds, the
same fit and test masks, the same per-fold seed -- and the only thing that
changes is the head.

Unlike every other head this project has run, TabPFN 4 has no local weights: it
is API-only at launch, so each fold is a request to Prior Labs' service and is
metered. Three things follow, and all three are handled here rather than left to
the operator:

  * Every fold is a resume point, as in the other studies, because a run that is
    interrupted half way through has already spent the credits for what it
    finished.
  * The run refuses to start work it cannot pay for. `--max-credits` is a
    ceiling on cumulative account usage, checked against `get_api_usage()`
    before every request and again from `estimate_cost`, so the budget cannot be
    overrun by a fold that turns out to cost more than expected.
  * Requests are paced under the 60-per-minute predict limit, and a 429 is
    retried after the interval the service asks for.

The settings are Monroe's own, not this project's. `monroe/eval/tabpfn.py`'s
`default_ensemble_specs()` is `[{"pca_evr": 1.0, "n_estimators": 8,
"softmax_temperature": 0.9}]`, and the v3 and v3.5 arms ran at it; this arm
carries the temperature and the `output_type="mean"` point estimate over
unchanged. The estimator count is 4, which is TabPFN 4's own default and the
only count the credit budget allows over 375 folds -- see config.py.

    python 01_run_tabpfn4.py                                     # 225 expansion folds
    ADME_DATASET=biogen python 01_run_tabpfn4.py                 # 150 biogen folds
    python 01_run_tabpfn4.py --endpoint LOG_MGMB --repeat 0 --fold 0   # smoke test
    python 01_run_tabpfn4.py --dry-run                           # price it, send nothing

The estimator-count control, on the endpoints whose folds price at the metering
floor, where 8 estimators cost what 4 do:

    ADME_DATASET=biogen python 01_run_tabpfn4.py --n-estimators 8 \
        --endpoint LOG_HPPB LOG_RPPB --repeat 0

The embeddings come from the source repository; run
`00_import_baselines.py --inputs-only` on the machine with the API key first.
"""

import argparse
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

import config as cfg

# Pace requests under the 60-per-minute predict limit, with room to spare.
MIN_REQUEST_INTERVAL = 1.1
# A 429 names its own wait in Retry-After; these are the fallbacks, and they are
# also what a transient server-side failure waits.
RETRY_WAITS = [30, 60, 120, 300, 600]
# What is worth retrying. The service occasionally abandons a request in its own
# worker queue -- the client has already made its four attempts by the time that
# surfaces, so the wait here is on top of those. These are transport and
# capacity failures, not answers: a rejected request, a bad token or a fold over
# the credit ceiling is not retried, because retrying it would fail the same way.
RETRY_PATTERNS = (
    r"429", r"rate limit", r"too many requests",          # capacity, named
    r"INTERNAL_ERROR", r"abandoned by the worker queue",  # the service gave up
    r"\b50[0234]\b", r"bad gateway", r"service unavailable", r"gateway time",
    r"timed? ?out", r"connection (reset|aborted|error)", r"remote (end closed|disconnected)",
)


def api_token() -> str:
    """The Prior Labs key, from the environment or from ~/.bashrc.

    A non-interactive ssh session does not source .bashrc, which is where the
    key lives on the machine this runs on, so it is read out of the file rather
    than requiring the caller to export it. It is never printed.
    """
    token = os.environ.get("TABPFN_TOKEN")
    if token:
        return token
    bashrc = Path.home() / ".bashrc"
    if bashrc.exists():
        for line in bashrc.read_text().splitlines():
            m = re.match(r"""\s*export\s+TABPFN_TOKEN=["']?([^"'\s]+)""", line)
            if m:
                return m.group(1)
    raise SystemExit("TABPFN_TOKEN is not set and not in ~/.bashrc")


def check_client() -> str:
    """Refuse to run if the installed client cannot select TabPFN 4."""
    import tabpfn_client

    version = getattr(tabpfn_client, "__version__", "0")
    parts = tuple(int(p) for p in re.findall(r"\d+", version)[:3])
    if parts < cfg.MIN_CLIENT:
        raise SystemExit(
            f"tabpfn-client {version} cannot select {cfg.TABPFN4_MODEL}; "
            f"need >= {'.'.join(map(str, cfg.MIN_CLIENT))}"
        )
    return version


def usage() -> tuple[int, int]:
    """Credits used and the account limit, parsed from the client's summary.

    The client returns a sentence, not a structure: "Currently, you have used 0
    of the allowed limit of 5000000 credits. The limit will reset at
    2027-01-01 ...". Only the two numbers around "of the allowed limit of" are
    credits -- the reset date supplies others -- so they are matched by name
    rather than by position.
    """
    from tabpfn_client import get_api_usage

    text = str(get_api_usage())
    m = re.search(
        r"used\s+([\d,]+)\s+of\s+the\s+allowed\s+limit\s+of\s+([\d,]+)", text, re.I
    )
    if not m:
        raise SystemExit(f"cannot read credit usage from {text!r}")
    return int(m.group(1).replace(",", "")), int(m.group(2).replace(",", ""))


def load_embeddings(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    if not cfg.MONROE_NPZ.exists():
        raise SystemExit(
            f"{cfg.MONROE_NPZ} not found -- run 00_import_baselines.py --inputs-only"
        )
    cached = np.load(cfg.MONROE_NPZ, allow_pickle=False)
    X, ok, names = cached["X"], cached["ok"], cached["names"]
    if len(X) != len(df) or not np.array_equal(names, df[cfg.ID_COL].to_numpy().astype(str)):
        raise SystemExit(f"{cfg.MONROE_NPZ.name} does not line up with {cfg.MASTER_CSV.name}")
    if X.shape[1] != cfg.EMBEDDING_DIM:
        raise SystemExit(f"expected {cfg.EMBEDDING_DIM}-d embeddings, got {X.shape[1]}")
    return X, ok


def fold_masks(df: pd.DataFrame, folds: pd.DataFrame, endpoint: str, repeat: int,
               fold: int) -> tuple[np.ndarray, np.ndarray]:
    """The same two masks 02_run_lightgbm.py and 09_run_monroe.py use upstream."""
    held_out = folds[folds["repeat"] == repeat].set_index(cfg.ID_COL)["fold"]
    fold_of = df[cfg.ID_COL].map(held_out).to_numpy()  # NaN for the test molecules

    measured = df[endpoint].notna().to_numpy()
    is_test = (df[cfg.SET_COL] == "test").to_numpy()
    return measured & ~is_test & (fold_of != fold), measured & is_test


def make_predictor(n_estimators: int):
    """One fold's test predictions from its training rows, in one request.

    A fresh regressor per fold, seeded per fold, so a fold does not depend on
    the folds run before it and the run is resumable at any point. `fit` uploads
    the training rows and `predict` asks for the mean of the predictive
    distribution, the same `output_type` the v3 and v3.5 arms used.
    """
    from tabpfn_client import TabPFNRegressor

    def predict(X_fit, y_fit, X_test, seed):
        model = TabPFNRegressor(
            model_path=cfg.TABPFN4_MODEL,
            n_estimators=n_estimators,
            softmax_temperature=cfg.SOFTMAX_TEMPERATURE,
            random_state=seed,
        )
        model.fit(X_fit, y_fit)
        return model.predict(X_test, output_type=cfg.OUTPUT_TYPE)

    return predict


def price(X_fit, X_test, n_estimators: int) -> int:
    """What the service says this fold will cost, without uploading anything."""
    from tabpfn_client import estimate_cost

    est = estimate_cost(X_fit, X_test, model_version="v4", n_estimators=n_estimators)
    return int(est.estimated_cost)


def transient(text: str) -> bool:
    return any(re.search(p, text, re.I) for p in RETRY_PATTERNS)


def with_retries(call, label: str):
    """Run `call`, waiting out a refusal the service is likely to recover from.

    One fold is one request, and a request can fail for reasons that say nothing
    about the fold: the rate limit, or the service abandoning it in its own
    worker queue. Losing the run to either would mean restarting a job that has
    already spent credits, so those are waited out here. Anything else is raised,
    because a run that keeps going after a real error produces a page whose
    numbers nobody can account for.
    """
    for attempt, fallback in enumerate([*RETRY_WAITS, None]):
        try:
            return call()
        except Exception as exc:  # noqa: BLE001 -- the client wraps HTTP errors
            text = str(exc)
            if fallback is None or not transient(text):
                raise
            asked = re.search(r"retry[- ]after\D{0,10}(\d+)", text, re.I)
            wait = int(asked.group(1)) if asked else fallback
            print(f"  {label}: {text.splitlines()[0][:120]} -- waiting {wait}s "
                  f"(attempt {attempt + 1} of {len(RETRY_WAITS)})", flush=True)
            time.sleep(wait)
    raise SystemExit(f"{label}: still failing after {len(RETRY_WAITS)} waits")


def run_fold(df, X, ok, folds, method, out_dir, endpoint, repeat, fold, force,
             predict, n_estimators, timings, budget, dry_run, pacer) -> int:
    """Fit and predict one fold. Returns the credits it was quoted."""
    out_path = out_dir / f"{endpoint}_r{repeat}_f{fold}.csv"
    if out_path.exists() and not force:
        return 0

    fit_mask, test_mask = fold_masks(df, folds, endpoint, repeat, fold)
    dropped = int((fit_mask & ~ok).sum() + (test_mask & ~ok).sum())
    if dropped:
        raise SystemExit(f"{endpoint} r{repeat} f{fold}: {dropped} molecules have no embedding")

    y = df[endpoint].to_numpy()
    X_fit, y_fit, X_test = X[fit_mask], y[fit_mask], X[test_mask]
    label = f"{endpoint} r{repeat} f{fold}"

    quote = price(X_fit, X_test, n_estimators)
    used, limit = usage()
    ceiling = min(budget, limit)
    if used + quote > ceiling:
        raise SystemExit(
            f"{label}: {quote:,} credits would take usage to {used + quote:,}, "
            f"over the {ceiling:,} ceiling. Nothing was sent. Raise --max-credits "
            f"or wait for the budget to reset."
        )
    if dry_run:
        print(f"  {label:<26} fit={fit_mask.sum():>5} test={test_mask.sum():>5} "
              f"would cost {quote:,} (used {used:,}/{ceiling:,})", flush=True)
        return quote

    pacer()
    start = time.time()
    pred = with_retries(
        lambda: predict(X_fit, y_fit, X_test, cfg.fold_seed(repeat, fold)), label
    )
    seconds = time.time() - start

    pred = np.asarray(pred, dtype=float)
    if pred.shape != (int(test_mask.sum()),):
        raise SystemExit(f"{label}: got {pred.shape} predictions for "
                         f"{int(test_mask.sum())} test molecules")
    if not np.all(np.isfinite(pred)):
        raise SystemExit(f"{label}: non-finite predictions")

    test_df = df.loc[test_mask]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "method": method,
            "endpoint": endpoint,
            "repeat": repeat,
            "fold": fold,
            cfg.ID_COL: test_df[cfg.ID_COL].to_numpy(),
            cfg.SMILES_COL: test_df[cfg.SMILES_COL].to_numpy(),
            "y_true": y[test_mask],
            "y_pred": pred,
        },
        columns=cfg.PRED_COLUMNS,
    ).to_csv(out_path, index=False)

    timings.append({
        "method": method, "endpoint": endpoint, "repeat": repeat, "fold": fold,
        "n_fit": int(fit_mask.sum()), "n_test": int(test_mask.sum()),
        "n_estimators": n_estimators, "seconds": seconds, "credits": quote,
    })
    return quote


def save_timings(timings: list[dict], path: Path) -> None:
    if not timings:
        return
    new = pd.DataFrame(timings)
    if path.exists():
        old = pd.read_csv(path)
        key = ["method", "endpoint", "repeat", "fold"]
        old = old[~old.set_index(key).index.isin(new.set_index(key).index)]
        new = pd.concat([old, new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False)
    timings.clear()


def make_pacer():
    """Keep at least MIN_REQUEST_INTERVAL between request starts."""
    last = [0.0]

    def wait() -> None:
        gap = time.time() - last[0]
        if gap < MIN_REQUEST_INTERVAL:
            time.sleep(MIN_REQUEST_INTERVAL - gap)
        last[0] = time.time()

    return wait


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--endpoint", nargs="+", default=cfg.TARGET_COLS, choices=cfg.TARGET_COLS)
    parser.add_argument("--repeat", nargs="+", type=int, default=cfg.REPEATS, choices=cfg.REPEATS)
    parser.add_argument("--fold", nargs="+", type=int, default=cfg.FOLDS, choices=cfg.FOLDS)
    parser.add_argument("--force", action="store_true",
                        help="re-run folds that already have predictions (spends credits again)")
    parser.add_argument("--n-estimators", type=int, default=cfg.N_ESTIMATORS,
                        help=f"ensemble members per request (default: {cfg.N_ESTIMATORS}, "
                             "TabPFN 4's own default). Any other value is a control and "
                             "is written outside predictions/.")
    parser.add_argument("--max-credits", type=int, default=4_900_000,
                        help="ceiling on cumulative account usage; no request is sent that "
                             "would cross it (default: 4,900,000 of the 5,000,000 budget)")
    parser.add_argument("--dry-run", action="store_true",
                        help="price every fold and send nothing")
    args = parser.parse_args()

    if not cfg.MASTER_CSV.exists():
        raise SystemExit(f"{cfg.MASTER_CSV} not found -- run 00_import_baselines.py first")
    cfg.ensure_dirs()

    os.environ["TABPFN_TOKEN"] = api_token()
    client_version = check_client()

    is_control = args.n_estimators != cfg.N_ESTIMATORS
    method = cfg.TABPFN4_METHOD
    if is_control:
        out_dir = cfg.CONTROL_DIR / f"{method}_e{args.n_estimators}"
        method = f"{method}_e{args.n_estimators}"
        timing_csv = cfg.CONTROL_DIR / "timing.csv"
    else:
        out_dir = cfg.PRED_DIR / cfg.TABPFN4_METHOD
        timing_csv = cfg.TIMING_CSV
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(cfg.MASTER_CSV)
    X, ok = load_embeddings(df)
    folds = pd.read_csv(cfg.FOLD_CSV)

    used, limit = usage()
    print(f"{method}: tabpfn-client {client_version}, model {cfg.TABPFN4_MODEL}, "
          f"{args.n_estimators} estimators, softmax_temperature "
          f"{cfg.SOFTMAX_TEMPERATURE}, output_type {cfg.OUTPUT_TYPE!r}", flush=True)
    print(f"{cfg.ACTIVE.label}: {used:,} of {limit:,} credits used, "
          f"ceiling {min(args.max_credits, limit):,}"
          + ("  [dry run]" if args.dry_run else ""), flush=True)

    pacer = make_pacer()
    timings: list[dict] = []
    spent = 0
    for endpoint in args.endpoint:
        start = time.time()
        for repeat in args.repeat:
            for fold in args.fold:
                spent += run_fold(df, X, ok, folds, method, out_dir, endpoint, repeat,
                                  fold, args.force, make_predictor(args.n_estimators),
                                  args.n_estimators, timings, args.max_credits,
                                  args.dry_run, pacer)
        if not args.dry_run:
            save_timings(timings, timing_csv)
            n = len(list(out_dir.glob(f"{endpoint}_r*_f*.csv")))
            print(f"{endpoint:<17} {n:>2}/25 folds  ({time.time() - start:.1f}s, "
                  f"{spent:,} credits so far)", flush=True)

    final, _ = usage()
    print(f"\n{'quoted' if args.dry_run else 'spent'} {spent:,} credits; "
          f"account now reads {final:,} of {limit:,}", flush=True)


if __name__ == "__main__":
    main()
