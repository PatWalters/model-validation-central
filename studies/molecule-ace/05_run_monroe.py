#!/usr/bin/env python
"""Step 5: Monroe + TabPFN 3 -- a frozen encoder read in context, 750 times.

Monroe (Banaszewski and Fitzgibbon, arXiv 2608.18982) is a 58.5 M-parameter
GRIT graph transformer pre-trained on 81 M PM6 molecules and 1,089 PCBA assays.
What makes it different from the other arms here is that nothing is trained
downstream: the encoder is frozen, each molecule becomes one 720-d vector, and
TabPFN 3 predicts the potency *in context* -- handed the fold's training
embeddings together with their labels, returning the test predictions in a
single forward pass, with no weight updates and no per-target hyperparameters.

That makes it the natural arm to ask the paper's question of. MoleculeACE's
finding was that methods which lean on structural similarity are the ones
activity cliffs punish, and an in-context model over a frozen similarity-shaped
embedding is about as pure a case of that as the current field offers.

Two phases:

  --embed   featurise all 35,632 unique molecules (RDKit ETKDG + MMFF94s
            conformer, then the encoder) and cache the result in molecules.csv
            row order. Done once: the encoder never sees a label, so all 750
            folds reuse it.
  (default) for each target x repeat x fold, fit TabPFN on the fit
            embeddings and predict that target's test molecules.

The fit and test rows come from `arm_kit.fold_rows`, the same call every other
arm makes, so Monroe trains on exactly the molecules they train on. The
held-out fifth is unused, as it is for LightGBM and the SVM -- there is no early
stopping to do when there is no training loop.

Everything about the model is the authors' own: their checkpoint, their
`embed_smiles`, their `fit_predict_tabpfn` and their `default_ensemble_specs`.
The one choice made here is `output_type="mean"`, TabPFN's default and the one
their own example uses.

    MONROE_HOME=~/software/monroe python 05_run_monroe.py --embed
    python 05_run_monroe.py
    python 05_run_monroe.py --target CHEMBL2034_Ki --repeat 0 --fold 0   # smoke test

TabPFN's weights are licence-gated per major version. Set TABPFN_TOKEN, or put
the regressor checkpoint in ~/.cache/tabpfn, and run in an environment whose
`tabpfn` loads TabPFN 3 -- the preflight check refuses anything else, since the
checkpoint is chosen by the library rather than by anything in this script.
"""

import argparse
import os
import socket
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import arm_kit
import config as cfg

MONROE_HOME = Path(
    os.environ.get("MONROE_HOME", cfg.MONROE_HOME)
).expanduser().resolve()
CHECKPOINT_DIR = MONROE_HOME / "checkpoint"
TABPFN_VERSION = "v3"


def monroe_modules():
    """Import Monroe from its checkout, failing loudly if the weights are absent."""
    if not (CHECKPOINT_DIR / "weights.pt").exists():
        raise SystemExit(
            f"no Monroe checkpoint at {CHECKPOINT_DIR}\n"
            f"set MONROE_HOME to the monroe checkout (currently {MONROE_HOME}) and "
            "run `git lfs pull` in it"
        )
    if str(MONROE_HOME) not in sys.path:
        sys.path.insert(0, str(MONROE_HOME))

    from monroe.eval.embed import embed_smiles
    from monroe.model.ckpt import load_ckpt

    return load_ckpt, embed_smiles


def check_head() -> None:
    """Refuse to run if the installed tabpfn would load a different checkpoint.

    The checkpoint is chosen by the library, not by this script, so a run in the
    wrong environment would quietly write a different head's predictions under
    this arm's name.
    """
    import tabpfn
    from tabpfn.settings import settings

    default = settings.tabpfn.model_version.value
    if default != TABPFN_VERSION:
        raise SystemExit(
            f"this arm is Monroe + TabPFN {TABPFN_VERSION}, but tabpfn "
            f"{tabpfn.__version__} would load {default} by default. Run it in an "
            f"environment with tabpfn 8.x, or set TABPFN_MODEL_VERSION={TABPFN_VERSION}."
        )
    print(f"tabpfn {tabpfn.__version__} loads TabPFN {default}")


def build_embeddings(molecules: pd.DataFrame, batch_size: int, workers: int | None) -> None:
    """Embed every unique molecule once and cache it in molecules.csv row order.

    A molecule the featuriser cannot build a graph for comes back as a NaN row
    with `ok` false rather than being dropped, so a later fold can name the
    missing molecule instead of quietly training on a smaller set than the other
    arms.
    """
    import torch

    load_ckpt, embed_smiles = monroe_modules()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = load_ckpt(str(CHECKPOINT_DIR)).to(device).eval()
    print(f"loaded Monroe from {CHECKPOINT_DIR} on {device}")

    smiles = list(molecules[cfg.SMILES_COL])
    print(f"embedding {len(smiles):,} unique molecules")

    start = time.time()
    lookup = embed_smiles(smiles, encoder, device=device, batch_size=batch_size,
                          n_workers=workers)
    print(f"embedded {len(lookup):,}/{len(smiles):,} in {time.time() - start:.0f}s")

    width = len(next(iter(lookup.values())))
    if width != cfg.MONROE_EMBEDDING_DIM:
        raise SystemExit(f"expected {cfg.MONROE_EMBEDDING_DIM}-d embeddings, got {width}")

    X = np.full((len(smiles), width), np.nan, dtype=np.float32)
    ok = np.zeros(len(smiles), dtype=bool)
    for row, smi in enumerate(smiles):
        vector = lookup.get(smi)
        if vector is not None:
            X[row] = vector
            ok[row] = True

    cfg.MONROE_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cfg.MONROE_NPZ, X=X, ok=ok,
                        names=molecules[cfg.ID_COL].to_numpy().astype(str))
    missing = int((~ok).sum())
    print(f"wrote {cfg.MONROE_NPZ.name}  {X.shape}"
          + (f"  ({missing} molecules failed to featurise)" if missing else ""))


def load_embeddings(molecules: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    if not cfg.MONROE_NPZ.exists():
        raise SystemExit(f"{cfg.MONROE_NPZ} not found -- run 05_run_monroe.py --embed first")
    cached = np.load(cfg.MONROE_NPZ, allow_pickle=False)
    X, ok, names = cached["X"], cached["ok"], cached["names"]
    if len(X) != len(molecules) or not np.array_equal(
        names, molecules[cfg.ID_COL].to_numpy().astype(str)
    ):
        raise SystemExit(
            f"{cfg.MONROE_NPZ.name} does not line up with {cfg.MOLECULES_CSV.name} -- "
            "re-run with --embed"
        )
    return X, ok


def make_predictor(output_type: str):
    """The authors' own TabPFN call, as a function of one fold's rows."""
    monroe_modules()  # puts MONROE_HOME on sys.path for monroe.eval.tabpfn
    from monroe.eval.tabpfn import default_ensemble_specs, fit_predict_tabpfn

    specs = default_ensemble_specs()

    def predict(X_fit, y_fit, X_test, seed):
        return fit_predict_tabpfn(
            X_fit, y_fit, X_test, is_classification=False,
            ensemble_specs=specs, seed=seed, output_type=output_type,
        )

    return predict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embed", action="store_true", help="build the embedding cache and stop")
    parser.add_argument("--target", nargs="+", default=cfg.TARGETS, choices=cfg.TARGETS)
    parser.add_argument("--repeat", nargs="+", type=int, default=cfg.REPEATS, choices=cfg.REPEATS)
    parser.add_argument("--fold", nargs="+", type=int, default=cfg.FOLDS, choices=cfg.FOLDS)
    parser.add_argument("--force", action="store_true", help="refit folds that have predictions")
    parser.add_argument("--reverse", action="store_true", help="walk the sweep backwards")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="molecules per encoder forward pass while embedding")
    parser.add_argument("--workers", type=int, default=None,
                        help="conformer-generation processes (default: every core)")
    parser.add_argument("--output-type", default="mean", choices=["mean", "median"],
                        help="TabPFN point estimate (default: mean, as in Monroe's own example)")
    args = parser.parse_args()

    cfg.ensure_dirs()
    molecules = arm_kit.load_molecules()

    if args.embed:
        build_embeddings(molecules, args.batch_size, args.workers)
        return

    check_head()
    master = arm_kit.load_master()
    folds = arm_kit.load_folds()
    X, ok = load_embeddings(molecules)
    row_of = arm_kit.molecule_rows(molecules)
    predict = make_predictor(args.output_type)

    queue = arm_kit.todo(cfg.MONROE_METHOD, args.target, args.repeat, args.fold, args.force)
    if args.reverse:
        queue = list(reversed(queue))
    print(f"{len(queue)} (target, fold) combinations to run on {socket.gethostname()}", flush=True)

    started = time.time()
    n_run = 0
    for i, (target, repeat, fold) in enumerate(queue, start=1):
        if (target, repeat, fold) in arm_kit.claimed_elsewhere(cfg.MONROE_METHOD) and not args.force:
            continue
        fit, _val, test = arm_kit.fold_rows(master, folds, target, repeat, fold)
        fit_rows = [row_of[n] for n in fit[cfg.ID_COL]]
        test_rows = [row_of[n] for n in test[cfg.ID_COL]]

        dropped = int((~ok[fit_rows]).sum() + (~ok[test_rows]).sum())
        if dropped:
            raise SystemExit(
                f"{target} r{repeat} f{fold}: {dropped} molecules have no Monroe embedding, "
                "so this fold would not be comparable with the other arms"
            )

        pred = predict(X[fit_rows], fit[cfg.Y_COL].to_numpy(), X[test_rows],
                       cfg.fold_seed(repeat, fold))
        arm_kit.write_predictions(cfg.MONROE_METHOD, target, repeat, fold, test, pred)

        n_run += 1
        if i % 10 == 0 or i == len(queue):
            elapsed = time.time() - started
            eta = elapsed / n_run * (len(queue) - i)
            print(f"  {i}/{len(queue)}  {target} r{repeat} f{fold}  "
                  f"elapsed {timedelta(seconds=int(elapsed))}, "
                  f"eta {timedelta(seconds=int(eta))}", flush=True)

    print(f"\n{cfg.MONROE_METHOD}: {arm_kit.coverage(cfg.MONROE_METHOD)} fold predictions on disk")


if __name__ == "__main__":
    main()
