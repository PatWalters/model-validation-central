#!/usr/bin/env python
"""Step 3: the paper's own best strategy, re-run on these folds -- the bridge.

MoleculeACE's finding was that descriptor-based methods beat the graph and
SMILES networks on activity cliffs, and the strategy on top of its RMSE_cliff
ranking was a support vector machine on ECFP. That arm is re-run here, because
it is the one thing this study can put on both scales at once:

  * the paper published its RMSE and RMSE_cliff per target, imported in
    step 8 as `pub_SVM_ECFP`;
  * this script fits the same model, with the same featurisation and the same
    per-target hyperparameters, on the 25 folds every modern arm is fitted on.

The gap between those two numbers is what a reader needs in order to know
whether `pub_*` values can be read against the arms fitted here. Without it,
the published column and our columns are two scales with nothing joining them.

Nothing about the model is this study's choice:

  * **Featurisation.** 1024-bit ECFP, radius 2, exactly
    `MoleculeACE.benchmark.featurization`'s `ecfp`:
    `GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)`. Deliberately not the
    2048-bit Morgan *counts* LightGBM reads -- `lgbm` has to stay the arm it is
    in every other study here, so both featurisations are computed.
  * **Model.** `sklearn.svm.SVR(**hyperparameters)` on the raw bits, which is
    all `MoleculeACE.models.ml.SVM` is. No scaling, because upstream does none.
  * **Hyperparameters.** Per target, read from
    `configures/benchmark/<target>/SVM_ECFP.yml` -- the values the paper
    selected by Bayesian optimisation.

The one difference from the published run, and it cannot be avoided: those
hyperparameters were selected on each target's *whole* training set, and here
they are applied to four fifths of it. The fold models are therefore fitted
with hyperparameters tuned on a slightly larger sample that includes their own
validation fifth. That favours this arm slightly, which is the safe direction
for a reference arm the modern methods are being measured against.

The held-out fifth is unused: an SVR with fixed hyperparameters has nothing to
stop early.

Separating the protocol from everything else
--------------------------------------------
`--full-train` fits the same model on each target's *whole* training set, once,
which is exactly what the paper did. That is not an arm -- it has no folds, so
it is written to results/sensitivity/ where step 9 will not sweep it up -- it is
the control that splits the gap between the published numbers and ours into its
two parts:

  * `svm_ecfp_full` against the published value: everything except the folds --
    library versions, the descriptor implementation, the data as re-read here.
    This should be near zero.
  * `svm_ecfp` against `svm_ecfp_full`: the cost of training each fold model on
    four fifths of the training molecules instead of all of them.

Without that split, the offset between the published column and ours could be
either, and the imported arms could not be read against the fitted ones.

    python 03_run_svm.py
    python 03_run_svm.py --target CHEMBL2034_Ki --repeat 0 --fold 0   # smoke test
    python 03_run_svm.py --full-train                                # the control
"""

import argparse
import time

import numpy as np
import pandas as pd
import yaml
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from sklearn.svm import SVR

import arm_kit
import config as cfg

RDLogger.DisableLog("rdApp.*")


def read_hyperparameters() -> dict[str, dict]:
    """The paper's selected SVM hyperparameters, one set per target."""
    chosen = {}
    for target in cfg.TARGETS:
        path = (cfg.BENCHMARK_CONFIGS / target
                / f"{cfg.BRIDGE_ALGORITHM}_{cfg.BRIDGE_DESCRIPTOR}.yml")
        if not path.exists():
            raise SystemExit(f"{path} not found -- is MOLECULEACE_HOME set correctly?")
        chosen[target] = yaml.safe_load(path.read_text())

    frame = pd.DataFrame(chosen).T
    frame.index.name = "target"
    frame.to_csv(cfg.TABLE_DIR / "svm_hyperparameters.csv")
    print(f"read {len(chosen)} per-target hyperparameter sets from "
          f"{cfg.BRIDGE_ALGORITHM}_{cfg.BRIDGE_DESCRIPTOR}.yml; distinct settings:")
    print(frame.value_counts().to_string())
    return chosen


def ecfp_bits(molecules: pd.DataFrame, force: bool = False) -> np.ndarray:
    """The paper's 1024-bit ECFP4 for every unique molecule, cached to disk."""
    if cfg.ECFP_BITS_NPY.exists() and not force:
        fps = np.load(cfg.ECFP_BITS_NPY)
        if len(fps) == len(molecules):
            print(f"loaded cached ECFP {fps.shape} from {cfg.ECFP_BITS_NPY.name}")
            return fps
        print("cached ECFP does not match molecules.csv, recomputing")

    # rdFingerprintGenerator is the supported path to the same bit vector
    # GetMorganFingerprintAsBitVect returns; the deprecated helper upstream calls
    # forwards to this generator in current RDKit.
    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=cfg.PAPER_ECFP_RADIUS, fpSize=cfg.PAPER_ECFP_BITS
    )
    start = time.time()
    fps = np.array(
        [gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in molecules[cfg.SMILES_COL]],
        dtype=np.float32,
    )
    np.save(cfg.ECFP_BITS_NPY, fps)
    print(f"computed ECFP {fps.shape} in {time.time() - start:.1f}s -> {cfg.ECFP_BITS_NPY.name}")
    return fps


def check_against_upstream(molecules: pd.DataFrame, fps: np.ndarray, n: int = 200) -> None:
    """Confirm the generator reproduces upstream's deprecated call bit for bit."""
    from rdkit.Chem.AllChem import GetMorganFingerprintAsBitVect

    rng = np.random.default_rng(cfg.RANDOM_SEED)
    idx = rng.choice(len(molecules), size=min(n, len(molecules)), replace=False)
    for i in idx:
        mol = Chem.MolFromSmiles(molecules[cfg.SMILES_COL].iloc[i])
        want = np.array(
            GetMorganFingerprintAsBitVect(mol, cfg.PAPER_ECFP_RADIUS,
                                          nBits=cfg.PAPER_ECFP_BITS),
            dtype=np.float32,
        )
        if not np.array_equal(want, fps[i]):
            raise SystemExit(
                f"ECFP mismatch on {molecules[cfg.ID_COL].iloc[i]}: the generator and "
                "upstream's GetMorganFingerprintAsBitVect disagree"
            )
    print(f"ECFP matches upstream's own call on {len(idx)} sampled molecules")


def run_full_train(master, molecules, fps, row_of, hyperparameters, targets) -> None:
    """The paper's own protocol: one fit per target on the whole training set.

    The control that says how much of the gap between the published numbers and
    this study's fold means is the folds, and how much is everything else.
    Written to results/sensitivity/, not predictions/, because it has no folds
    and is not an arm.
    """
    from sklearn.metrics import root_mean_squared_error

    rows = []
    for target in targets:
        part = master[master[cfg.TARGET_COL] == target]
        train = part[part[cfg.SET_COL] == "train"]
        test = part[part[cfg.SET_COL] == "test"]
        model = SVR(**hyperparameters[target])
        model.fit(fps[[row_of[n] for n in train[cfg.ID_COL]]], train[cfg.Y_COL].to_numpy())
        pred = model.predict(fps[[row_of[n] for n in test[cfg.ID_COL]]])

        y_true = test[cfg.Y_COL].to_numpy()
        is_cliff = test[cfg.CLIFF_COL].to_numpy().astype(bool)
        rows.append({
            cfg.TARGET_COL: target,
            "method": f"{cfg.SVM_METHOD}_full",
            "n_train": len(train),
            "n_test": len(test),
            "rmse": root_mean_squared_error(y_true, pred),
            "rmse_cliff": root_mean_squared_error(y_true[is_cliff], pred[is_cliff]),
            "rmse_noncliff": root_mean_squared_error(y_true[~is_cliff], pred[~is_cliff]),
        })
        print(f"{target:<17} {cfg.TARGET_LABEL[target]:<9} rmse {rows[-1]['rmse']:.4f}  "
              f"rmse_cliff {rows[-1]['rmse_cliff']:.4f}", flush=True)

    out = pd.DataFrame(rows)
    out_dir = cfg.RESULTS_DIR / "sensitivity"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "svm_full_train.csv"
    out.to_csv(path, index=False)
    print(f"\nwrote {path.relative_to(cfg.PROJECT_DIR)} ({len(out)} targets)")
    print(f"mean over targets: rmse {out['rmse'].mean():.4f}, "
          f"rmse_cliff {out['rmse_cliff'].mean():.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--full-train", action="store_true",
                        help="fit once per target on the whole training set -- the control "
                             "that isolates the fold protocol from everything else")
    parser.add_argument("--target", nargs="+", default=cfg.TARGETS, choices=cfg.TARGETS)
    parser.add_argument("--repeat", nargs="+", type=int, default=cfg.REPEATS, choices=cfg.REPEATS)
    parser.add_argument("--fold", nargs="+", type=int, default=cfg.FOLDS, choices=cfg.FOLDS)
    parser.add_argument("--force", action="store_true", help="refit folds that have predictions")
    parser.add_argument("--skip-fp-check", action="store_true",
                        help="skip the bit-for-bit check against upstream's own ECFP call")
    args = parser.parse_args()

    cfg.ensure_dirs()
    master = arm_kit.load_master()
    folds = arm_kit.load_folds()
    molecules = arm_kit.load_molecules()
    hyperparameters = read_hyperparameters()
    fps = ecfp_bits(molecules)
    if not args.skip_fp_check:
        check_against_upstream(molecules, fps)
    row_of = arm_kit.molecule_rows(molecules)

    if args.full_train:
        run_full_train(master, molecules, fps, row_of, hyperparameters, args.target)
        return

    for target in args.target:
        start = time.time()
        params = hyperparameters[target]
        for repeat in args.repeat:
            for fold in args.fold:
                if cfg.pred_csv(cfg.SVM_METHOD, target, repeat, fold).exists() and not args.force:
                    continue
                fit, _val, test = arm_kit.fold_rows(master, folds, target, repeat, fold)
                X_fit = fps[[row_of[n] for n in fit[cfg.ID_COL]]]
                X_test = fps[[row_of[n] for n in test[cfg.ID_COL]]]
                # SVR is deterministic for a fixed kernel and fixed data, so no
                # seed enters here; the fold seed is in the fold, not the model.
                model = SVR(**params)
                model.fit(X_fit, fit[cfg.Y_COL].to_numpy())
                arm_kit.write_predictions(
                    cfg.SVM_METHOD, target, repeat, fold, test, model.predict(X_test)
                )
        n = len(list((cfg.PRED_DIR / cfg.SVM_METHOD).glob(f"{target}_r*_f*.csv")))
        print(f"{target:<17} {cfg.TARGET_LABEL[target]:<9} {n:>2}/{cfg.N_FOLD_MODELS} folds  "
              f"C={params['C']} gamma={params['gamma']} eps={params['epsilon']}  "
              f"({time.time() - start:.1f}s)", flush=True)

    print(f"\n{cfg.SVM_METHOD}: {arm_kit.coverage(cfg.SVM_METHOD)} fold predictions on disk")


if __name__ == "__main__":
    main()
