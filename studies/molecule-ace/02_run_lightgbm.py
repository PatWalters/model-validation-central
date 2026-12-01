#!/usr/bin/env python
"""Step 2: the LightGBM baseline -- 30 targets x 25 folds = 750 single-task models.

Morgan count fingerprints, radius 2, 2048 bits, computed once for all 35,632
unique molecules and cached in molecules.csv row order. This is the same arm,
with the same featurisation and the same untuned LightGBM, that every other
study in this repository carries as its floor, so a reader can tell roughly
where these 30 potency data sets sit relative to the ADME ones.

The held-out fifth is unused: LightGBM needs no early-stopping set. What
matters for the comparison is that the *fit* molecules are identical to the
other arms', which `arm_kit.fold_rows` guarantees.

    python 02_run_lightgbm.py
    python 02_run_lightgbm.py --target CHEMBL2034_Ki --repeat 0 --fold 0   # smoke test
    python 02_run_lightgbm.py --force                                      # refit everything
"""

import argparse
import time

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

import arm_kit
import config as cfg

RDLogger.DisableLog("rdApp.*")


def morgan_counts(molecules: pd.DataFrame, force: bool = False) -> np.ndarray:
    """Morgan count fingerprints for every unique molecule, cached to disk."""
    if cfg.MORGAN_COUNTS_NPY.exists() and not force:
        fps = np.load(cfg.MORGAN_COUNTS_NPY)
        if len(fps) == len(molecules):
            print(f"loaded cached fingerprints {fps.shape} from {cfg.MORGAN_COUNTS_NPY.name}")
            return fps
        print("cached fingerprints do not match molecules.csv, recomputing")

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=cfg.FP_RADIUS, fpSize=cfg.FP_SIZE)
    start = time.time()
    fps = np.array(
        [gen.GetCountFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in molecules[cfg.SMILES_COL]],
        dtype=np.float32,
    )
    np.save(cfg.MORGAN_COUNTS_NPY, fps)
    print(f"computed fingerprints {fps.shape} in {time.time() - start:.1f}s "
          f"-> {cfg.MORGAN_COUNTS_NPY.name}")
    return fps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", nargs="+", default=cfg.TARGETS, choices=cfg.TARGETS)
    parser.add_argument("--repeat", nargs="+", type=int, default=cfg.REPEATS, choices=cfg.REPEATS)
    parser.add_argument("--fold", nargs="+", type=int, default=cfg.FOLDS, choices=cfg.FOLDS)
    parser.add_argument("--force", action="store_true", help="refit folds that have predictions")
    args = parser.parse_args()

    cfg.ensure_dirs()
    master = arm_kit.load_master()
    folds = arm_kit.load_folds()
    molecules = arm_kit.load_molecules()
    fps = morgan_counts(molecules)
    row_of = arm_kit.molecule_rows(molecules)

    for target in args.target:
        start = time.time()
        for repeat in args.repeat:
            for fold in args.fold:
                if cfg.pred_csv(cfg.LGBM_METHOD, target, repeat, fold).exists() and not args.force:
                    continue
                fit, _val, test = arm_kit.fold_rows(master, folds, target, repeat, fold)
                X_fit = fps[[row_of[n] for n in fit[cfg.ID_COL]]]
                X_test = fps[[row_of[n] for n in test[cfg.ID_COL]]]
                model = LGBMRegressor(n_jobs=-1, verbose=-1, random_state=cfg.fold_seed(repeat, fold))
                model.fit(X_fit, fit[cfg.Y_COL].to_numpy())
                arm_kit.write_predictions(
                    cfg.LGBM_METHOD, target, repeat, fold, test, model.predict(X_test)
                )
        n = len(list((cfg.PRED_DIR / cfg.LGBM_METHOD).glob(f"{target}_r*_f*.csv")))
        print(f"{target:<17} {cfg.TARGET_LABEL[target]:<9} {n:>2}/{cfg.N_FOLD_MODELS} folds  "
              f"({time.time() - start:.1f}s)", flush=True)

    print(f"\n{cfg.LGBM_METHOD}: {arm_kit.coverage(cfg.LGBM_METHOD)} fold predictions on disk")


if __name__ == "__main__":
    main()
