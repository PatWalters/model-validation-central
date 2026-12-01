#!/usr/bin/env python
"""Step 15: where each label came from, and whether that moves the cliff result.

MoleculeACE's y values are not single measurements. `fetch_chembl.py` pulls every
ChEMBL activity for a target whose `standard_type` is the wanted endpoint and
whose relation is `=`, with no filter on document or assay;
`exp_property_curation.py` then groups by curated SMILES *across documents*,
drops one Dixon's-Q outlier, averages the rest into `exp_mean [nM]`, and deletes
any molecule whose spread reaches one log unit. The document ids exist in that
raw pull and are gone from the shipped benchmark file.

That matters here because the discard threshold for disagreement *within* a
molecule (one log unit) is the same size as the difference *between* molecules
that defines an activity cliff (ten fold). If the two halves of a cliff pair
were measured in different laboratories, part of the cliff is inter-assay
variance rather than structure-activity relationship -- and every arm in this
study is scored on how well it predicts it.

This step rebuilds the provenance from a local ChEMBL and asks three questions:

  1. how many publications does each dataset draw on, and how many molecules
     carry values pooled across more than one;
  2. are cliff pairs more often cross-publication than equally similar pairs
     that are not cliffs -- the control that separates "cliffs span labs" from
     "everything in ChEMBL spans labs";
  3. does each arm's cliff penalty survive restriction to cliff pairs whose
     members share a publication.

Cliff pairs are recomputed with MoleculeACE's own definition, read off
`MoleculeACE/benchmark/cliffs.py`: similarity >= 0.9 by *any* of ECFP4 (radius 2,
1024 bits) Tanimoto, generic-Murcko-scaffold ECFP4 Tanimoto, or length-normalised
Levenshtein similarity on the SMILES string, AND a fold change in nM strictly
greater than 10, over the target's whole dataset, train and test together.

The version caveat is load bearing: the paper's data were curated from an older
ChEMBL than whatever is read here, so a molecule can be missing or carry more
records now than it did then. The coverage report is printed rather than
asserted, and every statistic is computed on matched molecules only.

    python 15_provenance.py --extract      # SQL -> data/provenance_raw.parquet
    python 15_provenance.py --pairs        # cliff pairs -> data/cliff_pairs.parquet
    python 15_provenance.py                # analysis -> results/tables/provenance.*
"""

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from Levenshtein import distance as levenshtein
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, DataStructs
from rdkit.Chem.Scaffolds.MurckoScaffold import GetScaffoldForMol, MakeScaffoldGeneric

import config as cfg

RDLogger.DisableLog("rdApp.*")

DEFAULT_DB = Path("/Users/pwalters/DATA/ChEMBL/chembl_37/chembl_37_sqlite/chembl_37.db")
RAW_PARQUET = cfg.DATA_DIR / "provenance_raw.parquet"
PAIRS_PARQUET = cfg.DATA_DIR / "cliff_pairs.parquet"

# MoleculeACE's thresholds, from benchmark/cliffs.py. `find_cliffs` applies
# `fc > potency_fold` and `similarity >= 0.9`; the similarity matrices are summed
# as numpy booleans, which is a logical OR, so one criterion firing is enough.
SIM_THRESHOLD = 0.9
FOLD_THRESHOLD = 10.0

QUERY = """
SELECT cs.canonical_smiles  AS smiles,
       d.chembl_id          AS doc,
       d.year               AS year,
       a.standard_value     AS value
FROM activities a
JOIN assays ay            ON ay.assay_id = a.assay_id
JOIN target_dictionary td ON td.tid = ay.tid
JOIN compound_structures cs ON cs.molregno = a.molregno
JOIN docs d               ON d.doc_id = a.doc_id
WHERE td.chembl_id = ?
  AND a.standard_type = ?
  AND a.standard_relation = '='
  AND a.standard_units = 'nM'
  AND a.standard_value IS NOT NULL
"""


# ----------------------------------------------------------------- extraction

def extract(db: Path) -> pd.DataFrame:
    """One row per ChEMBL activity record, canonicalised the way step 0 did."""
    if not db.exists():
        raise SystemExit(f"no ChEMBL database at {db}")
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    frames = []
    for name in cfg.TARGETS:
        target, endpoint = name.rsplit("_", 1)
        df = pd.read_sql_query(QUERY, con, params=(target, endpoint))
        df[cfg.TARGET_COL] = name
        frames.append(df)
        print(f"  {name:18s} {len(df):6,} records  {df['doc'].nunique():4} documents")
    con.close()
    raw = pd.concat(frames, ignore_index=True)

    # Canonicalise once per distinct string, as 00_prepare_data.py does, so the
    # join key is the same molecule identity the rest of the study uses.
    uniq = raw["smiles"].dropna().unique()
    print(f"\ncanonicalising {len(uniq):,} distinct ChEMBL structures")
    canon = {}
    for smi in uniq:
        mol = Chem.MolFromSmiles(smi)
        canon[smi] = None if mol is None else Chem.MolToSmiles(mol)
    raw[cfg.SMILES_COL] = raw["smiles"].map(canon)
    bad = raw[cfg.SMILES_COL].isna().sum()
    if bad:
        print(f"  {bad:,} records dropped: RDKit could not parse the structure")
    raw = raw[raw[cfg.SMILES_COL].notna()]

    cfg.DATA_DIR.mkdir(parents=True, exist_ok=True)
    raw.to_parquet(RAW_PARQUET, index=False)
    print(f"wrote {RAW_PARQUET.name}: {len(raw):,} records")
    return raw


def per_molecule(raw: pd.DataFrame) -> pd.DataFrame:
    """Collapse records to one row per (target, molecule), as upstream did."""
    g = raw.groupby([cfg.TARGET_COL, cfg.SMILES_COL])
    out = g.agg(
        n_records=("value", "size"),
        n_docs=("doc", "nunique"),
        docs=("doc", lambda s: tuple(sorted(set(s)))),
        first_year=("year", "min"),
        value_min=("value", "min"),
        value_max=("value", "max"),
    ).reset_index()
    # Spread in log units, the scale the 1-log-unit discard rule used.
    with np.errstate(divide="ignore", invalid="ignore"):
        out["log_spread"] = np.log10(out["value_max"] / out["value_min"])
    out.loc[~np.isfinite(out["log_spread"]), "log_spread"] = np.nan
    return out


# ---------------------------------------------------------------- cliff pairs

def fingerprints(smiles: list[str]):
    fps, scaffs = [], []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        fps.append(AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=1024))
        try:
            skeleton = MakeScaffoldGeneric(mol)
        except Exception:
            skeleton = GetScaffoldForMol(mol)
        scaffs.append(AllChem.GetMorganFingerprintAsBitVect(skeleton, radius=2, nBits=1024))
    return fps, scaffs


def similar_pairs(smiles: list[str], idx_i: np.ndarray,
                  idx_j: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """MoleculeACE's consensus similarity, evaluated only on the given pairs.

    Equivalent to building the three full matrices and OR-ing them, but the
    candidate list is prefiltered on fold change first, which is what makes the
    largest targets tractable: 3,658 molecules is 6.7 million pairs, of which
    only a small fraction clear ten fold.

    Returns the OR and the three criteria separately. Which criterion fired is
    worth keeping, because they are not equally trustworthy across RDKit
    releases: `MakeScaffoldGeneric` flattens a molecule to a carbon skeleton
    with single bonds, its implementation has changed since the paper, and it is
    permissive enough on its own to pair molecules whose ECFP Tanimoto is 0.52.
    Recomputing the labels here reproduces the shipped `cliff_mol` on 96.2% of
    rows, and the disagreements are almost entirely scaffold-only pairs, so the
    analysis keys off the shipped labels and uses these flags only to check that
    a conclusion does not rest on that one criterion.
    """
    fps, scaffs = fingerprints(smiles)
    n = len(idx_i)
    ecfp = np.zeros(n, dtype=bool)
    scaf = np.zeros(n, dtype=bool)
    leven = np.zeros(n, dtype=bool)
    for k, (i, j) in enumerate(zip(idx_i, idx_j)):
        ecfp[k] = DataStructs.TanimotoSimilarity(fps[i], fps[j]) >= SIM_THRESHOLD
        scaf[k] = DataStructs.TanimotoSimilarity(scaffs[i], scaffs[j]) >= SIM_THRESHOLD
        a, b = smiles[i], smiles[j]
        leven[k] = 1 - levenshtein(a, b) / max(len(a), len(b)) >= SIM_THRESHOLD
    return (ecfp | scaf | leven), np.column_stack([ecfp, scaf, leven])


def cliff_pairs(master: pd.DataFrame) -> pd.DataFrame:
    """Every cliff pair, and every similar-but-not-cliff pair, per target.

    The second group is the control: ChEMBL as a whole is pooled across
    publications, so "cliff pairs are cross-publication" means nothing unless
    equally similar non-cliff pairs are less so.
    """
    rows = []
    for target, g in master.groupby(cfg.TARGET_COL, sort=True):
        g = g.reset_index(drop=True)
        smiles = g[cfg.SMILES_COL].tolist()
        # y is pKi/pEC50; a fold change of 10 in nM is one unit here.
        y = g[cfg.Y_COL].to_numpy()
        n = len(g)
        iu, ju = np.triu_indices(n, k=1)
        gap = np.abs(y[iu] - y[ju])

        for label, mask in (("cliff", gap > 1.0), ("similar_noncliff", gap <= 1.0)):
            i, j = iu[mask], ju[mask]
            if label == "similar_noncliff" and len(i) > 400_000:
                # The control only needs to be unbiased, not exhaustive; the
                # non-cliff side of a big target runs to millions of pairs.
                sel = np.random.default_rng(cfg.RANDOM_SEED).choice(
                    len(i), 400_000, replace=False)
                i, j = i[sel], j[sel]
            keep, flags = similar_pairs(smiles, i, j)
            flags = flags[keep]
            i, j = i[keep], j[keep]
            rows.append(pd.DataFrame({
                cfg.TARGET_COL: target, "kind": label,
                "name_a": g.loc[i, cfg.ID_COL].to_numpy(),
                "name_b": g.loc[j, cfg.ID_COL].to_numpy(),
                "smiles_a": g.loc[i, cfg.SMILES_COL].to_numpy(),
                "smiles_b": g.loc[j, cfg.SMILES_COL].to_numpy(),
                "ds_a": g.loc[i, "ds"].to_numpy(), "ds_b": g.loc[j, "ds"].to_numpy(),
                "gap": np.abs(y[i] - y[j]),
                "by_ecfp": flags[:, 0], "by_scaffold": flags[:, 1],
                "by_levenshtein": flags[:, 2],
                # Shipped labels, so the analysis can key off upstream's own
                # cliff assignment rather than this reconstruction.
                "cliff_a": g.loc[i, cfg.CLIFF_COL].to_numpy(),
                "cliff_b": g.loc[j, cfg.CLIFF_COL].to_numpy(),
            }))
        got = {r["kind"].iloc[0]: len(r) for r in rows[-2:]}
        print(f"  {target:18s} {n:5,} molecules  "
              f"cliff pairs {got.get('cliff', 0):6,}  control {got.get('similar_noncliff', 0):6,}")

    pairs = pd.concat(rows, ignore_index=True)
    pairs.to_parquet(PAIRS_PARQUET, index=False)
    print(f"wrote {PAIRS_PARQUET.name}: {len(pairs):,} pairs")
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--extract", action="store_true", help="re-run the SQL pull")
    parser.add_argument("--pairs", action="store_true", help="re-run cliff pair reconstruction")
    args = parser.parse_args()

    master = pd.read_csv(cfg.MASTER_CSV)

    if args.extract or not RAW_PARQUET.exists():
        raw = extract(args.db)
    else:
        raw = pd.read_parquet(RAW_PARQUET)
        print(f"read {RAW_PARQUET.name}: {len(raw):,} records")

    mol = per_molecule(raw)
    merged = master.merge(mol, on=[cfg.TARGET_COL, cfg.SMILES_COL], how="left")
    matched = merged["n_records"].notna()
    print(f"\ncoverage: {matched.sum():,} of {len(merged):,} benchmark rows matched "
          f"to ChEMBL 37 ({matched.mean():.1%})")
    merged.to_parquet(cfg.DATA_DIR / "provenance_molecules.parquet", index=False)

    if args.pairs or not PAIRS_PARQUET.exists():
        cliff_pairs(master)
    print("\nrun the analysis cells in 16_provenance_report.py next")


if __name__ == "__main__":
    main()
