#!/usr/bin/env python
"""Step 0: read the 30 curated data sets and lay them out in one table.

MoleculeACE ships one CSV per target, each with the curated SMILES, the measured
potency, a `cliff_mol` flag and the paper's own `split` column. Nothing here is
re-curated and nothing is re-split.

Which curation
--------------
Two of them ship in the same repository. `benchmark_data/old/` reproduces the
paper's Table 1 exactly -- all 30 molecule counts and all 30 cliff counts --
and is what the published results table was computed on. `benchmark_data/` is
a later curation whose own metadata table still carries the old counts; this
step measures what it changed and writes it to upstream/curation_drift.csv.

The paper's version is the one used, because the published arms are imported
and RMSE_cliff is only the same quantity in both if the cliff labels, the
molecules and the train/test boundary are the same. The reproduction of Table 1
is asserted here, not assumed: if a count moves, this step fails.

What it writes
--------------
    data/master.csv      one row per (target, molecule): target, Name, SMILES,
                         y, ds, cliff -- the source of truth for every arm
    data/molecules.csv   the unique molecules, one row each, in the order every
                         cached featurisation uses (fingerprints, Monroe
                         embeddings, conformers)
    upstream/            the published results table, Table 1, and the drift

A molecule measured on two targets gets one `Name` and appears once per target,
with that target's own label, split and cliff flag. Every arm here is
single-task, so those rows never meet inside a model; sharing the id is what
lets a conformer or an embedding be computed once per molecule rather than once
per (target, molecule).

    python 00_prepare_data.py
"""

import shutil

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

import config as cfg

RDLogger.DisableLog("rdApp.*")


def read_curation(root, label: str) -> pd.DataFrame:
    """Every target's CSV from one curation, concatenated, columns renamed."""
    if not root.is_dir():
        raise SystemExit(
            f"{root} not found -- set MOLECULEACE_HOME to the MoleculeACE "
            f"checkout (currently {cfg.MOLECULEACE_HOME})"
        )

    frames = []
    for target in cfg.TARGETS:
        path = root / f"{target}.csv"
        if not path.exists():
            raise SystemExit(f"{path} not found")
        raw = pd.read_csv(path)
        missing = [c for c in (cfg.UP_SMILES_COL, cfg.UP_Y_COL, cfg.UP_CLIFF_COL,
                               cfg.UP_SPLIT_COL) if c not in raw.columns]
        if missing:
            raise SystemExit(f"{path.name} has no column {missing}")
        frames.append(
            pd.DataFrame(
                {
                    cfg.TARGET_COL: target,
                    "smiles_upstream": raw[cfg.UP_SMILES_COL],
                    cfg.Y_COL: raw[cfg.UP_Y_COL].astype(float) + cfg.UP_Y_SHIFT,
                    cfg.CLIFF_COL: raw[cfg.UP_CLIFF_COL].astype(int),
                    cfg.SET_COL: raw[cfg.UP_SPLIT_COL].str.lower(),
                }
            )
        )

    df = pd.concat(frames, ignore_index=True)
    bad_split = set(df[cfg.SET_COL]) - {"train", "test"}
    if bad_split:
        raise SystemExit(f"{label}: unexpected values in the split column: {sorted(bad_split)}")
    print(f"{label}: {len(cfg.TARGETS)} data sets, {len(df):,} (target, molecule) rows, "
          f"potency {df[cfg.Y_COL].min():.2f} to {df[cfg.Y_COL].max():.2f} "
          f"(upstream's y + {cfg.UP_Y_SHIFT:g})")
    return df


def check_table_one(df: pd.DataFrame) -> None:
    """Assert this curation is the one the paper described.

    The shipped metadata table *is* the paper's Table 1 -- molecule count, cliff
    count and test-set count per target. If the data being read does not
    reproduce it, the published arms about to be imported describe different
    molecules than the ones being fitted, and no comparison between them means
    anything. So this is an assertion, not a report.
    """
    meta = pd.read_csv(cfg.UPSTREAM_METADATA).set_index("Dataset")
    counts = (
        df.assign(is_test=df[cfg.SET_COL].eq("test"))
        .groupby(cfg.TARGET_COL)
        .agg(n=(cfg.Y_COL, "size"), n_cliff=(cfg.CLIFF_COL, "sum"), n_test=("is_test", "sum"))
    )
    joined = counts.join(meta[["Compounds", "Cliff compounds", "Test compounds"]])
    bad = joined[
        (joined["n"] != joined["Compounds"])
        | (joined["n_cliff"] != joined["Cliff compounds"])
        | (joined["n_test"] != joined["Test compounds"])
    ]
    if not bad.empty:
        raise SystemExit(
            f"{len(bad)} targets do not reproduce the paper's Table 1:\n{bad.to_string()}"
        )
    print(f"reproduces the paper's Table 1 on all {len(joined)} targets: molecule "
          "count, cliff count and test-set size")


def measure_drift(paper: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    """What the later curation changed, per target.

    Reported, not acted on. It is the reason this study reads `old/`, and the
    reason anyone re-running MoleculeACE's own code today will not reproduce
    the paper's RMSE_cliff values.
    """
    rows = []
    for target in cfg.TARGETS:
        a = paper[paper[cfg.TARGET_COL] == target].set_index("smiles_upstream")
        b = current[current[cfg.TARGET_COL] == target].set_index("smiles_upstream")
        if not a.index.is_unique or not b.index.is_unique:
            raise SystemExit(f"{target}: duplicate SMILES within a curation")
        shared = a.index.intersection(b.index)
        rows.append(
            {
                "target": target,
                "n_paper": len(a),
                "n_current": len(b),
                "only_paper": len(a.index.difference(b.index)),
                "only_current": len(b.index.difference(a.index)),
                "cliff_added": int((b.loc[shared, cfg.CLIFF_COL].eq(1)
                                    & a.loc[shared, cfg.CLIFF_COL].eq(0)).sum()),
                "cliff_removed": int((b.loc[shared, cfg.CLIFF_COL].eq(0)
                                      & a.loc[shared, cfg.CLIFF_COL].eq(1)).sum()),
                "split_moved": int((a.loc[shared, cfg.SET_COL]
                                    != b.loc[shared, cfg.SET_COL]).sum()),
                "y_changed": int((~np.isclose(a.loc[shared, cfg.Y_COL],
                                              b.loc[shared, cfg.Y_COL], atol=1e-9)).sum()),
            }
        )
    drift = pd.DataFrame(rows).set_index("target")
    drift.to_csv(cfg.CURATION_DRIFT_CSV)

    totals = drift.sum()
    print(
        "\nthe later curation, against the paper's:"
        f"\n  {totals['split_moved']:,} molecules change side of the train/test split"
        f"\n  {totals['cliff_added']:,} molecules become activity cliffs, "
        f"{totals['cliff_removed']:,} stop being one"
        f"\n  {totals['y_changed']:,} potency values change"
        f"\n  {totals['only_current']:,} molecules added, {totals['only_paper']:,} removed"
        f"\n  cliff labels differ on "
        f"{int((drift[['cliff_added', 'cliff_removed']].sum(axis=1) > 0).sum())} of "
        f"{len(drift)} targets"
        f"\nwrote {cfg.CURATION_DRIFT_CSV.relative_to(cfg.PROJECT_DIR)}"
    )
    return drift


def canonicalise(df: pd.DataFrame) -> pd.DataFrame:
    """RDKit canonical SMILES for every row, as the molecule's identity.

    Upstream's strings are already curated and most are already canonical;
    canonicalising anyway is what makes a molecule shared between two targets
    resolve to one id, and so to one conformer set and one embedding.
    """
    unique_raw = pd.unique(df["smiles_upstream"])
    canonical = {}
    for smi in unique_raw:
        mol = Chem.MolFromSmiles(smi)
        canonical[smi] = None if mol is None else Chem.MolToSmiles(mol)

    unparseable = sorted(s for s, c in canonical.items() if c is None)
    if unparseable:
        raise SystemExit(
            f"{len(unparseable)} SMILES RDKit cannot parse, e.g. {unparseable[:5]} -- "
            "every arm must be able to featurise every molecule"
        )

    df = df.assign(**{cfg.SMILES_COL: df["smiles_upstream"].map(canonical)})
    changed = int((df[cfg.SMILES_COL] != df["smiles_upstream"]).sum())
    print(f"{len(unique_raw):,} unique upstream strings -> "
          f"{df[cfg.SMILES_COL].nunique():,} unique molecules "
          f"({changed:,} rows rewritten by canonicalisation)")
    return df


def check_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """A target must not measure the same molecule twice.

    Two upstream strings inside one target can canonicalise to one molecule even
    though upstream saw them as distinct rows. That would give a molecule two
    labels, and -- if the two rows fell on opposite sides of the split -- put
    the same structure in train and test. Nothing silently averages here: if it
    happens, it is named and the run stops.
    """
    dupes = df[df.duplicated([cfg.TARGET_COL, cfg.SMILES_COL], keep=False)]
    if not dupes.empty:
        n = dupes[[cfg.TARGET_COL, cfg.SMILES_COL]].drop_duplicates().shape[0]
        shown = dupes.sort_values([cfg.TARGET_COL, cfg.SMILES_COL]).head(20)
        raise SystemExit(
            f"{n} molecules appear twice within one target after canonicalisation:\n"
            f"{shown.to_string(index=False)}"
        )
    print("no molecule is measured twice within a target")
    return df


def assign_ids(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A stable `Name` per unique molecule, and the molecule table.

    Ordered by canonical SMILES rather than by first appearance, so the ids --
    and so the row order of every cached featurisation -- do not move if a
    target is added, removed or reordered.
    """
    unique = sorted(pd.unique(df[cfg.SMILES_COL]))
    width = len(str(len(unique)))
    names = {smi: f"m{i:0{width}d}" for i, smi in enumerate(unique, start=1)}

    df = df.assign(**{cfg.ID_COL: df[cfg.SMILES_COL].map(names)})
    molecules = pd.DataFrame({cfg.ID_COL: [names[s] for s in unique], cfg.SMILES_COL: unique})

    per_mol = df.groupby(cfg.ID_COL)[cfg.TARGET_COL].nunique()
    print(f"{len(molecules):,} unique molecules, {int((per_mol > 1).sum()):,} measured on "
          f"more than one target (up to {per_mol.max()})")
    return df, molecules


def report_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Per-target counts, for the report's data table."""
    rows = []
    for target, g in df.groupby(cfg.TARGET_COL, sort=False):
        test = g[g[cfg.SET_COL] == "test"]
        rows.append(
            {
                "target": target,
                "abbrev": cfg.TARGET_LABEL[target],
                "class": cfg.TARGET_CLASS[target],
                "n": len(g),
                "n_train": int((g[cfg.SET_COL] == "train").sum()),
                "n_test": len(test),
                "n_cliff": int(g[cfg.CLIFF_COL].sum()),
                "pct_cliff": round(100 * g[cfg.CLIFF_COL].mean()),
                "n_test_cliff": int(test[cfg.CLIFF_COL].sum()),
                "pct_test_cliff": round(100 * test[cfg.CLIFF_COL].mean()),
                "y_min": round(g[cfg.Y_COL].min(), 2),
                "y_max": round(g[cfg.Y_COL].max(), 2),
            }
        )
    summary = pd.DataFrame(rows).set_index("target").loc[cfg.TARGETS]

    print(f"\n{len(summary)} targets, {summary['n'].sum():,} measurements, "
          f"{summary['n_test'].sum():,} test, {summary['n_cliff'].sum():,} cliff molecules "
          f"({100 * summary['n_cliff'].sum() / summary['n'].sum():.0f}%)")
    print(summary.to_string())

    # A target whose test set had no cliff molecules could not be scored on the
    # paper's headline metric at all; the smallest cliff test set sets the floor
    # on how much an RMSE_cliff difference can be trusted per target.
    smallest = summary["n_test_cliff"].idxmin()
    if summary.loc[smallest, "n_test_cliff"] == 0:
        raise SystemExit(f"{smallest} has no cliff molecule in the test set")
    print(f"\nsmallest cliff test set: {cfg.TARGET_LABEL[smallest]} ({smallest}), "
          f"{summary.loc[smallest, 'n_test_cliff']} molecules")
    return summary


def copy_upstream() -> None:
    """The published results table and Table 1, copied verbatim."""
    cfg.UPSTREAM_DIR.mkdir(parents=True, exist_ok=True)
    for src, dst in (
        (cfg.MOLECULEACE_DATA / "results" / "MoleculeACE_results.csv", cfg.UPSTREAM_RESULTS),
        (cfg.CURRENT_DATA / "metadata" / "datasets.csv", cfg.UPSTREAM_METADATA),
    ):
        if not src.exists():
            raise SystemExit(f"{src} not found")
        shutil.copyfile(src, dst)
        print(f"copied {src.name} -> {dst.relative_to(cfg.PROJECT_DIR)}")


def main() -> None:
    cfg.ensure_dirs()
    copy_upstream()

    paper = read_curation(cfg.BENCHMARK_DATA, "the paper's curation (benchmark_data/old)")
    check_table_one(paper)
    current = read_curation(cfg.CURRENT_DATA, "the later curation (benchmark_data)")
    measure_drift(paper, current)

    df = canonicalise(paper)
    df = check_duplicates(df)
    df, molecules = assign_ids(df)

    master = (
        df[[cfg.TARGET_COL, cfg.ID_COL, cfg.SMILES_COL, cfg.Y_COL, cfg.SET_COL,
            cfg.CLIFF_COL, "smiles_upstream"]]
        .sort_values([cfg.TARGET_COL, cfg.ID_COL])
        .reset_index(drop=True)
    )
    master.to_csv(cfg.MASTER_CSV, index=False)
    molecules.to_csv(cfg.MOLECULES_CSV, index=False)
    print(f"\nwrote {cfg.MASTER_CSV.relative_to(cfg.PROJECT_DIR)} ({len(master):,} rows) "
          f"and {cfg.MOLECULES_CSV.relative_to(cfg.PROJECT_DIR)} ({len(molecules):,} rows)")

    summary = report_targets(master)
    summary.to_csv(cfg.TABLE_DIR / "datasets.csv")
    print(f"wrote {(cfg.TABLE_DIR / 'datasets.csv').relative_to(cfg.PROJECT_DIR)}")


if __name__ == "__main__":
    main()
