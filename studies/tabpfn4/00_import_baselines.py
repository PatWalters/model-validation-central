#!/usr/bin/env python
"""Step 0: bring the inputs and the imported arms over from the earlier studies.

This comparison adds one arm, TabPFN 4, to arms that already exist. Re-running
those would answer a different question -- two runs differ by their seeds even
when nothing else does -- so their per-fold predictions are copied rather than
recomputed, together with the molecule table, the Monroe embeddings and the fold
assignments that define what "the same fold" means.

What is copied, per data set:

  data/<ds>/master.csv               the cleaned molecules, in the row order the
                                     embedding cache is indexed by
  data/<ds>/monroe_embeddings.npz    the frozen 720-d Monroe encoder output, from
                                     whichever study still has the cache on disk
  folds/<ds>/fold_assignments.csv    which of the 5 folds each training molecule
                                     is held out in, for each of the 5 repeats
  predictions/<ds>/<method>/*.csv    the tidy per-fold predictions of lgbm,
                                     chemprop_st, chemprop, chemeleon, monroe,
                                     monroe35, monroe_tabicl and bio_ft
  data/<ds>/imported_fold_metrics.csv  the per-fold metrics of the arms that
                                     arrive at that level rather than as
                                     predictions, currently molpair_global

Three source studies, because no single one carries every arm: the Monroe arms,
the floor and the ChemProp arms come from `expansion-ml-comparison`, where they
were fitted; Atom-JEPA-Bio's fine-tuned arm from `atom-jepa-bio`; and
CheMeleon-read-in-context from `molpair`, where it is that paper's own global
baseline. The last one is the only arm not copied as predictions: that study
treats its prediction files as regenerable and does not track them, so what is
copied is its tracked per-fold metrics. Every figure and test here reads
fold-level numbers, so the arm is complete at that level, and
02_collect_metrics.py checks each imported fold against the folds computed
here before using it.

`--inputs-only` copies just the molecule table, the embeddings and the folds,
which is all 01_run_tabpfn4.py needs. That is the form to run on the machine
with the API key; the imported arms are only wanted where the report is built.

The copies are verified rather than trusted: every arm has to have the full set
of files for the data set, or the import fails and says which are missing.

    python 00_import_baselines.py --inputs-only       # enough to run the API arm
    python 00_import_baselines.py                     # everything the report needs
    ADME_DATASET=biogen python 00_import_baselines.py
"""

import argparse
import shutil

import pandas as pd

import config as cfg


def source_for(method: str):
    return cfg.BIO_SOURCE_REPO if cfg.BASELINE_SOURCE[method] == "bio" else cfg.SOURCE_REPO


def copy_file(src, dst, force: bool) -> None:
    if dst.exists() and not force:
        print(f"  {dst.relative_to(cfg.PROJECT_DIR)} already here")
        return
    if not src.exists():
        raise SystemExit(f"{src} not found -- is ADME_SOURCE_REPO right?")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    print(f"  {dst.relative_to(cfg.PROJECT_DIR)} <- {src}")


def import_metrics(force: bool) -> None:
    """Copy the per-fold metrics of the arms that have no prediction files here.

    Written as one CSV per data set so 02_collect_metrics.py has a single place
    to look, and so a missing arm is visible as a missing file rather than as a
    quietly shorter table.
    """
    if not cfg.METRICS_ONLY:
        return
    dst = cfg.IMPORTED_METRICS_CSV
    if dst.exists() and not force:
        print(f"  {dst.relative_to(cfg.PROJECT_DIR)} already here")
        return
    frames = []
    for method, study in cfg.METRICS_ONLY.items():
        src = cfg.METRICS_ONLY_SOURCE[study] / "results" / cfg.DATASET / "fold_metrics.csv"
        if not src.exists():
            raise SystemExit(f"{src} not found -- is the {study} study checked out?")
        rows = pd.read_csv(src)
        rows = rows[rows["method"] == method].copy()
        if rows.empty:
            raise SystemExit(f"{method} is not in {src}")
        expected = cfg.N_REPEATS * cfg.N_SPLITS
        counts = rows.groupby("endpoint").size()
        missing = [e for e in cfg.TARGET_COLS if counts.get(e, 0) != expected]
        if missing:
            raise SystemExit(
                f"{method}: {', '.join(missing)} do not have {expected} folds in {src}"
            )
        rows = rows[rows["endpoint"].isin(cfg.TARGET_COLS)]
        frames.append(rows)
        print(f"  {method:<15} {len(rows)} folds <- {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(dst, index=False)


def expected_files(method: str) -> list[str]:
    """The prediction file names one baseline arm should have for this data set.

    Single-task arms fit one model per endpoint, multitask arms one per assay
    family, so the two have different file names for the same 25 folds.
    """
    units = cfg.TARGET_COLS if cfg.BASELINE_IS_SINGLE_TASK[method] else cfg.GROUPS
    return [
        f"{unit}_r{repeat}_f{fold}.csv"
        for unit in units
        for repeat in cfg.REPEATS
        for fold in cfg.FOLDS
    ]


def import_predictions(force: bool) -> None:
    for method in cfg.BASELINE_METHODS:
        src_dir = source_for(method) / "predictions" / cfg.DATASET / method
        dst_dir = cfg.PRED_DIR / method
        wanted = expected_files(method)
        missing = [name for name in wanted if not (src_dir / name).exists()]
        if missing:
            raise SystemExit(
                f"{method}: {len(missing)} of {len(wanted)} prediction files missing "
                f"from {src_dir}, first is {missing[0]}"
            )
        dst_dir.mkdir(parents=True, exist_ok=True)
        copied = 0
        for name in wanted:
            dst = dst_dir / name
            if dst.exists() and not force:
                continue
            shutil.copyfile(src_dir / name, dst)
            copied += 1
        print(f"  {method:<13} {len(wanted)} folds"
              + (f", {copied} copied" if copied else ", all already here"))


def check_alignment() -> None:
    """Every imported arm must be scored on the molecules this study scores."""
    df = pd.read_csv(cfg.MASTER_CSV)
    names = set(df[cfg.ID_COL].astype(str))
    folds = pd.read_csv(cfg.FOLD_CSV)
    unknown = set(folds[cfg.ID_COL].astype(str)) - names
    if unknown:
        raise SystemExit(
            f"{len(unknown)} molecules in the fold assignments are not in "
            f"{cfg.MASTER_CSV.name}, so the folds and the table disagree"
        )
    print(f"\n{len(df)} molecules, {len(folds)} fold assignments, "
          f"{folds['repeat'].nunique()} repeats -- aligned")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs-only", action="store_true",
                        help="copy the molecule table, embeddings and folds, and stop")
    parser.add_argument("--force", action="store_true",
                        help="overwrite files that are already here")
    args = parser.parse_args()

    cfg.ensure_dirs()
    print(f"importing the {cfg.ACTIVE.label} set from {cfg.SOURCE_REPO}")

    copy_file(cfg.SOURCE_REPO / "data" / cfg.DATASET / "master.csv",
              cfg.MASTER_CSV, args.force)
    copy_file(cfg.EMBED_SOURCE_REPO / "data" / cfg.DATASET / "monroe_embeddings.npz",
              cfg.MONROE_NPZ, args.force)
    copy_file(cfg.SOURCE_REPO / "folds" / cfg.DATASET / "fold_assignments.csv",
              cfg.FOLD_CSV, args.force)
    if args.inputs_only:
        check_alignment()
        return

    print(f"\nimported predictions (bio_ft from {cfg.BIO_SOURCE_REPO}):")
    import_predictions(args.force)
    if cfg.METRICS_ONLY:
        print("\nimported fold metrics, for the arms with no predictions here:")
        import_metrics(args.force)
    check_alignment()


if __name__ == "__main__":
    main()
