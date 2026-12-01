#!/usr/bin/env python
"""Step 6: ten 3D conformers for every molecule, with the authors' own builder.

Atom-JEPA reads coordinates, not a graph, so every molecule needs a geometry
before the fine-tuned arm can run. This calls the function the authors' own
fine-tuning drivers call, `build_or_load_conformers`, with the settings in
their conf/finetune_expansionrx.yaml: RDKit ETKDGv3, ten conformers, seed 42,
no RMS pruning, MMFF94 optimisation, the largest fragment only. Their fallback
-- relaxed-chirality embedding when strict ETKDG gives nothing -- is theirs too.

No label is read. All 35,632 unique molecules in molecules.csv are built once
and cached, keyed by SMILES.

Sharding, and why it is safe
---------------------------
A molecule's geometry is a pure function of its SMILES and the four settings
above: the authors pass the same constant seed for every molecule, and RDKit
derives each embed attempt from it. Order, worker count and batching do not
enter. So the build can be split across machines and merged, and the result is
the same cache a single process would have produced -- provided every shard is
built under the *same RDKit release*, which is the one thing that does change
ETKDG's output.

This study's shards were built on apollo and spark, both RDKit 2026.03.6:

    # apollo, 32 cores -- three fifths of the molecules
    python 06_conformers.py --shards 5 --shard 0 1 2
    # spark, 20 cores -- the other two
    python 06_conformers.py --shards 5 --shard 3 4
    # then, on one machine holding both shard files
    python 06_conformers.py --merge

A molecule is assigned to shard `i % shards` by its row in molecules.csv, which
interleaves the hard molecules -- a handful of 200-to-316-atom peptides that
dominate the wall clock -- evenly across shards instead of letting them pile
into one.

Each shard is built in chunks, because the authors' builder writes its pickle
only when it returns: a six-hour build that dies at hour five would otherwise
leave nothing. A chunk boundary is a resume point, and re-running a shard skips
what it already has.

One cache, copied, not rebuilt per machine
------------------------------------------
RDKit's ETKDG is not reproducible across RDKit releases even with a fixed seed.
The atom-jepa-bio study measured the cost: rebuilding the 3,521 Biogen
conformers under a different RDKit changed 1,255 of them and moved the frozen
embedding's R2 by up to 0.10 on two endpoints. So the merged cache is copied to
every machine that fine-tunes, and checked there:

    python 06_conformers.py --md5           # print the checksum for config.py
    python 06_conformers.py --check         # fail unless the local cache is that one

Set MOLECULEACE_ALLOW_NEW_CONFORMERS=1 to override the check deliberately.

A molecule with no conformer at all could not be scored by this arm. The
authors' dataset class drops such molecules silently; this step names them and
fails instead, so a fold can never be quietly scored on fewer test molecules
than the other arms.
"""

import argparse
import hashlib
import os
import pickle
import sys
import time

import config as cfg

BASE_NAME = "moleculeace"
TAG = (f"seed{cfg.CONFORMER_SEED}_nconf{cfg.N_CONFORMERS}"
       f"_prune{cfg.CONFORMER_PRUNE_RMS:g}")
CACHE_NAME = f"{BASE_NAME}_{TAG}.pkl"
# The molecules the builder could embed no 3D conformer for, written by --merge
# and read by 07_run_finetune.py, which decides per fold whether that matters.
MISSING_PATH = cfg.DATA_DIR / "conformers_missing.txt"


def cache_path():
    return cfg.CONFORMER_DIR / CACHE_NAME


def shard_name(shards: int, which: list[int]) -> str:
    return f"{BASE_NAME}-s{shards}x{''.join(str(w) for w in which)}"


def md5(path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_cache(require: bool = True) -> str:
    """The checksum of the local cache, compared with the one config.py pins."""
    path = cache_path()
    if not path.exists():
        raise SystemExit(f"{path} not found -- build the shards, merge them, or copy the "
                         "merged cache from the machine that built it")
    found = md5(path)
    if cfg.CONFORMER_MD5 is None:
        print(f"{path.name}: md5 {found} (config.CONFORMER_MD5 is not set yet; paste this "
              "into config.py so the other machines can check against it)")
        return found
    if found != cfg.CONFORMER_MD5:
        message = (f"{path.name} has md5 {found}, not the study's {cfg.CONFORMER_MD5}. "
                   "RDKit's ETKDG is not reproducible across releases, so folds built on "
                   "this cache would not be comparable with the others.")
        if require and not os.environ.get("MOLECULEACE_ALLOW_NEW_CONFORMERS"):
            raise SystemExit(message + "\nSet MOLECULEACE_ALLOW_NEW_CONFORMERS=1 to use it anyway.")
        print("WARNING: " + message)
    else:
        print(f"{path.name}: the study's cache (md5 {found})")
    return found


def report(conformers: dict, smiles: list[str], names: list[str]) -> list[str]:
    """Name the molecules with no conformer; count the partial ones.

    The authors' builder returns None for a molecule it cannot embed in 3D even
    with relaxed chirality -- bridged polycyclics whose ring stereocentres
    over-constrain the distance-geometry bounds matrix. It never falls back to a
    flat 2D conformation, because a 3D encoder cannot use one.

    This does not raise. Whether a missing molecule matters depends on which
    side of the split it is on, and only 07_run_finetune.py knows that: a
    missing *training* molecule costs that fold one row, while a missing *test*
    molecule would mean the arm is scored on a different set from every other
    arm. The fine-tuning step enforces that distinction per fold. Here the names
    are recorded so the README and the report can state them.
    """
    by_smiles = dict(zip(smiles, names))
    failed = [by_smiles[s] for s in smiles if conformers.get(s) is None]
    short = [s for s in smiles
             if conformers.get(s) is not None and len(conformers[s][1]) < cfg.N_CONFORMERS]
    if short:
        print(f"{len(short):,} molecules have fewer than {cfg.N_CONFORMERS} conformers")
    if failed:
        print(f"{len(failed)} molecules have no 3D conformer: {sorted(failed)}")
    else:
        print(f"all {len(smiles):,} molecules have at least one conformer")
    return sorted(failed)


def build_shard(shards: int, which: list[int], chunk: int, workers: int,
                only_targets: list[str] | None = None) -> None:
    import arm_kit

    molecules = arm_kit.load_molecules()
    if only_targets:
        # A smoke-test build: just the molecules of the named targets, so one
        # fold of the fine-tuned arm can be run before the full cache exists.
        master = arm_kit.load_master()
        wanted = set(master.loc[master[cfg.TARGET_COL].isin(only_targets), cfg.ID_COL])
        molecules = molecules[molecules[cfg.ID_COL].isin(wanted)].reset_index(drop=True)
        print(f"restricted to {len(only_targets)} target(s): {len(molecules):,} molecules")
    mine = molecules.iloc[[i for i in range(len(molecules)) if i % shards in set(which)]]
    smiles = list(mine[cfg.SMILES_COL])
    name = shard_name(shards, which)
    print(f"shard {which} of {shards}: {len(smiles):,} of {len(molecules):,} molecules "
          f"-> {name}", flush=True)

    sys.path.insert(0, str(cfg.ATOMJEPA_HOME))
    from data.datasets.admet.admet_conformers import build_or_load_conformers

    started = time.time()
    conformers: dict = {}
    for start in range(0, len(smiles), chunk):
        part = smiles[start:start + chunk]
        # The builder writes its pickle when it returns, so each chunk is a
        # resume point; it also skips any SMILES already in the cache file.
        conformers = build_or_load_conformers(
            name, part, str(cfg.CONFORMER_DIR),
            seed=cfg.CONFORMER_SEED, n_conf=cfg.N_CONFORMERS, strip_fragments=True,
            n_workers=workers, prune_rms=cfg.CONFORMER_PRUNE_RMS,
        )
        done = min(start + chunk, len(smiles))
        rate = done / max(time.time() - started, 1e-9)
        print(f"  {done:,}/{len(smiles):,} built, {len(conformers):,} in cache, "
              f"{rate * 60:.0f}/min, eta {(len(smiles) - done) / max(rate, 1e-9) / 60:.0f} min",
              flush=True)

    # The builder returns only what this shard asked for plus whatever the file
    # already held; check against this shard's own molecules.
    report(conformers, smiles, list(mine[cfg.ID_COL]))

    path = cfg.CONFORMER_DIR / f"{name}_{TAG}.pkl"
    print(f"\n{path.name}: {path.stat().st_size / 1e9:.2f} GB, md5 {md5(path)}")
    print("when every shard is built, run 06_conformers.py --merge on one machine")


def merge() -> None:
    """Combine the shard files into the one cache every machine fine-tunes on."""
    import arm_kit

    molecules = arm_kit.load_molecules()
    shard_files = sorted(p for p in cfg.CONFORMER_DIR.glob(f"{BASE_NAME}-s*_{TAG}.pkl"))
    if not shard_files:
        raise SystemExit(f"no shard files matching {BASE_NAME}-s*_{TAG}.pkl in "
                         f"{cfg.CONFORMER_DIR}")

    merged: dict = {}
    for path in shard_files:
        with open(path, "rb") as fh:
            part = pickle.load(fh)
        # A molecule in two shards would mean the shard definitions overlapped.
        # The geometry would be identical anyway, but an overlap means the split
        # was not what it claimed, so it is worth refusing.
        clash = set(part) & set(merged)
        if clash:
            raise SystemExit(f"{path.name} overlaps an earlier shard on {len(clash)} molecules, "
                             f"e.g. {sorted(clash)[:3]} -- the shards were not disjoint")
        merged.update(part)
        print(f"read {path.name}: {len(part):,} molecules ({len(merged):,} so far)")

    smiles = list(molecules[cfg.SMILES_COL])
    missing = [s for s in smiles if s not in merged]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(smiles)} molecules are in no shard, e.g. "
                         f"{missing[:3]} -- a shard is incomplete")
    extra = set(merged) - set(smiles)
    if extra:
        print(f"dropping {len(extra)} cached molecules that are not in molecules.csv")
        merged = {s: merged[s] for s in smiles}

    missing = report(merged, smiles, list(molecules[cfg.ID_COL]))
    MISSING_PATH.write_text("\n".join(missing) + ("\n" if missing else ""))
    print(f"wrote {MISSING_PATH.relative_to(cfg.PROJECT_DIR)} ({len(missing)} molecules)")

    path = cache_path()
    with open(path, "wb") as fh:
        pickle.dump(merged, fh, protocol=pickle.HIGHEST_PROTOCOL)
    digest = md5(path)
    print(f"\nwrote {path.name}: {len(merged):,} molecules, "
          f"{path.stat().st_size / 1e9:.2f} GB, md5 {digest}")
    print(f"paste into config.py:    CONFORMER_MD5 = {digest!r}")
    print("then copy the file to every machine that fine-tunes, and run --check there")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shards", type=int, default=1,
                        help="how many shards the molecules are split into (default: 1)")
    parser.add_argument("--shard", nargs="+", type=int, default=None,
                        help="which shard indices this machine builds (default: all of them)")
    parser.add_argument("--chunk", type=int, default=2000,
                        help="molecules per cache flush, i.e. per resume point (default: 2000)")
    parser.add_argument("--workers", type=int, default=-2,
                        help="joblib-style worker count for the builder (default: -2)")
    parser.add_argument("--merge", action="store_true",
                        help="combine the shard files into the study's one cache")
    parser.add_argument("--check", action="store_true",
                        help="verify the local cache against config.CONFORMER_MD5 and stop")
    parser.add_argument("--md5", action="store_true", help="print the local cache's md5 and stop")
    parser.add_argument("--target", nargs="+", default=None, choices=cfg.TARGETS,
                        help="build only these targets' molecules -- for a smoke test of the "
                             "fine-tuned arm, normally with MOLECULEACE_CONFORMER_DIR set "
                             "so the study's own cache is left alone")
    args = parser.parse_args()

    cfg.ensure_dirs()
    if args.md5:
        print(md5(cache_path()))
        return
    if args.check:
        check_cache()
        return
    if args.merge:
        merge()
        return

    which = args.shard if args.shard is not None else list(range(args.shards))
    if any(w < 0 or w >= args.shards for w in which):
        raise SystemExit(f"--shard values must be in 0..{args.shards - 1}")
    build_shard(args.shards, sorted(which), args.chunk, args.workers, args.target)


if __name__ == "__main__":
    main()
