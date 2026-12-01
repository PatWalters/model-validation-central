#!/usr/bin/env python
"""Step 7: Atom-JEPA-Bio fine-tuned -- the authors' code, 30 x 25 = 750 models.

Atom-JEPA-Bio is a 39 M-parameter EquiformerV3 pre-trained by latent prediction
on 19 M Uni-Mol conformers and then continued on 1,089 PCBA bioassays. It is the
strongest arm on the ADME cards in this repository, which is why it is here:
MoleculeACE's claim is that activity cliffs defeat methods that lean on
structural similarity, and this is the method with the most pre-training behind
its notion of similarity.

Nothing is reimplemented. `train_multitask`, the dataset class, the collate
function, the encoder factory and the recipe are all the authors':

  * **Code** from their checkout at `ATOMJEPA_HOME`, commit `64d539b`.
  * **Weights**: the `bio` encoder from `atom-jepa/atom-jepa` on the Hub.
  * **Recipe**: their conf/finetune_biogen_adme.yaml -- 50 epochs, encoder
    frozen for the first 10 and ramped in over the next 10, Huber loss,
    L2-SP towards the pre-trained weights, an EMA of the weights, cosine
    schedule, a random one of ten conformers per molecule each epoch, and the
    test prediction averaged over all ten (the paper's "x10 conf"). The
    overrides in `FINETUNE_OVERRIDES` are the atom-jepa study's, and none of
    them changes what is trained.

One task per model
------------------
The ADME studies drive `train_multitask` with a whole assay family. Here each
run is given a one-element task list: these are 30 unrelated targets, the paper
fits each on its own, and a test molecule of one target is a *training* molecule
of another, so multitasking them would leak across the paper's own splits.

Two consequences of running the authors' multitask recipe on one task:

  * `mtl_loss` must be off, and the authors' code is what says so: their
    `MTLLoss.__init__` asserts `num_tasks > 1`. Kendall per-task uncertainty
    weighting has nothing to weight when there is one task, so
    `++finetune.mtl_loss=false` is in the overrides below. This is the single
    deviation from their ADME recipe, it is forced, and what replaces the
    weighting is the plain loss -- which is what one task's weighted loss would
    be up to a constant anyway.
  * `standardize` is per-task over the fit molecules, which for one task is
    simply standardising that target's labels. Left as it is.

What is ours is only the split: `arm_kit.fold_rows`, the same call every other
arm makes.

    python 07_run_finetune.py
    python 07_run_finetune.py --target CHEMBL2034_Ki --repeat 0 --fold 0        # one fold
    python 07_run_finetune.py --target CHEMBL2034_Ki --repeat 0 --fold 0 \
        --set finetune.epochs=2                                                # smoke test
    python 07_run_finetune.py --reverse

A run with any `--set` override is a test of the plumbing, not the arm, and its
predictions are written outside predictions/ so step 9 cannot sweep them up.

Splitting a sweep across machines: list "<target> <repeat> <fold>" triples in
folds/claimed_bio_ft.txt and they are skipped. The file is re-read before every
fold. `--reverse` walks from the last, so two machines started at opposite ends
meet in the middle. A fold in progress leaves a marker under diagnostics/
naming its host, and every finished fold records the host and GPU that ran it.

ATOMJEPA_NUM_WORKERS sets the data-loader worker count on one machine without
changing the recipe. spark (a GB10, aarch64) deadlocks when the loader forks
workers after cuEquivariance has started its threads, so it runs with 0.
"""

import argparse
import json
import os
import pickle
import socket
import sys
import time
from datetime import timedelta

import numpy as np
import pandas as pd

import arm_kit
import config as cfg

# The authors' own ADME recipe, with the atom-jepa study's overrides. `++` sets
# a key whether or not the yaml declares it.
BASE_CONFIG = "finetune_biogen_adme"
FINETUNE_OVERRIDES = [
    "++wandb.enabled=false",
    # The labels here are pKi / pEC50 -- already a log scale.
    "++finetune.log_transform_tasks=[]",
    "++finetune.report_scale=null",
    # Select and score on the conformer-averaged prediction ("x10 conf").
    "++finetune.conformer_eval_mode=ensemble",
    "++finetune.save_best=false",
    "++finetune.save_last=false",
    "++finetune.seeds=[0]",
    "++finetune.plot_every=0",
    # Forced by the authors' own code: MTLLoss asserts num_tasks > 1, and every
    # model here has exactly one task. See the module docstring.
    "++finetune.mtl_loss=false",
]


def plain(x):
    """JSON-safe copy: `train_multitask` returns its metrics as device tensors."""
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if hasattr(x, "item") and getattr(x, "ndim", 0) == 0:
        return x.item()
    if hasattr(x, "tolist"):
        return x.tolist()
    return x


def machine_overrides() -> list[str]:
    """Per-machine execution settings that do not change what is trained.

    ATOMJEPA_NUM_WORKERS sets the data-loader worker count; spark (a GB10,
    aarch64) deadlocks when the loader forks workers after cuEquivariance has
    started its threads, so it runs with 0.

    ATOMJEPA_GRAD_CHECKPOINTING=1 recomputes block activations in the backward
    pass instead of storing them. apollo's 16 GB card cannot hold the 39 M
    encoder's activations once the encoder unfreezes at epoch 10 -- it OOMs
    there at the recipe's batch size of 32. Checkpointing is the right lever
    because it is numerically identical: it changes what is kept in memory, not
    what is computed, so apollo's folds stay comparable with mercury's and
    spark's. The alternative, a smaller batch, would change the optimisation and
    so the arm.
    """
    overrides = []
    workers = os.environ.get("ATOMJEPA_NUM_WORKERS")
    if workers is not None:
        overrides.append(f"++data.num_workers={int(workers)}")
    if os.environ.get("ATOMJEPA_GRAD_CHECKPOINTING"):
        overrides.append("++finetune.grad_checkpointing=true")
    return overrides


def load_cfg(extra: list[str]):
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=str(cfg.ATOMJEPA_HOME / "conf"), version_base=None):
        return compose(
            config_name=BASE_CONFIG,
            overrides=FINETUNE_OVERRIDES
            + [
                f"++finetune.ckpt_path={cfg.ATOMJEPA_CKPT}",
                f"++misc.checkpoint_dir={cfg.LOG_DIR / 'checkpoints'}",
            ]
            + machine_overrides()
            + extra,
        )


def load_conformers(conformer_step):
    """The merged cache, by name.

    By name rather than by globbing, so a machine that still holds the shard
    files it built cannot have one of them picked up instead -- they are valid
    caches of a *subset* of the molecules, which would silently drop every
    molecule outside that shard from training.
    """
    path = conformer_step.cache_path()
    if not path.exists():
        others = sorted(p.name for p in cfg.CONFORMER_DIR.glob("*.pkl"))
        raise SystemExit(
            f"{path} not found (directory holds {others}) -- run 06_conformers.py --merge, "
            "or copy the merged cache from the machine that built it"
        )
    with open(path, "rb") as fh:
        conformers = pickle.load(fh)
    print(f"loaded {len(conformers):,} conformer sets from {path.name}", flush=True)
    return conformers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", nargs="+", default=cfg.TARGETS, choices=cfg.TARGETS)
    parser.add_argument("--repeat", nargs="+", type=int, default=cfg.REPEATS, choices=cfg.REPEATS)
    parser.add_argument("--fold", nargs="+", type=int, default=cfg.FOLDS, choices=cfg.FOLDS)
    parser.add_argument("--set", nargs="*", default=[],
                        help="extra Hydra overrides; a run with any is written outside predictions/")
    parser.add_argument("--reverse", action="store_true", help="run the folds from the last backwards")
    parser.add_argument("--order", default="fold", choices=["fold", "size-asc", "size-desc"],
                        help="queue order: fold-major (default), or by the target's "
                             "training-set size. Three machines of different speed share "
                             "this sweep, so the slowest takes size-asc and the fastest "
                             "size-desc, and they meet in the middle")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-conformer-check", action="store_true",
                        help="skip the md5 check on the conformer cache")
    args = parser.parse_args()

    cfg.ensure_dirs()
    # "06_conformers" is not an importable module name, so load it by path. It
    # owns the cache's name and its checksum, both of which are needed here.
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "conformer_step", cfg.PROJECT_DIR / "06_conformers.py"
    )
    conformer_step = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conformer_step)
    if not args.skip_conformer_check:
        conformer_step.check_cache()

    sys.path.insert(0, str(cfg.ATOMJEPA_HOME))
    import torch
    from data.datasets.admet.multitask_finetune import MultiTaskFinetuneDataset, multitask_collate
    from finetuning.admet.training.train import train_multitask
    from finetuning.admet.training.utils import (
        build_equiformer_multitask_factory, load_pretrained_encoder, resolve_device)

    hcfg = load_cfg(args.set)
    ftc = hcfg.finetune
    # A run with extra overrides is a test of the plumbing, not the arm.
    out_root = cfg.PRED_DIR if not args.set else cfg.SCRATCH_DIR / "finetune_test"
    print(f"{cfg.FT_METHOD}: encoder {cfg.ATOMJEPA_CKPT!r}, recipe {BASE_CONFIG}", flush=True)
    print(f"lr={ftc.lr} epochs={ftc.epochs} freeze={ftc.freeze_encoder_epochs} "
          f"batch={ftc.batch_size} l2sp={ftc.l2sp['lambda']} conformers={ftc.num_conformers} "
          f"precision={ftc.precision} eval={ftc.conformer_eval_mode} "
          f"grad_checkpointing={ftc.get('grad_checkpointing', False)} "
          f"workers={hcfg.data.get('num_workers')}", flush=True)

    master = arm_kit.load_master()
    folds = arm_kit.load_folds()
    conformers = load_conformers(conformer_step)

    device = torch.device(resolve_device(hcfg.misc.device))
    # `state` is the loaded checkpoint; the encoder name stays in the diagnostics.
    _, eqv3_cfg, state = load_pretrained_encoder(cfg.ATOMJEPA_CKPT, device, load_weights=False)
    max_z = int(getattr(eqv3_cfg, "max_num_elements", 128))

    def make_ds(part: pd.DataFrame, tasks: list[str], tag: str, sample: bool,
                scored: bool):
        """One of the authors' datasets, with the drop policy this study needs.

        The builder embeds no 3D conformer for a few bridged polycyclics, and
        the authors' dataset silently drops such molecules. Whether that matters
        depends on the side of the split:

          scored=True  (the test molecules) a drop would mean this arm is scored
                       on a different set from every other arm, so it is refused.
          scored=False (fit and validation) a drop costs the fold one training
                       row. It is allowed and counted, because the alternative --
                       dropping those molecules from every arm -- would change
                       the paper's own training set for all five arms to
                       accommodate one.
        """
        ds = MultiTaskFinetuneDataset(
            part, conformers, eqv3_cfg.max_radius, tasks, max_z=max_z,
            num_conformers=int(ftc.num_conformers), sample_conformers=sample,
            smiles_col=cfg.SMILES_COL, tag=tag, features=None)
        dropped = len(part) - len(ds.keep_index)
        if dropped and scored:
            missing = part.loc[~part.index.isin(ds.keep_index), cfg.ID_COL].tolist()
            raise SystemExit(
                f"{tag}: {dropped} test molecules have no conformer ({missing[:10]}) -- "
                "this arm would be scored on a different set from the others"
            )
        return ds, dropped

    queue = arm_kit.todo(cfg.FT_METHOD, args.target, args.repeat, args.fold, args.force,
                         args.order)
    if args.reverse:
        queue = list(reversed(queue))
    print(f"{len(queue)} (target, fold) combinations to run on {socket.gethostname()}", flush=True)

    started = time.time()
    n_run = 0
    for i, (target, repeat, fold) in enumerate(queue, start=1):
        out_path = out_root / cfg.FT_METHOD / f"{target}_r{repeat}_f{fold}.csv"
        if out_path.exists() and not args.force:
            continue
        if (target, repeat, fold) in arm_kit.claimed_elsewhere(cfg.FT_METHOD) and not args.force:
            print(f"=== {target} r{repeat} f{fold}: claimed by another machine, skipped", flush=True)
            continue

        # One task per model: the target's own potency column, named `y`.
        tasks = [cfg.Y_COL]
        fit, val, test = arm_kit.fold_rows(master, folds, target, repeat, fold)
        train_ds, n_dropped_fit = make_ds(fit, tasks, f"{target}/train", True, False)
        val_ds, n_dropped_val = make_ds(val, tasks, f"{target}/valid", False, False)
        test_ds, _ = make_ds(test, tasks, f"{target}/test", False, True)

        # The factory is rebuilt per fold so every fold starts from the released
        # pre-trained weights rather than from the previous fold's.
        factory, F_in, enc_cfg = build_equiformer_multitask_factory(
            hcfg, eqv3_cfg, state["context_encoder"], device)

        marker = cfg.DIAG_DIR / cfg.FT_METHOD / f"running_{target}_r{repeat}_f{fold}"
        if not args.set:
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(socket.gethostname())
        seed = cfg.fold_seed(repeat, fold)
        print(f"=== {target} ({cfg.TARGET_LABEL[target]}) r{repeat} f{fold} seed {seed}: "
              f"fit {len(fit)} val {len(val)} test {len(test)}", flush=True)

        start = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        result = train_multitask(
            hcfg, train_ds, val_ds, test_ds, tasks, factory, F_in, multitask_collate,
            device, False, dataset_name=f"moleculeace/{target}",
            run_tag=f"{target}_r{repeat}_f{fold}", seed=seed, log_mask=None,
            encoder_config=enc_cfg, return_test_preds=True)
        seconds = time.time() - start

        preds = np.asarray(result["test_per_mol_preds"], dtype=float)
        if preds.shape != (len(test), len(tasks)):
            raise SystemExit(f"test predictions are {preds.shape}, expected "
                             f"{(len(test), len(tasks))}")

        if args.set:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({cfg.ID_COL: test[cfg.ID_COL], "y_pred": preds[:, 0]}).to_csv(
                out_path, index=False)
        else:
            arm_kit.write_predictions(cfg.FT_METHOD, target, repeat, fold, test, preds[:, 0])

            diag = {
                "method": cfg.FT_METHOD, "target": target, "ckpt": cfg.ATOMJEPA_CKPT,
                "repeat": repeat, "fold": fold, "seed": seed, "seconds": seconds,
                "host": socket.gethostname(),
                "gpu": torch.cuda.get_device_name() if device.type == "cuda" else device.type,
                "num_workers": int(hcfg.data.get("num_workers", 4)),
                "grad_checkpointing": bool(ftc.get("grad_checkpointing", False)),
                "best_epoch": result.get("best_epoch"),
                "val_macro_mae": result["val"]["macro"], "test_macro_mae": result["test"]["macro"],
                "peak_mem_gb": (torch.cuda.max_memory_allocated() / 1e9
                                if device.type == "cuda" else None),
                "n_fit": len(fit), "n_val": len(val), "n_test": len(test),
                # Molecules the conformer builder could not embed, so this arm
                # trained on slightly fewer rows than the others on this fold.
                "n_dropped_fit": n_dropped_fit, "n_dropped_val": n_dropped_val,
            }
            path = cfg.diag_json(cfg.FT_METHOD, target, repeat, fold)
            diag_text = json.dumps(plain(diag), indent=1)
            arm_kit.atomic_write(path, lambda tmp: tmp.write_text(diag_text))
            print(f"--- {target} r{repeat} f{fold}: best epoch {diag['best_epoch']}, "
                  f"val MAE {float(diag['val_macro_mae']):.4f}, "
                  f"test MAE {float(diag['test_macro_mae']):.4f}, {seconds / 60:.1f} min",
                  flush=True)
        marker.unlink(missing_ok=True)

        n_run += 1
        elapsed = time.time() - started
        eta = elapsed / n_run * (len(queue) - i)
        print(f"    {i}/{len(queue)} done, elapsed {timedelta(seconds=int(elapsed))}, "
              f"eta {timedelta(seconds=int(eta))}", flush=True)

    print(f"\n{cfg.FT_METHOD}: {arm_kit.coverage(cfg.FT_METHOD)} fold predictions on disk")


if __name__ == "__main__":
    main()
