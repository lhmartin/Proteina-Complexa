"""How large a training batch fits, and does it actually run faster?

Every antibody run so far used batch_size 1, because the overfit probes train
on one fixed conditioning batch per example.  A real training run has no such
constraint, and at ~230 binder tokens plus a 384-token target the question is
worth one measurement rather than a guess: a batch that fits and halves
wall-clock changes what a multi-hour run costs.

Reports, per batch size, peak CUDA memory and seconds per OPTIMISER STEP and
per EXAMPLE.  Seconds per example is the number that matters -- a batch of 4
that is 3x slower per step is still faster overall.  An OOM is caught and
reported rather than raised, so the probe always prints a table.

Padding is why this needs measuring instead of multiplying: `structure_collate_fn`
pads every sample to the longest in its batch, so a batch of 4 containing one
large antigen costs four times the large one, not the average.

    .venv/bin/python script_utils/batch_size_probe.py
    BS_LIST=1,2,4 BS_STEPS=12 .venv/bin/python script_utils/batch_size_probe.py
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SIZES = [int(x) for x in os.environ.get("BS_LIST", "1,2,4,8").split(",")]
# Enough steps that the first (allocator warm-up, cudnn autotune) is amortised.
STEPS = int(os.environ.get("BS_STEPS", "12"))
WARMUP = int(os.environ.get("BS_WARMUP", "4"))
WORKERS = int(os.environ.get("BS_WORKERS", "4"))


def main():
    if not os.environ.get("DATA_PATH"):
        print("DATA_PATH is not set; run `source env.sh` or export it first")
        return 2
    if not torch.cuda.is_available():
        print("no CUDA device; this probe measures GPU memory and has nothing to say on CPU")
        return 2

    import hydra
    import lightning as L
    import loralib as lora
    from hydra import compose, initialize_config_dir
    from omegaconf import open_dict

    from proteinfoundation.proteina import Proteina
    from proteinfoundation.train import _splice_pretrained_weights
    from proteinfoundation.utils.lora_utils import replace_lora_layers

    with initialize_config_dir(version_base=None, config_dir=os.path.join(os.getcwd(), "configs")):
        cfg = compose(config_name="training_antibody_fv")

    name = torch.cuda.get_device_name(0)
    total = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"{name}, {total:.1f} GiB total")
    print(f"{STEPS} steps per size ({WARMUP} discarded as warm-up), "
          f"sizes {SIZES}\n")

    rows = []
    for bs in SIZES:
        # A fresh model per size: LoRA state and optimiser moments from a
        # previous size would both skew timing and hold memory.
        with open_dict(cfg):
            cfg.dataset.datamodule.batch_size = bs
            cfg.dataset.datamodule.num_workers = WORKERS
            cfg.dataset.datamodule.cluster_column = None
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        try:
            model = Proteina(cfg)
            replace_lora_layers(model, cfg.lora.r, cfg.lora.lora_alpha, cfg.lora.lora_dropout,
                                cfg.lora.get("exclude_keys", ()))
            lora.mark_only_lora_as_trainable(model, bias=cfg.lora.train_bias)
            ckpt = torch.load(cfg.pretrain_ckpt_path, map_location="cpu", weights_only=False)
            skip = cfg.get("pretrain_splice_skip_prefixes", None)
            kw = {"skip_prefixes": tuple(skip)} if skip is not None else {}
            model.load_state_dict(
                _splice_pretrained_weights(model.state_dict(), ckpt["state_dict"], **kw),
                strict=False)
            del ckpt

            dm = hydra.utils.instantiate(cfg.dataset.datamodule)
            dm.setup("fit")

            times, ntok = [], []

            class Tick(L.Callback):
                def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
                    torch.cuda.synchronize()
                    self.t0 = time.perf_counter()

                def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
                    torch.cuda.synchronize()
                    times.append(time.perf_counter() - self.t0)
                    m = batch.get("mask")
                    if m is not None:
                        ntok.append(int(m.shape[1]))

            model.train()
            trainer = L.Trainer(
                accelerator="gpu", devices=1, max_steps=STEPS,
                limit_val_batches=0, num_sanity_val_steps=0,
                precision="32-true" if cfg.get("force_precision_f32") else "bf16-mixed",
                logger=False, enable_checkpointing=False, enable_progress_bar=False,
                enable_model_summary=False, callbacks=[Tick()],
            )
            trainer.fit(model, datamodule=dm)

            use = times[WARMUP:] or times
            s_step = float(np.median(use))
            peak = torch.cuda.max_memory_allocated() / 1024**3
            rows.append({
                "bs": bs, "ok": True, "s_step": s_step, "s_ex": s_step / bs,
                "peak": peak, "pad": int(np.median(ntok)) if ntok else 0,
            })
            print(f"  bs {bs:2d}: {s_step:6.3f} s/step  {s_step / bs:6.3f} s/example  "
                  f"peak {peak:5.2f} GiB  padded to {rows[-1]['pad']} tokens")
        except torch.cuda.OutOfMemoryError:
            rows.append({"bs": bs, "ok": False})
            print(f"  bs {bs:2d}: OOM")
        except Exception as exc:
            rows.append({"bs": bs, "ok": False, "why": str(exc)[:120]})
            print(f"  bs {bs:2d}: failed ({str(exc)[:120]})")
        finally:
            # Dropped explicitly: the next size builds its own model, and a
            # live reference here would keep the previous one's weights and
            # optimiser moments resident and skew its peak reading.
            model = trainer = dm = None
            torch.cuda.empty_cache()

    good = [r for r in rows if r.get("ok")]
    if not good:
        print("\nnothing fit; batch_size 1 is the only option")
        return 1

    base = next((r for r in good if r["bs"] == 1), good[0])
    best = min(good, key=lambda r: r["s_ex"])
    print(f"\n{'bs':>3} {'s/step':>8} {'s/example':>10} {'peak GiB':>9} {'speedup':>8}")
    for r in rows:
        if not r.get("ok"):
            print(f"{r['bs']:>3} {'OOM or failed':>38}")
            continue
        print(f"{r['bs']:>3} {r['s_step']:>8.3f} {r['s_ex']:>10.3f} {r['peak']:>9.2f} "
              f"{base['s_ex'] / r['s_ex']:>7.2f}x")

    print(f"\nfastest per example: batch_size {best['bs']} at {best['s_ex']:.3f} s/example, "
          f"{base['s_ex'] / best['s_ex']:.2f}x over batch_size 1, "
          f"peak {best['peak']:.2f} GiB of {total:.1f} GiB")
    if best["peak"] / total > 0.85:
        print("  that leaves under 15% headroom -- a batch with an unusually large antigen "
              "may still OOM mid-run; the next size down is the safer choice for a long run")
    # Wall-clock for the run this probe exists to scope.
    for steps in (20000, 50000):
        h = steps * best["s_step"] / 3600
        print(f"  {steps:,} steps at batch_size {best['bs']}: {h:.1f} h "
              f"({steps * best['bs'] / 145:.0f} passes over 145 train examples)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
