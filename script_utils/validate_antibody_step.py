"""Two real training steps on the antibody slice: losses, gradients, updates.

validate_antibody_config.py proves the model is built right and
validate_antibody_batch.py proves the data reaching it is right.  This runs the
thing: real batches from data/abdata through the real Lightning loop, with a
callback inspecting gradients between backward and the optimizer step.

It goes through `Trainer.fit` rather than calling `training_step` directly,
because `training_step` logs through `self.trainer` and raises without one --
and because the question is whether the configured run works, not whether a
hand-driven approximation of it does.

What it checks and why each one can fail silently:

1. Loss is finite and positive.  A NaN stops the run; a loss that is finite and
   wrong -- dominated by one modality, or computed over padding -- does not.
2. Gradients reach the LoRA adapters, on the transformer layers specifically
   rather than only on an input projection.
3. NOTHING outside the adapters has a gradient.  A tensor that keeps
   requires_grad by accident trains the base model and destroys the pretrained
   weights with nothing in the logs to say so.
4. The frozen autoencoder gets no gradient.  Its weights define the
   local_latents target, so a gradient there moves the target being chased.
5. After the steps, exactly the adapter tensors changed value.  This catches
   what 3 cannot: a base weight updated by something other than the gradient.

Run from the repository root, with .env sourced (needs DATA_PATH):
    .venv/bin/python script_utils/validate_antibody_step.py
"""

import os
import sys

import torch

CONFIG_NAME = "training_antibody_fv"
MAX_STEPS = 2
ok = True


def check(label, passed, detail=""):
    global ok
    ok = ok and passed
    print(f"  [{'PASS' if passed else 'FAIL'}] {label}" + (f"  {detail}" if detail else ""))


def main():
    if not os.environ.get("DATA_PATH"):
        print("DATA_PATH is not set; run `source env.sh` or export it first")
        return 2

    import hydra
    import lightning as L
    import loralib as lora
    from hydra import compose, initialize_config_dir

    from proteinfoundation.proteina import Proteina
    from proteinfoundation.train import _splice_pretrained_weights
    from proteinfoundation.utils.lora_utils import replace_lora_layers

    with initialize_config_dir(version_base=None, config_dir=os.path.join(os.getcwd(), "configs")):
        cfg = compose(config_name=CONFIG_NAME)

    print("building model, replacing LoRA layers, loading pretrained weights")
    # Same order as get_model_n_ckpt_resume: replace layers, mark trainable,
    # then splice.  Replacing AFTER loading would re-initialise every base
    # weight the splice had just filled in.
    model = Proteina(cfg)
    replace_lora_layers(model, cfg.lora.r, cfg.lora.lora_alpha, cfg.lora.lora_dropout,
                        cfg.lora.get("exclude_keys", ()))
    lora.mark_only_lora_as_trainable(model, bias=cfg.lora.train_bias)
    ckpt = torch.load(cfg.pretrain_ckpt_path, map_location="cpu", weights_only=False)
    skip = cfg.get("pretrain_splice_skip_prefixes", None)
    kw = {"skip_prefixes": tuple(skip)} if skip is not None else {}
    model.load_state_dict(_splice_pretrained_weights(model.state_dict(), ckpt["state_dict"], **kw), strict=False)
    del ckpt

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"       trainable {n_trainable:,}")

    before = {n: p.detach().clone() for n, p in model.named_parameters()}

    observed = {"losses": [], "grads": [], "nonzero": [], "layer": [], "stray": [], "ae": [], "maxgrad": []}

    class Inspect(L.Callback):
        def on_after_backward(self, trainer, pl_module):
            named = list(pl_module.named_parameters())
            g = [(n, p) for n, p in named if p.grad is not None]
            lora_g = [(n, p) for n, p in g if "lora_" in n]
            nz = [(n, p) for n, p in lora_g if float(p.grad.abs().sum()) > 0]
            observed["grads"].append(len(lora_g))
            observed["nonzero"].append(len(nz))
            observed["layer"].append(sum(1 for n, _ in nz if "transformer_layers" in n))
            observed["stray"].append([n for n, _ in g if "lora_" not in n])
            observed["ae"].append([n for n, _ in g if n.startswith("autoencoder.")])
            observed["maxgrad"].append(max((float(p.grad.abs().max()) for _, p in nz), default=0.0))

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            loss = outputs["loss"] if isinstance(outputs, dict) else outputs
            observed["losses"].append(float(loss))
            n_real = int(batch["mask"].sum())
            print(f"       step {batch_idx}: batch {tuple(batch['mask'].shape)}, "
                  f"{n_real} real residues, loss {float(loss):.4f}")

    dm = hydra.utils.instantiate(cfg.dataset.datamodule)
    trainer = L.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        max_steps=MAX_STEPS,
        limit_val_batches=0,
        num_sanity_val_steps=0,
        precision="32-true" if cfg.get("force_precision_f32") else "bf16-mixed",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[Inspect()],
    )

    print(f"running {MAX_STEPS} steps")
    trainer.fit(model, datamodule=dm)

    print("\n1. loss")
    check(f"{len(observed['losses'])} steps ran", len(observed["losses"]) == MAX_STEPS,
          f"got {len(observed['losses'])}")
    check("every loss is finite", all(torch.isfinite(torch.tensor(x)) for x in observed["losses"]),
          f"{observed['losses']}")
    check("every loss is positive", all(x > 0 for x in observed["losses"]))

    print("\n2. gradients reach the adapters")
    check(f"adapter tensors with a gradient: {observed['grads']}", all(x > 0 for x in observed["grads"]))
    check(f"of those, non-zero: {observed['nonzero']}", all(x > 0 for x in observed["nonzero"]))
    check(f"non-zero on transformer_layers: {observed['layer']}", all(x > 0 for x in observed["layer"]))
    check(f"largest adapter gradient per step: {[f'{x:.2e}' for x in observed['maxgrad']]}",
          all(0 < x < 1e4 for x in observed["maxgrad"]))

    print("\n3. nothing outside the adapters has a gradient")
    stray = sorted({n for s in observed["stray"] for n in s})
    check("no non-adapter gradient", not stray, "" if not stray else f"{len(stray)}: {stray[:3]}")
    req = [n for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n]
    check("no non-adapter requires_grad", not req, "" if not req else f"{len(req)}: {req[:3]}")

    print("\n4. the frozen autoencoder is untouched")
    ae = sorted({n for s in observed["ae"] for n in s})
    check("no autoencoder gradient", not ae, "" if not ae else f"{len(ae)}")
    ae_req = [n for n, p in model.named_parameters() if n.startswith("autoencoder.") and p.requires_grad]
    check("no autoencoder requires_grad", not ae_req, "" if not ae_req else f"{len(ae_req)}")

    print("\n5. only the adapters changed value")
    moved = [n for n, p in model.named_parameters()
             if n in before and not torch.equal(p.detach().cpu(), before[n].cpu())]
    moved_lora = [n for n in moved if "lora_" in n]
    moved_other = [n for n in moved if "lora_" not in n]
    check(f"{len(moved_lora)} adapter tensors changed", len(moved_lora) > 0)
    check("no other tensor changed", not moved_other,
          "" if not moved_other else f"{len(moved_other)}: {moved_other[:3]}")
    ae_moved = [n for n in moved if n.startswith("autoencoder.")]
    check("no autoencoder weight changed", not ae_moved, "" if not ae_moved else f"{len(ae_moved)}")

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
