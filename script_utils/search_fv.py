#!/usr/bin/env python
"""Reward-guided search (steering) for paired-Fv antibody design.

Our sampling so far runs one ODE trajectory per design and selects nothing:
that is the `single-pass` branch, repeated N times.  Every success number we
report then picks the winning seed by its DockQ against the native complex --
an oracle a real campaign does not have.  This driver replaces that inner call
with the repo's search stack, so candidates are scored as they are generated
and selection happens without the answer.

Generic to antibody Fv design.  It needs a metadata parquet of examples, a
framework sidecar, an epitope sidecar, and a LoRA adapter; it knows nothing
about any particular benchmark, target list or framework naming scheme.  The
framework label, when reported, is read from the metadata rather than parsed
out of an example id.

WHY A DRIVER AND NOT THE CLI PIPELINE
-------------------------------------
The search algorithms are conditioning-agnostic: across
`src/proteinfoundation/search/` they touch only `proteina.{cfg_exp, device,
fm, generate, predict_for_sampling, reward_model}` plus a handful of
`inf_cfg` keys.  Nothing about de novo binder design is baked in.  What IS
baked into the CLI pipeline is its dataloader -- `TargetFeatures`, a target
PDB and a sampled binder *length* -- which has no framework conditioning and
no VH/VL pair, and its configs carry no LoRA field at all (they load a whole
checkpoint, while an adapter is a splice onto a frozen trunk).  So this keeps
the antibody conditioning path and swaps the sampler, rather than bending the
pipeline into a shape it was not built for.

The missing piece was the reward: the search writes a PDB from the generated
coordinates alone, which for an antibody is the Fv with no antigen.  See
`script_utils/antibody_reward.py`.

COST -- READ BEFORE RUNNING
---------------------------
Every reward evaluation is one AF2 multimer pass, ~15-50 s on a GPU.

  best-of-n   R replicas          -> R passes per design
  beam-search W beams, B branches -> W*B passes per reward step, times the
                                     number of step checkpoints
  fk-steering / mcts              -> similar or worse

A 4x4 beam over 8 checkpoints is 128 AF2 passes for ONE design: at 30 s that
is ~64 min per design.  `best-of-n` is the cheap, honest first experiment --
it is the deployable version of an oracle best-of-N -- so start there.

Usage:
  FV_META=path/to/test.parquet FV_SIDECARS=path/to/sidecars \
  FV_LORA=store/.../adapter.ckpt FV_ALGO=best-of-n FV_REPLICAS=10 \
    .venv/bin/python -u -m script_utils.search_fv

Env:
  FV_META       parquet of examples; needs an `example_id` column (required)
  FV_SIDECARS   dir holding framework_sidecar.parquet and
                epitope_sidecar.parquet (required)
  FV_LORA       adapter checkpoint; without it this is the untrained trunk
  FV_ALGO       single-pass | best-of-n | beam-search | fk-steering | mcts
  FV_REPLICAS   best-of-n replicas (default 10)
  FV_BEAM_WIDTH beam-search / fk-steering beam width (default 4)
  FV_N_BRANCH   beam-search branches per beam (default 4)
  FV_REWARD     weighted reward, e.g. "iptm_ab=1.0,absci_score=0.5"
  FV_PER_EXAMPLE designs per example (default 2 -- search is expensive)
  FV_GUIDANCE   classifier-free guidance weight (default 1.0)
  FV_STEPS      ODE steps (default 400)
  FV_N          cap on number of examples
  FV_CONFIG     training config name (default training_antibody_fv)
  FV_OUT        output dir (default script_utils/out/search_<FV_TAG>)
  FV_TAG        output tag
  FV_MAX_BATCH  max candidates per forward pass (default 4; VRAM bound)
  FV_DRY        1 -> stub reward, no AF2; tests plumbing only
"""
from __future__ import annotations

import csv
import json
import os

import numpy as np
import pandas as pd
import torch

from script_utils.ab_metrics import geometry_from_cond, score
from script_utils.origin1.cdr_length import loop_span  # noqa: F401  (diagnostics)

META = os.environ.get("FV_META", "")
SIDECARS = os.environ.get("FV_SIDECARS", "")
ALGO = os.environ.get("FV_ALGO", "best-of-n")
REPLICAS = int(os.environ.get("FV_REPLICAS", "10"))
BEAM_WIDTH = int(os.environ.get("FV_BEAM_WIDTH", "4"))
N_BRANCH = int(os.environ.get("FV_N_BRANCH", "4"))
PER_EXAMPLE = int(os.environ.get("FV_PER_EXAMPLE", "2"))
GUIDANCE = float(os.environ.get("FV_GUIDANCE", "1.0"))
STEPS = int(os.environ.get("FV_STEPS", "400"))
LIMIT = int(os.environ.get("FV_N", "0"))
CONFIG = os.environ.get("FV_CONFIG", "training_antibody_fv")
LORA_PATH = os.environ.get("FV_LORA", "")
TAG = os.environ.get("FV_TAG", "")
MAX_BATCH = int(os.environ.get("FV_MAX_BATCH", "4"))
WORKERS = int(os.environ.get("FV_WORKERS", "2"))
SEED0 = int(os.environ.get("FV_SEED0", "0"))
HERE = os.path.dirname(os.path.abspath(__file__))


def reward_weights():
    spec = os.environ.get("FV_REWARD", "").strip()
    if not spec:
        return None
    out = {}
    for part in spec.split(","):
        if not part.strip():
            continue
        k, _, v = part.partition("=")
        out[k.strip()] = float(v or 1.0)
    return out or None


def wire_sidecars(cfg, sidecar_dir):
    """Point the framework sidecar at `sidecar_dir` and add both override phases.

    Order is not negotiable, and getting it wrong fails silently rather than
    loudly, so each anchor is located rather than hard-coded:

      resolve  immediately after FrameworkSidecarTransform -- while
               residue_pdb_idx is still the structure's own numbering.
               ChainIndexOffsetTransform adds rank*500 per chain right after,
               which would make every sidecar key miss.
      apply    immediately after ContactTransform -- which writes
               hotspot_mask unconditionally and would otherwise overwrite the
               override -- and before ExtractTargetCoordinatesTransform,
               which converts it to target_hotspot_mask.
    """
    tl = cfg.dataset.datamodule.atom37_transforms
    ep = os.path.abspath(os.path.join(sidecar_dir, "epitope_sidecar.parquet"))
    fwp = os.path.abspath(os.path.join(sidecar_dir, "framework_sidecar.parquet"))
    for f in (ep, fwp):
        if not os.path.exists(f):
            raise ValueError(f"{f} does not exist")

    def find(suffix):
        for k, t in enumerate(tl):
            name = str(t.get("_target_", "")) if hasattr(t, "get") else ""
            if name.endswith(suffix):
                return k
        return None

    k_fw = find("FrameworkSidecarTransform")
    if k_fw is None:
        raise ValueError("no FrameworkSidecarTransform in atom37_transforms")
    tl[k_fw]["sidecar_path"] = fwp

    def entry(phase):
        return {"_target_": "proteinfoundation.datasets.antibody_transforms."
                            "EpitopeOverrideTransform",
                "sidecar_path": ep, "require_match": True,
                "verify_identity": True, "phase": phase}

    # Insert apply first: inserting resolve earlier would shift the
    # ContactTransform index found before it.
    k_ct = find("ContactTransform")
    if k_ct is None:
        raise ValueError("no ContactTransform in atom37_transforms; the "
                         "epitope override has no anchor to sit after")
    k_ex = find("ExtractTargetCoordinatesTransform")
    if k_ex is not None and k_ex < k_ct:
        raise ValueError("ExtractTargetCoordinatesTransform runs before "
                         "ContactTransform; the override cannot be placed "
                         "between them")
    tl.insert(k_ct + 1, entry("apply"))
    tl.insert(k_fw + 1, entry("resolve"))


def main():
    if not os.environ.get("DATA_PATH"):
        print("DATA_PATH is not set; run `source env.sh` or export it first")
        return 2
    if not META or not os.path.exists(META):
        print(f"set FV_META to an existing parquet of examples (got {META!r})")
        return 2
    if not SIDECARS or not os.path.isdir(SIDECARS):
        print(f"set FV_SIDECARS to the sidecar directory (got {SIDECARS!r})")
        return 2

    import hydra
    import loralib as lora
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf, open_dict

    from proteinfoundation.proteina import Proteina
    from proteinfoundation.search.search_factory import instantiate_search
    from proteinfoundation.train import _splice_pretrained_weights
    from proteinfoundation.utils.lora_utils import replace_lora_layers
    from script_utils.antibody_reward import AntibodyInterfaceReward, StubReward

    meta = pd.read_parquet(META)
    if "example_id" not in meta.columns:
        print(f"{META} has no example_id column; got {list(meta.columns)}")
        return 2
    ids = list(meta.example_id)
    if LIMIT:
        ids = ids[:LIMIT]

    out = os.environ.get("FV_OUT") or os.path.join(
        HERE, "out", "search" + (f"_{TAG}" if TAG else ""))
    os.makedirs(out, exist_ok=True)
    cond_dir = os.path.join(out, "inputs")
    os.makedirs(cond_dir, exist_ok=True)
    cond_parquets = {}
    for i in ids:
        p = os.path.join(cond_dir, f"{i}.parquet")
        meta[meta.example_id == i].to_parquet(p, index=False)
        cond_parquets[i] = p

    with initialize_config_dir(version_base=None,
                               config_dir=os.path.join(os.getcwd(), "configs")):
        cfg = compose(config_name=CONFIG)
    with open_dict(cfg):
        cfg.dataset.datamodule.batch_size = 1
        cfg.dataset.datamodule.num_workers = WORKERS
        cfg.dataset.datamodule.cluster_column = None
        # Conditioning must be present for every design: dropout exists to
        # train the unconditional branch, and leaving it on here would quietly
        # generate a fraction of designs with no framework or no epitope.
        cfg.nn.framework_dropout_prob = 0.0
        for t in cfg.dataset.datamodule.atom37_transforms:
            if isinstance(t, (dict,)) or hasattr(t, "get"):
                if "hotspot_dropout_prob" in t:
                    t["hotspot_dropout_prob"] = 0.0
        wire_sidecars(cfg, SIDECARS)

    dev = "cuda" if torch.cuda.is_available() else "cpu"

    # inf_cfg is what BOTH Proteina.generate and build_search_context read.
    inf_cfg = OmegaConf.load("./configs/pipeline/model_sampling.yaml")
    with open_dict(inf_cfg):
        inf_cfg.args.nsteps = STEPS
        inf_cfg.args.guidance_w = GUIDANCE
        inf_cfg.search = OmegaConf.create({
            "algorithm": ALGO,
            "max_batch_size": MAX_BATCH,
            "reward_threshold": None,
            "best_of_n": {"replicas": REPLICAS},
            "beam_search": {"beam_width": BEAM_WIDTH, "n_branch": N_BRANCH,
                            "save_intermediate_states": False},
            "fk_steering": {"beam_width": BEAM_WIDTH, "temperature": 0.1},
            "mcts": {"exploration_prob": 0.5, "exploration_constant": 1.0},
        })

    weights = reward_weights()
    print(f"{len(ids)} examples, {PER_EXAMPLE}/example, algo {ALGO}, "
          f"guidance_w {GUIDANCE}, {STEPS} steps, lora {LORA_PATH or 'NONE'}")
    print(f"reward {weights or 'iptm_ab=1.0 (default)'}"
          + ("  [FV_DRY: STUB, no AF2]" if os.environ.get("FV_DRY") else ""))
    if ALGO == "best-of-n":
        print(f"  best-of-n: {REPLICAS} replicas -> {REPLICAS} AF2 passes/design")
    elif ALGO in ("beam-search", "fk-steering"):
        print(f"  {ALGO}: beam {BEAM_WIDTH} x branch {N_BRANCH} per reward step "
              "-- expensive, see the module docstring")

    model = Proteina(cfg)
    replace_lora_layers(model, cfg.lora.r, cfg.lora.lora_alpha,
                        cfg.lora.lora_dropout, cfg.lora.get("exclude_keys", ()))
    lora.mark_only_lora_as_trainable(model, bias=cfg.lora.train_bias)
    ckpt = torch.load(cfg.pretrain_ckpt_path, map_location="cpu",
                      weights_only=False)
    # _splice_pretrained_weights takes two STATE DICTS and RETURNS the merged
    # one; it does not mutate the model.  Discarding the return value leaves
    # the base flow weights at their random init, and the run still exits 0.
    skip = cfg.get("pretrain_splice_skip_prefixes", None)
    kw = {"skip_prefixes": tuple(skip)} if skip is not None else {}
    model.load_state_dict(
        _splice_pretrained_weights(model.state_dict(), ckpt["state_dict"], **kw),
        strict=False)
    del ckpt
    if LORA_PATH:
        if not os.path.exists(LORA_PATH):
            print(f"FV_LORA points at {LORA_PATH}, which does not exist")
            return 2
        sd = torch.load(LORA_PATH, map_location="cpu", weights_only=False)
        sd = sd.get("state_dict", sd)
        sd = {k.replace("model.", "", 1) if k.startswith("model.") else k: v
              for k, v in sd.items()}
        loaded = [k for k in sd if "lora_" in k]
        if not loaded:
            print(f"{LORA_PATH} holds no lora_ keys; refusing to report this "
                  "as a trained adapter")
            return 2
        nz = sum(1 for k, v in sd.items()
                 if "lora_B" in k and float(v.abs().sum()) > 0)
        if nz == 0:
            print(f"{LORA_PATH}: every lora_B is zero, so the adapters are an "
                  "exact no-op; refusing to report this as a trained adapter")
            return 2
        model.load_state_dict(sd, strict=False)
        print(f"  loaded {len(loaded)} lora tensors, {nz} non-zero lora_B")
    model = model.to(dev).eval()
    # generate() and build_search_context both read this off the instance.
    model.inf_cfg = inf_cfg

    rows = []
    sf = open(os.path.join(out, "designs.csv"), "w", newline="")
    sw = csv.writer(sf)
    sw.writerow(["design_id", "example_id", "framework", "design_idx", "tag",
                 "reward", "picked", "ep_rec", "ep_pre", "clash", "ag_cl"])
    af_shared = None

    for i in ids:
        with open_dict(cfg):
            cfg.dataset.datamodule.metadata_file = cond_parquets[i]
            cfg.dataset.datamodule.val_metadata_file = cond_parquets[i]
        dm_i = hydra.utils.instantiate(cfg.dataset.datamodule)
        try:
            dm_i.setup("fit")
            cond = next(iter(dm_i.train_dataloader()))
        except Exception as exc:
            print(f"  {i}: SKIPPED, failed to load: {str(exc)[:120]}")
            continue
        g0, why = geometry_from_cond(cond)
        if g0 is None:
            print(f"  {i}: SKIPPED, {why}")
            continue
        n_hs = int(g0["hs"].sum()) if g0.get("hs") is not None else 0
        if not n_hs:
            # Unconditioned on the one thing the design is steered toward.
            print(f"  {i}: ABORT, no epitope hotspots reached the batch")
            return 3

        row = meta[meta.example_id == i]
        fw = ""
        for col in ("framework", "framework_name", "fw"):
            if col in row.columns and len(row):
                fw = str(row[col].iloc[0])
                break
        ex_dir = os.path.join(out, "designs", str(i))

        for k in range(PER_EXAMPLE):
            seed = SEED0 + k
            batch = {k2: (v.to(dev) if torch.is_tensor(v) else v)
                     for k2, v in cond.items()}
            batch["nsamples"] = 1
            batch["nres"] = int(batch["mask"].shape[1])
            batch["batch_size"] = 1
            batch["use_framework_feature"] = True
            batch["use_residue_type_feature"] = False

            g, why = geometry_from_cond(batch)
            if g is None:
                print(f"  {i} s{seed}: SKIPPED, {why}")
                continue
            # `score` seeds g["epitope"] only on a real pass; for a design
            # with no native complex that leaves ep_rec/ep_pre nan.  The
            # reference epitope is the one we CONDITIONED on.
            g["epitope"] = set(np.flatnonzero(g["hs"]).tolist())
            if not g["epitope"]:
                print(f"  {i} s{seed}: ABORT, hotspot mask empty")
                return 3

            # FV_DRY swaps in a reward that skips AF2 entirely.  It tests the
            # plumbing and produces meaningless designs -- see StubReward.
            cls = StubReward if os.environ.get("FV_DRY") else AntibodyInterfaceReward
            rm = cls(g, weights=weights, af=af_shared)
            model.reward_model = rm

            torch.manual_seed(seed)
            with torch.no_grad():
                res = instantiate_search(model, inf_cfg, ALGO).search(batch)
            af_shared = rm._af          # reuse the loaded params next example
            final = res["final"]

            # Rank what the search returned, by the same reward.  best-of-n
            # returns every replica unranked, so this is where the deployable
            # selection actually happens.
            cands = final["coors"].shape[0]
            best, best_r = None, None
            tags = final.get("metadata_tag") or [f"c{c}" for c in range(cands)]
            for c in range(cands):
                c37 = final["coors"][c].detach().cpu().numpy()[:g["n"]]
                aat = final["residue_type"][c].long().cpu().numpy()[:g["n"]]
                tagc = tags[c]
                m = score(c37, aat, g, ex_dir, f"s{seed}_{tagc}")
                try:
                    r = float(rm.score(
                        os.path.join(ex_dir, f"s{seed}_{tagc}.pdb")
                    )["total_reward"])
                except Exception as exc:
                    print(f"  {i} s{seed} {tagc}: reward failed, {str(exc)[:100]}")
                    r = float("nan")
                m.update({"design_id": f"{i}_s{seed}_{tagc}", "example_id": i,
                          "framework": fw, "design_idx": k, "tag": tagc,
                          "reward": r})
                rows.append(m)
                if best_r is None or (r == r and r > best_r):
                    best, best_r = tagc, r
            for m in rows[-cands:]:
                m["picked"] = int(m["tag"] == best)
                sw.writerow([m["design_id"], i, fw, k, m["tag"],
                             f"{m['reward']:.4f}", m["picked"],
                             f"{m.get('ep_rec', float('nan')):.2f}",
                             f"{m.get('ep_pre', float('nan')):.2f}",
                             m.get("clash", -1), m.get("ag_cl", -1)])
            sf.flush()
            if best_r is not None and best_r == best_r:
                print(f"  {i} s{seed}: {cands} candidates, picked {best} "
                      f"reward {best_r:.4f}")
            else:
                print(f"  {i} s{seed}: {cands} candidates, no valid reward")
    sf.close()

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "summary.csv"), index=False)
    print(f"\n{len(df)} candidates -> {out}")
    if not df.empty and "picked" in df:
        pk = df[df.picked == 1]
        print(f"  picked {len(pk)} designs; ep_rec picked "
              f"{pk.ep_rec.mean():.1f} vs all {df.ep_rec.mean():.1f}")
    with open(os.path.join(out, "run.json"), "w") as fh:
        json.dump({"algo": ALGO, "lora": LORA_PATH or None, "meta": META,
                   "sidecars": SIDECARS, "config": CONFIG,
                   "guidance_w": GUIDANCE, "steps": STEPS,
                   "per_example": PER_EXAMPLE, "replicas": REPLICAS,
                   "beam_width": BEAM_WIDTH, "n_branch": N_BRANCH,
                   "reward": weights or dict(iptm_ab=1.0),
                   "dry": bool(os.environ.get("FV_DRY")),
                   "n_candidates": len(df), "tag": TAG}, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
