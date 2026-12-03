# Apply atomworks patches early - before any imports that use atomworks/biotite
import json
import os
import sys
from pathlib import Path

import hydra
import lightning as L
import loralib as lora
import torch
import wandb
from dotenv import load_dotenv
from hydra.core.hydra_config import HydraConfig
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.plugins.environments import SLURMEnvironment
from lightning.pytorch.utilities import rank_zero_only
from loguru import logger
from omegaconf import OmegaConf

import proteinfoundation.patches.atomworks_patches  # noqa: F401
from proteinfoundation.proteina import Proteina
from proteinfoundation.utils.ema_callback import EMA, EmaModelCheckpoint
from proteinfoundation.utils.fetch_last_ckpt import fetch_last_ckpt
from proteinfoundation.utils.fold_utils import transform_global_percentage_to_mask_dropout
from proteinfoundation.utils.lora_utils import replace_lora_layers
from proteinfoundation.utils.seed_callback import SeedCallback
from proteinfoundation.utils.training_analysis_utils import (
    GradAndWeightAnalysisCallback,
    LogEpochTimeCallback,
    LogSetpTimeCallback,
    SkipNanGradCallback,
)


@rank_zero_only
def log_info(msg: str):
    logger.info(msg)


@rank_zero_only
def create_dir(ckpt_path_store: str, parents: bool = True, exist_ok: bool = True):
    Path(ckpt_path_store).mkdir(parents=parents, exist_ok=exist_ok)


def check_cluster() -> bool:
    """Verifies whether this is running on the cluster."""
    slurm_job_id = os.environ.get("SLURM_JOB_ID")
    is_cluster_run = slurm_job_id is not None
    if is_cluster_run:
        logger.add(
            sys.stdout,
            format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {file}:{line} | {message}",
        )  # Send to stdout
    log_info(f"Is cluster run: {is_cluster_run}")
    log_info(f"SLURM job id: {slurm_job_id}")
    return is_cluster_run


# TODO: This is no longer used
def handle_cath_conditioning(cfg_exp) -> None:
    """Sets up dropout ratio for CATH conditioning based on global percentage."""
    if cfg_exp.training.get("fold_label_sample_ratio") is not None:
        log_info("Setting fold label dropout rate based on fold_label_sample_ratio")
        (
            cfg_exp.training.mask_T_prob,
            cfg_exp.training.mask_A_prob,
            cfg_exp.training.mask_C_prob,
        ) = transform_global_percentage_to_mask_dropout(cfg_exp.training.fold_label_sample_ratio)
        log_info(
            "Set mask_T_prob: %.3f, mask_A_prob: %.3f, mask_C_prob: %.3f"
            % (
                cfg_exp.training.mask_T_prob,
                cfg_exp.training.mask_A_prob,
                cfg_exp.training.mask_C_prob,
            )
        )
    return cfg_exp


def get_run_dirs(cfg_exp) -> tuple[str, str, str]:
    """Get root directory for run and directory to store checkpoints."""
    run_name = cfg_exp.run_name
    log_info(f"Job name: {run_name}")
    root_run = os.path.join(".", "store", run_name)  # Everything stored in ./store/<run_id>
    log_info(f"Root run: {root_run}")

    ckpt_path_store = os.path.join(root_run, "checkpoints")  # Checkpoints in ./store/run_id/checkpoints/<ckpt-file>
    log_info(f"Checkpoints directory: {ckpt_path_store}")
    return run_name, root_run, ckpt_path_store


def initialize_callbacks(cfg_exp) -> list:
    """Initializes general training callbacks."""
    callbacks = [SeedCallback()]  # , UnusedParametersCallback()]  # Different devices will be assigend different seeds

    # Gradient and weight stats thoughout training, possibly skip updates with nan in grad
    if cfg_exp.opt.grad_and_weight_analysis:
        callbacks.append(GradAndWeightAnalysisCallback())
    if cfg_exp.opt.skip_nan_grad:
        callbacks.append(SkipNanGradCallback())

    callbacks.append(LogEpochTimeCallback())
    callbacks.append(LogSetpTimeCallback())

    log_info(f"Using EMA with decay {cfg_exp.ema.decay}")
    callbacks.append(EMA(**cfg_exp.ema))
    return callbacks


def get_training_precision(cfg_exp, is_cluster_run: bool) -> str:
    """Gets and sets correct training precision."""
    precision = "32"
    if not cfg_exp.force_precision_f32:
        log_info("Using mixed precision")
        torch.set_float32_matmul_precision("medium")
        # bf16 wherever the GPU supports it, not only on the cluster.  fp16
        # brings a GradScaler, and with `skip_nan_grad` the optimiser can be
        # stepped on an iteration the scaler never scaled, which fails as
        # "No inf checks were recorded for this optimizer" -- on the first
        # step, so the run dies at once rather than degrading.  bf16 needs no
        # scaler, and every probe this recipe is compared against ran bf16, so
        # matching it also keeps the numbers comparable.
        if is_cluster_run or (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
            precision = "bf16-mixed"
        else:
            precision = "16"
    else:
        torch.set_float32_matmul_precision("high")
    return precision


def load_data_module(cfg_exp, is_cluster_run: bool) -> tuple:
    """Loads data config and creates corresponding datamodule.

    Supports two patterns:
    1. Unified datamodule (Lightning): config has 'datamodule' key
    2. Atomworks config: config has 'train' key with atomworks dataset definitions
    """
    num_cpus = cfg_exp.hardware.ncpus_per_task_train_
    log_info(f"Number of CPUs per task used (will be used for number dataloader number of workers): {num_cpus}")
    cfg_data = cfg_exp.dataset

    # Check for unified/Lightning datamodule pattern
    if hasattr(cfg_data, "datamodule"):
        # Overwrite number of workers
        if hasattr(cfg_data.datamodule, "num_workers"):
            cfg_data.datamodule.num_workers = num_cpus
        log_info(f"Data config {cfg_data}")

        # Instantiate the datamodule
        datamodule = hydra.utils.instantiate(cfg_data.datamodule)

        # Add validation loader if supported
        if hasattr(datamodule, "add_validation_dataloader") and hasattr(cfg_exp, "generation"):
            cfg_exp_val_data = cfg_exp.generation.dataloader
            n_replicas = cfg_exp.hardware.ngpus_per_node_ * cfg_exp.hardware.nnodes_
            datamodule.add_validation_dataloader(cfg_exp_val_data, n_replicas=n_replicas)

        return cfg_data, datamodule

    # Check for atomworks train config pattern
    elif hasattr(cfg_data, "train"):
        from proteinfoundation.datasets.atomworks_utils import (
            recursively_instantiate_datasets_and_samplers,
            simple_dataloader,
        )

        log_info(f"Data config {cfg_data}")

        # Instantiate datasets and samplers
        dataset_and_sampler = recursively_instantiate_datasets_and_samplers(cfg_data.train)

        # Create dataloader
        train_loader = simple_dataloader(
            dataset=dataset_and_sampler["dataset"],
            loader_cfg=cfg_exp.dataloader["train"],
        )

        # Return a simple namespace-like object that has train_dataloader
        class AtomworksDataModule:
            def __init__(self, train_loader):
                self._train_loader = train_loader

            def train_dataloader(self):
                return self._train_loader

            def val_dataloader(self):
                return None

        datamodule = AtomworksDataModule(train_loader)
        return cfg_data, datamodule

    else:
        raise ValueError(
            "Dataset config must have either 'datamodule' key (for unified/Lightning pattern) "
            "or 'train' key (for atomworks pattern). "
            f"Found keys: {list(cfg_data.keys())}"
        )


def _splice_pretrained_weights(
    model_state_dict: dict,
    ckpt_state_dict: dict,
    # Skip concat_pair_factory entirely - architecture changes too much between versions
    skip_prefixes: tuple[str, ...] = ("nn.concat_pair_factory",),
    # Prefixes whose linear_out* weights may change input dim (e.g., adding conditioning features).
    # Any key matching "<prefix>.linear_out*.weight" will be resized on shape mismatch.
    # Covers v1 (single linear_out) and v2 (linear_out, linear_out_ligand, linear_out_target).
    resizable_prefixes: tuple[str, ...] = (
        "nn.init_repr_factory",
        "nn.cond_factory",
        "nn.pair_repr_builder.init_repr_factory",
        "nn.concat_factory",
    ),
) -> dict:
    """Splice pre-trained weights into a model with potentially different dimensions.

    For resizable keys with shape mismatches: truncates if ckpt is larger,
    zero-pads if model is larger. Skips keys matching skip_prefixes entirely.
    Keys not in resizable_keys with shape mismatches will be silently dropped
    by load_state_dict(strict=False).

    In summary: You only need to resize weights whose input dimension changes due
    to the feature concatenation (the linear_out projections). We skip the concat
    factories themselves as they are either brand new (handled by strict=False)
    or architecturally different (handled by skip_prefixes).

    Args:
        model_state_dict: Current model state dict.
        ckpt_state_dict: Pre-trained checkpoint state dict.
        skip_prefixes: Key prefixes to skip entirely (all weights under prefix).
        resizable_keys: Keys where shape mismatch is handled by truncation/zero-padding.

    Returns:
        Spliced state dict ready for model.load_state_dict(strict=False).
    """

    def _is_resizable(key: str) -> bool:
        """Check if key is a linear_out* weight under a resizable prefix."""
        return any(
            key.startswith(prefix) and "linear_out" in key and key.endswith(".weight") for prefix in resizable_prefixes
        )

    state_dict = {}
    for k, v in ckpt_state_dict.items():
        if any(k.startswith(prefix) for prefix in skip_prefixes):
            continue
        if _is_resizable(k) and k in model_state_dict and model_state_dict[k].shape != v.shape:
            dim_now = model_state_dict[k].shape[-1]
            dim_pre = v.shape[-1]
            if dim_pre > dim_now:
                state_dict[k] = v[..., :dim_now]  # example if we want to remove the chain idx seq feat
            else:  # if the pre-trained ckpt is smaller, we zero-pad the model weights. Cannot be == due to if shape check above
                state_dict[k] = torch.zeros_like(model_state_dict[k])
                state_dict[k][..., :dim_pre] = v
        else:
            state_dict[k] = v
    return state_dict


def get_model_n_ckpt_resume(cfg_exp, ckpt_path_store: str) -> tuple[Proteina, str | None]:
    """Loads model and checkpoint for training.

    Handles pre-trained checkpoint loading (with weight splicing for shape mismatches),
    LoRA layer replacement, and training resumption from last checkpoint.
    """
    model = Proteina(cfg_exp)

    # get last ckpt if needs to resume training from there
    last_ckpt_name = fetch_last_ckpt(ckpt_path_store)
    last_ckpt_path = os.path.join(ckpt_path_store, last_ckpt_name) if last_ckpt_name is not None else None
    log_info(f"Last checkpoint: {last_ckpt_path}")

    # If LoRA is turned on, replace Linear with LoRA layers
    if cfg_exp.get("lora") and cfg_exp.lora.get("r"):
        replace_lora_layers(
            model,
            cfg_exp.lora.r,
            cfg_exp.lora.lora_alpha,
            cfg_exp.lora.lora_dropout,
            cfg_exp.lora.get("exclude_keys", ()),
        )
        lora.mark_only_lora_as_trainable(model, bias=cfg_exp.lora.train_bias)

    # If this is the first run for fine-tuning, load pre-trained checkpoint and don't load optimizer states
    pretrain_ckpt_path = cfg_exp.get("pretrain_ckpt_path", None)
    if last_ckpt_path is None and pretrain_ckpt_path is not None:
        if not os.path.exists(pretrain_ckpt_path):
            raise FileNotFoundError(f"Pre-trained checkpoint not found: {pretrain_ckpt_path}")
        log_info(f"Loading from pre-trained checkpoint path {pretrain_ckpt_path}")
        ckpt = torch.load(pretrain_ckpt_path, map_location="cpu", weights_only=False)
        # `skip_prefixes` defaults to dropping nn.concat_pair_factory, whose
        # architecture has changed between versions.  When the shapes DO match,
        # dropping it leaves a randomly initialised projection -- and under LoRA
        # that projection is frozen (only lora_* params train), so it would feed
        # noise into the pair representation for the whole run with nothing to
        # correct it.  A recipe whose nn config matches its checkpoint should
        # therefore set `pretrain_splice_skip_prefixes: []`.
        splice_kwargs = {}
        skip_prefixes = cfg_exp.get("pretrain_splice_skip_prefixes", None)
        if skip_prefixes is not None:
            splice_kwargs["skip_prefixes"] = tuple(skip_prefixes)
            log_info(f"Splicing pre-trained weights with skip_prefixes={tuple(skip_prefixes)}")
        state_dict = _splice_pretrained_weights(model.state_dict(), ckpt["state_dict"], **splice_kwargs)
        model.load_state_dict(state_dict, strict=False)

    # If not resuming from `last` ckpt training set seed
    if last_ckpt_path is None:
        log_info(f"Seeding everything to seed {cfg_exp.seed}")
        L.seed_everything(cfg_exp.seed)

    # # OPTIMIZATION: Remove decoder from autoencoder during training (only encoder needed)
    # if model.autoencoder is not None:
    #     log_info(
    #         "Removing autoencoder decoder during training to save memory (encoder only needed)"
    #     )
    #     del model.autoencoder.decoder
    #     model.autoencoder.decoder = None
    #     # Force garbage collection to free memory immediately
    #     import gc

    #     gc.collect()
    #     torch.cuda.empty_cache() if torch.cuda.is_available() else None

    return model, last_ckpt_path


def setup_ckpt(cfg_exp, ckpt_path_store: str) -> list:
    """Creates checkpointing callbacks and directory to store checkpoints."""
    args_ckpt_last = {
        "dirpath": ckpt_path_store,
        "save_weights_only": False,
        "filename": "ignore",
        "every_n_train_steps": cfg_exp.log.last_ckpt_every_n_steps,
        "save_last": True,
    }
    args_ckpt = {
        "dirpath": ckpt_path_store,
        "save_last": False,
        "save_weights_only": False,
        "filename": "chk_{epoch:08d}_{step:012d}",
        "every_n_train_steps": cfg_exp.log.checkpoint_every_n_steps,
        "monitor": "train_loss",
        "save_top_k": 10000,
        "mode": "min",
    }
    checkpoint_callback = EmaModelCheckpoint(**args_ckpt)
    checkpoint_callback_last = EmaModelCheckpoint(**args_ckpt_last)

    create_dir(ckpt_path_store, parents=True, exist_ok=True)
    return [checkpoint_callback, checkpoint_callback_last]


@rank_zero_only
def store_n_log_configs(cfg_exp, cfg_data, run_name: str, ckpt_path_store: str, wandb_logger) -> None:
    """Stores config files locally and logs them to wandb run."""

    def store_n_log_config(cfg, cfg_path, wandb_logger):
        with open(cfg_path, "w") as f:
            cfg_aux = OmegaConf.to_container(cfg, resolve=True)
            json.dump(cfg_aux, f, indent=4, sort_keys=True)

        if wandb_logger is not None:
            artifact = wandb.Artifact(f"config_files_{run_name}", type="config")
            artifact.add_file(cfg_path)
            wandb_logger.experiment.log_artifact(artifact)

    cfg_exp_file = os.path.join(ckpt_path_store, f"exp_config_{run_name}.json")
    cfg_data_file = os.path.join(ckpt_path_store, f"data_config_{run_name}.json")

    store_n_log_config(cfg_exp, cfg_exp_file, wandb_logger)
    store_n_log_config(cfg_data, cfg_data_file, wandb_logger)


def _git_state() -> dict:
    """Commit, branch and whether the tree was dirty when the run started.

    A run whose code cannot be identified cannot be reproduced, and a dirty
    tree is the common case during development -- recording it is what stops a
    result being attributed to a commit that does not contain it.
    """
    import subprocess

    def _run(*args):
        try:
            return subprocess.run(args, capture_output=True, text=True,
                                  timeout=10).stdout.strip()
        except Exception:
            return ""

    sha = _run("git", "rev-parse", "--short", "HEAD")
    return {
        "git_sha": sha or None,
        "git_branch": _run("git", "rev-parse", "--abbrev-ref", "HEAD") or None,
        "git_dirty": bool(_run("git", "status", "--porcelain")) if sha else None,
    }


def _split_facts(cfg_exp) -> dict:
    """Sizes and provenance of the data this run actually reads.

    These are the first things anyone asks of an old run -- how much data, how
    many independent antigens, which snapshot -- and none of them can be read
    off the config, which records paths rather than contents.  Antigen groups
    matter more than row count here: the cluster sampler draws one example per
    group per epoch, so groups, not rows, set the effective epoch.
    """
    out = {}
    try:
        import pandas as pd

        dm = cfg_exp.dataset.datamodule
        for split, key in (("train", "metadata_file"), ("val", "val_metadata_file")):
            path = dm.get(key, None)
            if not path or not os.path.exists(path):
                continue
            cols = ["example_id", "ig_type", "antigen_group"]
            df = pd.read_parquet(path)
            df = df[[c for c in cols if c in df.columns]]
            out[f"data/n_{split}"] = len(df)
            if "antigen_group" in df.columns:
                out[f"data/n_{split}_antigen_groups"] = int(df.antigen_group.nunique())
            if "ig_type" in df.columns:
                for t, n in df.ig_type.value_counts().items():
                    out[f"data/n_{split}_{t}"] = int(n)
        train_path = str(dm.get("metadata_file", "") or "")
        out["data/dir"] = os.path.dirname(train_path) or None
        # A snapshot is immutable; the live corpus is not, and a run reading
        # the live corpus can have its inputs change underneath it.
        out["data/is_snapshot"] = bool(train_path) and "/runs/" in train_path
    except Exception as exc:  # pragma: no cover - never block a run on metadata
        out["data/facts_error"] = str(exc)[:120]
    return out


def _run_notes(cfg_exp, facts: dict, git: dict, precision: str) -> str:
    """A few lines saying what this run is and what makes it different.

    Written from the config rather than by hand so it cannot drift from what
    actually ran.
    """
    dm = cfg_exp.dataset.datamodule
    opt = cfg_exp.opt
    hotspots = any("ContactTransform" in str(t.get("_target_", ""))
                   for t in dm.get("atom37_transforms", []))
    n_tr = facts.get("data/n_train", "?")
    n_va = facts.get("data/n_val", "?")
    n_gr = facts.get("data/n_train_antigen_groups", "?")
    steps = opt.get("max_steps", -1)
    lines = [
        f"Framework-conditioned antibody Fv fine-tune, LoRA r={cfg_exp.lora.r} "
        f"alpha={cfg_exp.lora.lora_alpha} on a frozen {os.path.basename(str(cfg_exp.pretrain_ckpt_path))}.",
        f"Data: {n_tr} train / {n_va} val, {n_gr} antigen groups in train "
        f"({'snapshot' if facts.get('data/is_snapshot') else 'LIVE corpus, may change mid-run'}) "
        f"from {facts.get('data/dir')}.",
        f"Conditioning: framework on (dropout {cfg_exp.nn.get('framework_dropout_prob')}), "
        f"epitope hotspots {'on' if hotspots else 'OFF'}, antigen as target conditioning.",
        f"Schedule: {'unbounded' if steps in (-1, None) else f'{steps} steps'} at lr {opt.lr}, "
        f"batch {dm.get('batch_size')}, {precision}, validating every "
        f"{opt.get('val_check_interval')} steps on the held-out loss.",
        f"Code: {git.get('git_branch')}@{git.get('git_sha')}"
        f"{' (dirty tree)' if git.get('git_dirty') else ''}.",
    ]
    return "\n".join(lines)


def _run_tags(cfg_exp, facts: dict, precision: str) -> list:
    """Short, filterable facts -- the axes runs are actually compared along."""
    dm = cfg_exp.dataset.datamodule
    hotspots = any("ContactTransform" in str(t.get("_target_", ""))
                   for t in dm.get("atom37_transforms", []))
    steps = cfg_exp.opt.get("max_steps", -1)
    n_tr = facts.get("data/n_train")
    tags = [
        "antibody_fv",
        f"lora_r{cfg_exp.lora.r}",
        "hotspots" if hotspots else "no_hotspots",
        f"fw_dropout_{cfg_exp.nn.get('framework_dropout_prob')}",
        precision,
    ]
    if n_tr:
        # Bucketed, so runs group together instead of each run minting
        # its own unique tag.
        tags.append(f"train_{'%.1fk' % (n_tr / 1000) if n_tr >= 1000 else n_tr}")
    if steps not in (-1, None):
        tags.append(f"steps_{steps // 1000}k" if steps >= 1000 else f"steps_{steps}")
    if facts.get("data/is_snapshot"):
        tags.append("snapshot")
    return tags


class BestValTracker(L.Callback):
    """Record the best held-out loss and where it happened.

    Without this a finished run reports only its LAST validation, which for an
    overfitting run is its worst: the 125-example run ended at val 4.75 having
    bottomed at 3.47 thirteen thousand steps earlier, and the checkpoint worth
    evaluating was the one next to the minimum, not the one at the end.
    Knowing the minimum and its step is what makes that recoverable.
    """

    def __init__(self):
        self.best = float("inf")
        self.best_step = None
        self.last = float("nan")

    def on_validation_epoch_end(self, trainer, pl_module):
        v = trainer.callback_metrics.get("val/loss")
        if v is None:
            return
        v = float(v)
        self.last = v
        if v < self.best:
            self.best, self.best_step = v, int(trainer.global_step)
        if trainer.logger is not None and hasattr(trainer.logger, "experiment"):
            try:
                trainer.logger.experiment.summary["val/best_loss"] = self.best
                trainer.logger.experiment.summary["val/best_step"] = self.best_step
                trainer.logger.experiment.summary["val/last_loss"] = v
                # How far past its own best the run has drifted: the plainest
                # single number for "this is now overfitting".
                trainer.logger.experiment.summary["val/drift_from_best"] = v - self.best
            except Exception:
                pass


def _scrub_wandb_placeholders() -> None:
    """Drop the `.env` wandb placeholders so a long run is actually logged.

    `.env_example` ships `WANDB_API_KEY` and `WANDB_ENTITY` as placeholders,
    and `load_dotenv()` injects them into the environment where they take
    precedence over a working `~/.netrc` credential.  Both fail late rather
    than loudly: a short key is refused at `wandb.init`, and a bad entity is
    ACCEPTED at init and only fails on upload -- after the run has done its
    work.  With `log.wandb_entity: null` the entity comes from the
    environment, so the placeholder is what a training run would use.

    `script_utils/exp_logging.py` does the same for the probe scripts; the
    logic is duplicated rather than imported because `src/` does not depend on
    `script_utils/`.
    """
    key = os.environ.get("WANDB_API_KEY", "")
    if key and len(key) < 40:
        os.environ.pop("WANDB_API_KEY", None)
        log_info(f"wandb: ignoring the placeholder WANDB_API_KEY from .env ({len(key)} "
                 "chars, needs 40+); falling back to ~/.netrc")
    ent = os.environ.get("WANDB_ENTITY", "")
    if ent.startswith("YOUR_") or ent.upper() in ("CHANGEME", "TODO", "NONE", "NULL"):
        os.environ.pop("WANDB_ENTITY", None)
        log_info(f"wandb: ignoring the placeholder WANDB_ENTITY from .env ({ent}); "
                 "using the account default")


@hydra.main(
    version_base=None,
    config_path="../../configs",
    config_name="training_local_latents",
)
def main(cfg_exp) -> None:
    load_dotenv()
    _scrub_wandb_placeholders()
    log_info(f"Name of config being used: {HydraConfig.get().job.config_name}")

    is_cluster_run = check_cluster()
    nolog = cfg_exp.get("nolog", False)  # To use do `python proteinfoundation/train.py +nolog=true`
    single = cfg_exp.get("single", False)
    show_prog_bar = cfg_exp.get("show_prog_bar", False)
    if not is_cluster_run or single:
        # Rewrite number of GPUs and nodes for local runs or if single flag is used
        cfg_exp.hardware.ngpus_per_node_ = 1
        cfg_exp.hardware.nnodes_ = 1
        cfg_exp.run_name = cfg_exp.run_name + "_local"
    log_info(f"Exp config {cfg_exp}")

    run_name, root_run, ckpt_path_store = get_run_dirs(cfg_exp)
    callbacks = initialize_callbacks(cfg_exp)

    # logger
    wandb_logger = None
    if cfg_exp.log.log_wandb and not nolog:
        wandb_project = cfg_exp.log.wandb_project
        wandb_id = run_name
        wandb_entity = cfg_exp.log.get("wandb_entity", None)
        logger.info(f"Using WandB logger with project={wandb_project}, run name={wandb_id}, entity={wandb_entity}")
        # Derived, not hand-written: a run has to be interpretable months
        # later without the terminal it was launched from, and anything typed
        # by hand drifts from what actually ran.
        _precision = get_training_precision(cfg_exp, is_cluster_run)
        _facts = _split_facts(cfg_exp)
        _git = _git_state()
        wandb_logger = WandbLogger(
            project=wandb_project,
            id=run_name,
            entity=wandb_entity,
            notes=_run_notes(cfg_exp, _facts, _git, _precision),
            tags=_run_tags(cfg_exp, _facts, _precision),
            group=cfg_exp.log.get("wandb_group", "antibody_fv_train"),
        )
        wandb_logger.experiment.config.update(
            {**_facts, **_git, "precision": _precision}, allow_val_change=True)

    Trainer = L.Trainer

    cfg_data, datamodule = load_data_module(cfg_exp, is_cluster_run)

    # checkpoints
    if cfg_exp.log.checkpoint:  # and not nolog:
        ckpt_callbacks = setup_ckpt(cfg_exp, ckpt_path_store)
        callbacks += ckpt_callbacks
        store_n_log_configs(cfg_exp, cfg_data, run_name, ckpt_path_store, wandb_logger)

    # Train
    plugins = [SLURMEnvironment(auto_requeue=True)] if is_cluster_run else []
    # show_prog_bar = args.show_prog_bar or not is_cluster_run
    show_prog_bar = show_prog_bar or not is_cluster_run
    trainer = Trainer(
        max_epochs=cfg_exp.opt.max_epochs,
        # A step budget, which is how a bounded run is actually specified: with
        # max_epochs alone the length depends on the epoch size, and the epoch
        # size depends on the cluster-balanced sampler rather than on the
        # number of examples.  -1 leaves it unlimited, as before.
        max_steps=cfg_exp.opt.get("max_steps", -1),
        accelerator=cfg_exp.hardware.accelerator,
        devices=cfg_exp.hardware.ngpus_per_node_,  # This is number of gpus per node, not total
        num_nodes=cfg_exp.hardware.nnodes_,
        callbacks=callbacks,
        logger=wandb_logger,
        log_every_n_steps=cfg_exp.log.log_every_n_steps,
        default_root_dir=root_run,
        check_val_every_n_epoch=None,  # Leave like this
        val_check_interval=cfg_exp.opt.val_check_interval,
        strategy=cfg_exp.opt.dist_strategy,
        enable_progress_bar=show_prog_bar,
        plugins=plugins,
        limit_val_batches=100,
        accumulate_grad_batches=cfg_exp.opt.accumulate_grad_batches,
        num_sanity_val_steps=0,
        precision=get_training_precision(cfg_exp, is_cluster_run),
        gradient_clip_algorithm="norm",
        gradient_clip_val=1.0,
        limit_train_batches=cfg_exp.opt.get("limit_train_batches", None),
        # A datamodule that supplies its own sampler (e.g. cluster-balanced
        # sampling) must keep it: Lightning otherwise replaces it with a
        # DistributedSampler under DDP and the custom sampling is silently
        # discarded.  Such a sampler is responsible for its own rank
        # partitioning.
        use_distributed_sampler=not getattr(datamodule, "uses_custom_sampler", False),
    )
    # Create model, warm-up or last ckpt
    best_val = BestValTracker()
    callbacks.append(best_val)
    model, resume_ckpt_path = get_model_n_ckpt_resume(cfg_exp, ckpt_path_store)
    if wandb_logger is not None:
        # Logged against the data size, because the ratio between them is what
        # decides whether a run can overfit -- 10.8M trainable against 125
        # examples did, badly, and that is not visible from either number
        # alone.
        n_train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in model.parameters())
        wandb_logger.experiment.config.update(
            {"trainable_params": n_train_params, "total_params": n_total,
             "frozen_params": n_total - n_train_params,
             "resumed_from": resume_ckpt_path},
            allow_val_change=True)
    trainer.fit(model, datamodule, ckpt_path=resume_ckpt_path)

    # Write the outcome into the run's own notes.  A run that records only its
    # inputs leaves the next reader to re-derive what happened from curves;
    # this states it, including the unflattering version.
    if wandb_logger is not None and best_val.best_step is not None:
        try:
            train_last = trainer.callback_metrics.get("train_loss_epoch")
            train_last = float(train_last) if train_last is not None else float("nan")
            drift = best_val.last - best_val.best
            if best_val.best_step >= int(0.9 * max(trainer.global_step, 1)):
                verdict = ("val was still improving at the end, so more steps "
                           "may help")
            else:
                verdict = (
                    f"val bottomed at step {best_val.best_step} of "
                    f"{trainer.global_step} and ended {drift:+.3f} above its best, "
                    "which is overfitting rather than divergence -- more DATA, "
                    "not more steps"
                )
            outcome = (
                f"\n\nOutcome: best val/loss {best_val.best:.3f} at step "
                f"{best_val.best_step}; final train_loss_epoch {train_last:.3f}. "
                f"{verdict}. Evaluate the checkpoint nearest step "
                f"{best_val.best_step}, not the last one."
            )
            run = wandb_logger.experiment
            run.notes = (run.notes or "") + outcome
            log_info(outcome.strip())
        except Exception as exc:
            log_info(f"could not write outcome to wandb notes: {exc}")


if __name__ == "__main__":
    main()
