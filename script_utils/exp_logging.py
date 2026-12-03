"""One wandb run per probe script, or a no-op when wandb is not available.

The training path already logs through `WandbLogger` (`train.py:398`), but the
probe scripts -- the ablations and the overfits -- print to stdout and are then
only recoverable from a terminal scrollback or a nohup log.  Those are the runs
whose numbers end up in the design doc, so they are exactly the ones that need
to be comparable across configurations weeks apart.

Degrading to a no-op rather than raising is deliberate: a probe that dies
because wandb is unreachable has lost a GPU-hour of real work for a logging
problem.  `EXP_WANDB=0` disables it outright.

Usage:

    from script_utils.exp_logging import ExpRun

    with ExpRun("overfit", config={"steps": 800, "lr": 2e-4}, tags=["offset"]) as run:
        run.log({"train/loss": 0.4}, step=i)
        run.summary({"after/cent_d": 22.83})
        run.table("metrics", rows, columns=[...])
"""

from __future__ import annotations

import os
from typing import Any, Iterable, Mapping, Sequence

# Both the project default and the entity come from the same place the real
# training recipe reads them, so a probe lands beside the runs it informs.
DEFAULT_PROJECT = os.environ.get("EXP_WANDB_PROJECT", "pfm_antibody_fv")


class ExpRun:
    """A wandb run that is safe to use when wandb is absent or unconfigured."""

    def __init__(
        self,
        name: str,
        config: Mapping[str, Any] | None = None,
        tags: Sequence[str] | None = None,
        project: str | None = None,
        group: str | None = None,
        notes: str | None = None,
    ):
        self.run = None
        self.name = name
        self._why_off: str | None = None

        if os.environ.get("EXP_WANDB", "1") in ("0", "false", "False", "no"):
            self._why_off = "EXP_WANDB=0"
            return
        try:
            import wandb
        except Exception as exc:  # pragma: no cover - import-time environment
            self._why_off = f"wandb import failed ({exc})"
            return
        # .env ships a placeholder WANDB_API_KEY, and importing proteinfoundation
        # calls load_dotenv (train.py:374), which injects it into the process
        # environment where it OVERRIDES a perfectly good ~/.netrc credential.
        # wandb then refuses with "API key must have 40+ characters".  A key
        # that cannot be real is worse than no key, so drop it and let wandb
        # fall back to netrc.
        key = os.environ.get("WANDB_API_KEY", "")
        if key and len(key) < 40:
            os.environ.pop("WANDB_API_KEY", None)
            print("wandb: ignoring the placeholder WANDB_API_KEY in .env "
                  f"({len(key)} chars, needs 40+); falling back to ~/.netrc")
            key = ""
        # Same for WANDB_ENTITY, whose placeholder is literally
        # "YOUR_WANDB_ENTITY".  wandb accepts it at init and then fails the
        # upload with "entity YOUR_WANDB_ENTITY not found", which costs the run.
        ent = os.environ.get("WANDB_ENTITY", "")
        if ent.startswith("YOUR_") or ent.upper() in ("CHANGEME", "TODO", "NONE", "NULL"):
            os.environ.pop("WANDB_ENTITY", None)
            print(f"wandb: ignoring the placeholder WANDB_ENTITY in .env ({ent}); "
                  "using the account default")

        if not (key or os.path.exists(os.path.expanduser("~/.netrc"))):
            self._why_off = "no usable WANDB_API_KEY and no ~/.netrc"
            return

        try:
            self.run = wandb.init(
                project=project or DEFAULT_PROJECT,
                name=name,
                group=group,
                tags=list(tags) if tags else None,
                notes=notes,
                config=dict(config or {}),
                # Probes are driven from a terminal; a hang waiting on wandb is
                # worse than losing the log.
                settings=wandb.Settings(init_timeout=60),
            )
            self._wandb = wandb
        except Exception as exc:
            self._why_off = f"wandb.init failed ({exc})"
            self.run = None

    # -- context manager -----------------------------------------------------

    def __enter__(self) -> "ExpRun":
        print(f"wandb: {self.url}" if self.run is not None
              else f"wandb: off ({self._why_off}); metrics go to stdout only")
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if self.run is not None:
            # exit_code non-zero marks the run crashed in the UI, so a failed
            # probe is not mistaken for a result.
            self.run.finish(exit_code=0 if exc_type is None else 1)
        return False

    # -- logging -------------------------------------------------------------

    @property
    def url(self) -> str:
        return getattr(self.run, "url", "") or ""

    def log(self, data: Mapping[str, Any], step: int | None = None) -> None:
        if self.run is None:
            return
        try:
            self.run.log(dict(data), step=step)
        except Exception:
            pass

    def summary(self, data: Mapping[str, Any]) -> None:
        """Final scalars, which are what the run table sorts and compares on."""
        if self.run is None:
            return
        try:
            for k, v in data.items():
                self.run.summary[k] = v
        except Exception:
            pass

    def table(self, name: str, rows: Iterable[Sequence[Any]], columns: Sequence[str]) -> None:
        if self.run is None:
            return
        try:
            self.run.log({name: self._wandb.Table(columns=list(columns), data=[list(r) for r in rows])})
        except Exception:
            pass

    def artifact_dir(self, name: str, path: str, type_: str = "structures") -> None:
        """Upload a directory -- the generated PDBs, typically."""
        if self.run is None or not os.path.isdir(path):
            return
        try:
            art = self._wandb.Artifact(name, type=type_)
            art.add_dir(path)
            self.run.log_artifact(art)
        except Exception:
            pass
