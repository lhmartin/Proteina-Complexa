"""Build parameters and on-disk layout for the antibody dataset.

Every curation threshold lives here rather than inline in a stage, so that the
manifest can record the exact configuration a build ran under and a re-run with
a changed filter is a config edit rather than a code edit.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

SABDAB_API = "https://sabdab.opig.stats.ox.ac.uk/api"
RCSB_GRAPHQL = "https://data.rcsb.org/graphql"
RCSB_FILES = "https://files.rcsb.org/download"

# A generic client name: never identify the user to an external service.
USER_AGENT = "complexa-abdata/0.1"

# SAbDab `type` -> our ig_type.  SD-H is the nanobody/VHH class; VNAR (shark
# IgNAR) and SD-L (single light domain) are separate single-domain families and
# are kept distinguishable rather than folded into vhh.
IG_TYPE_FROM_SABDAB = {
    "SD-H": "vhh",
    "VNAR": "vnar",
    "SD-L": "sd_l",
    "FV": "paired_fv",
    "FAB": "paired_fv",
    "FAB+FC": "paired_fv",
}

# Antigen types we accept, applied per pipe-delimited element.  Haptens, sugars,
# ions and nucleic acids belong on the ligand path.
ANTIGEN_TYPES_KEPT = ("PROTEIN", "PEPTIDE")

# `chainsharing_construct` values that are dropped.  SCFV is deliberately NOT
# here: one chain carrying two variable domains is exactly the scFv case, which
# is admitted with the linker discarded.  Diabodies and the bispecific formats
# put two *different* specificities on shared chains, which the VH=0/VL=1
# encoding of `framework_chain` cannot express.
CHAIN_SHARING_DROPPED = ("DIABODY", "CODV", "SCDB", "DVD", "OTHER")

# Entries pinned into the slice so it connects to the probe scripts and
# autoencoder reconstruction tests that already use them.
#
# 12e8 is deliberately absent despite being one of those five: both its
# antibody instances have an empty antigen_chain, so it is an unbound Fab and
# cannot appear in a bound-complex dataset.  It remains the reference case for
# the insertion-code collision (14 residues colliding on (chain_id, res_id),
# in CDR-H3 and H82) that motivates sequential renumbering in stage 6.
PINNED_PDB_IDS = ("1a2y", "1bj1", "1n8z", "4hkx")

# IMGT variable-domain span used to trim constant domains off the antibody.
# Mirrors atomworks.ml.utils.antibody.VARIABLE_DOMAIN_IMGT_RANGE.
VARIABLE_DOMAIN_IMGT_RANGE = (1, 128)


@dataclass
class BuildConfig:
    """One antibody dataset build."""

    # ---- layout -------------------------------------------------------------
    root: Path = field(default_factory=lambda: Path(
        os.environ.get("DATA_PATH", "data")) / "abdata")

    # ---- entry-level curation ----------------------------------------------
    # The corpus-wide ceiling.  AbData admits low-resolution structures into
    # TRAINING and holds the strict ceiling for evaluation only, on the
    # reasoning that a 6 A backbone is still a true backbone and a flow model
    # learns the fold from it, while a number you report has to come from a
    # structure you trust.  Setting max_resolution above eval_max_resolution
    # reproduces that: everything up to max_resolution can be trained on, and
    # only examples at or below eval_max_resolution are eligible for val/test.
    max_resolution: float = 3.5
    require_resolution: bool = True        # drop entries with no resolution
    require_heavy_chain: bool = True
    require_antigen: bool = True           # bound, not apo
    antigen_types_kept: tuple[str, ...] = ANTIGEN_TYPES_KEPT
    ig_types_kept: tuple[str, ...] = ("vhh", "paired_fv")
    allow_scfv: bool = True
    methods_kept: tuple[str, ...] = ("XRAY", "ELECTRON_MICROSCOPY")

    # ---- slice -------------------------------------------------------------
    # The first build is a proving slice, not the corpus.  slice_size=None
    # takes everything that survives curation.
    slice_size: int | None = 200
    pinned_pdb_ids: tuple[str, ...] = PINNED_PDB_IDS
    seed: int = 20261120

    # ---- redundancy / clustering -------------------------------------------
    # AbData's recipe (Origin-1 supplement S7.1): cluster antigens at 40%
    # sequence identity and Fvs at 100%, then keep a single example per
    # cluster-pair, chosen on resolution and interface contacts.  The same
    # antigen clusters then define the cross-split homology exclusion, which is
    # the part that makes a validation number mean anything: without it a
    # val antigen can be 95% identical to a train antigen.
    cluster_antigens: bool = True
    antigen_cluster_identity: float = 0.4
    antigen_cluster_coverage: float = 0.8
    fv_cluster_identity: float = 1.0
    fv_cluster_coverage: float = 0.8
    # mmseqs --cov-mode 1 is coverage of the target, matching the repo's own
    # `cluster_sequences` helper in proteinfoundation.utils.cluster_utils.
    cluster_cov_mode: int = 1
    # Heavy-atom distance defining an Fv/antigen contact.  Used to rank
    # examples within a cluster-pair, and to record epitope size.
    interface_contact_distance: float = 5.0
    # An Fv that does not touch its antigen is not an antibody-antigen complex:
    # 2 of the full build's 7,241 examples had zero heavy-atom contacts across
    # the interface and both survived as cluster representatives.  The epitope
    # floor is deliberately 1 rather than AbData's 5: it removes what is
    # certainly wrong without silently adopting a threshold whose effect on the
    # corpus has not been measured.
    min_interface_contacts: int = 1
    min_epitope_residues: int = 1
    # "No Fvs bound to short antigens, defined as antigens containing fewer
    # than 15 residues" (Origin-1 supplement 7.1).  0 disables it.  Not on by
    # default: this build admits PEPTIDE antigens deliberately, and the cut
    # exists so a corpus can be matched to that one rather than because a
    # 12-residue epitope is wrong.
    min_antigen_residues: int = 0
    # What "an antigen containing N residues" counts.  "deposited" is the
    # length of the antigen entity as deposited, which is the natural reading
    # of AbData's sentence and the one that makes our count comparable to
    # theirs.  "resolved" counts only the residues that have coordinates, and
    # is a much harsher cut for the same threshold: of the examples it removed
    # at 15 residues, 434 had a deposited antigen of median 218 residues of
    # which about 9 were resolved -- large, mostly-disordered antigens, not
    # short ones.  Kept selectable because "resolved" is the honest cut if what
    # you want is an antigen the model can actually see.
    antigen_length_basis: str = "deposited"   # "deposited" | "resolved"
    # "No Fvs with cysteines in CDRs", which AbData applies to validation and
    # test only.  A free cysteine in a CDR is a developability liability, so
    # excluding it from the hold-out measures the model on antibodies anyone
    # would actually make; it is deliberately NOT applied to training, where
    # such structures are still real data.
    exclude_cdr_cysteines_from_eval: bool = False
    # AbData's own interface floor: buried surface area >= 500 A^2, which is
    # the cut that separates a real epitope from a crystal-packing contact that
    # a contact count alone lets through.  Computed with biotite's
    # Shrake-Rupley SASA over the written structure as
    # (SASA(Fv) + SASA(antigen) - SASA(complex)) / 2, so it is the area buried
    # on one side of the interface, which is the convention AbData's number is
    # quoted in.  freesasa is installed but its reader mis-parses the mmCIF
    # this build writes (it shifts the atom-name column and assigns radius 0),
    # so biotite is used instead.  0 disables the filter.
    min_bsa_angstrom2: float = 500.0
    # Residues outside the standard 20 amino acids.  The model one-hots 20
    # classes and the loader encodes anything it cannot map as UNK = 21, so a
    # single such residue is a device-side assert at training time rather than
    # a rare amino acid (see check_examples.py: one PCA in 9c7f_C_D was enough).
    # This holds for modified residues with a known parent -- SEP, TPO, MSE --
    # as much as for UNK itself, so the tolerance is zero.  196 of the full
    # build's 7,118 written examples carry at least one, all of them in the
    # antigen; no Fv has any.
    max_nonstandard_residues: int = 0
    # Drop the non-representative members of each cluster-pair.  False keeps
    # them in the parquet with `is_redundant` set, for inspection.
    dedup_by_cluster: bool = True
    # "" means: MMSEQS_EXEC from the environment, else `mmseqs` on PATH.
    mmseqs_exec: str = ""

    # ---- splits ------------------------------------------------------------
    # "cluster" splits on antigen homology groups so that no antigen cluster
    # spans two splits.  "temporal" splits on deposition date and then applies
    # the same homology exclusion in AbData's direction (filters defined on
    # train are applied to val and test).  "random" is the original slice
    # behaviour and leaks homologous antigens; it is kept only for comparison.
    split_mode: str = "cluster"            # "cluster" | "temporal" | "random"
    # Sized for the corpus, not the proving slice: 20 was 10% of a 193-example
    # slice but 0.4% of the full build's 4,562, spread over 11 antigen groups.
    # The cluster split draws whole antigen groups, so the group count matters
    # more than the example count -- a val set over few groups measures
    # generalisation to those groups and nothing else.
    n_val: int = 250
    n_test: int = 0
    # Ceiling on each held-out split as a fraction of what was built, so one
    # config serves both the proving slice and the corpus: n_val=250 against
    # the 161-example slice would otherwise leave 6 training examples.
    max_split_fraction: float = 0.1
    # split_mode="temporal" only.  The windows are half-open: an example falls
    # in val when val_from <= date < test_from, and in test when
    # test_from <= date < test_to.
    temporal_val_from: str = "2022-01-01"
    temporal_test_from: str = "2023-01-01"
    temporal_test_to: str = ""             # "" means no upper bound
    # Which PDB date the temporal split reads.  "deposit" is the leak-relevant
    # one for a pretrained model and is this build's own default.  "release"
    # exists to reproduce a published split that was defined on release dates:
    # Origin-1's AbData is specified as "complexes from PDB entries RELEASED
    # before 2024-01-01", and splitting the same corpus on deposition instead
    # would put different structures in the hold-out and make the comparison
    # meaningless.
    temporal_date_field: str = "deposit"   # "deposit" | "release"
    # Corpus cut-off: drop every example dated after this, before clustering.
    # Before, not after, because stage 7 keeps one example per cluster-pair
    # chosen on resolution: a structure released after a published dataset's
    # cut-off could otherwise win a cluster-pair and displace the one that
    # dataset actually had, so a corpus truncated afterwards is not the corpus
    # that was published.  Read with temporal_date_field.  "" disables it.
    max_corpus_date: str = ""
    # Resolution ceiling for the held-out splits, applied on top of
    # max_resolution.  Equal to it (the default) is a no-op and every example
    # is eligible; below it, val and test are drawn only from the structures
    # that clear the stricter cut and the rest stay in train.  In "cluster"
    # mode eligibility is decided per antigen GROUP, not per example, because a
    # group is never split across two splits: one low-resolution member keeps
    # its whole group in train rather than smuggling itself into val.
    eval_max_resolution: float = 3.5

    # ---- structure handling -------------------------------------------------
    trim_to_variable_domain: bool = True
    variable_domain_imgt_range: tuple[int, int] = VARIABLE_DOMAIN_IMGT_RANGE
    keep_antigen_whole: bool = True        # no epitope crop at build time
    require_fully_resolved_cdrs: bool = True
    # A variable domain missing its N-terminus is a truncated framework, and
    # framework conditioning is the point of this dataset.  49 of the full
    # build's examples carried a framework of 41-67 tokens against a normal
    # 80-88, and the cause is truncation, not disorder: their median first IMGT
    # position is 16 against 1, with comparable internal gaps.  Truncation is
    # rare (the 99th percentile domain starts at IMGT 4) and not specific to
    # nanobodies -- paired Fv has 79 such domains.  Both cuts are applied per
    # domain: where the numbering starts, and how much framework survives.
    max_domain_start_imgt: int = 5
    min_framework_residues_per_domain: int = 65
    # anarcii "accuracy" or "speed".  Accuracy is a torch model on CPU and is
    # the build's bottleneck: ~600 chains of the 200-entry slice take tens of
    # minutes, so the full corpus at ~24,000 chains would be impractical.
    # Speed mode is defensible because numbering is independently guarded --
    # the IMGT-conserved residues must carry their defined identity and the
    # North CDR spans must contain SAbDab's own loop sequences, so a bad
    # numbering is dropped rather than trusted.
    anarcii_mode: str = "accuracy"
    renumber_sequentially: bool = True     # (chain_id, res_id) must be unique

    # ---- model-side defaults recorded alongside the data -------------------
    crop_size: int = 500
    binder_max_length: int = 250
    batch_size: int = 4
    num_workers: int = 8

    # ---- runtime -----------------------------------------------------------
    n_workers_fetch: int = 8
    # Stage 6 writes each complex in its own worker process: gemmi segfaults
    # non-deterministically at corpus scale (same inputs, crash at entry 24 on
    # one run and 3,565 on the next), so an in-process loop loses the whole
    # stage to one bad draw.  A worker is retired after this many entries so no
    # process accumulates whatever state precedes the crash.
    n_workers_write: int = 8
    # Entries per pool; a fresh pool is built for each chunk, which retires
    # workers without ProcessPoolExecutor's max_tasks_per_child, whose
    # simultaneous retirement deadlocks on a uniform workload.
    write_chunk_size: int = 500
    # Stage 7 reads every written structure to measure the interface.  SASA is
    # ~0.6 s per complex against ~20 ms for the sequences and contacts, which
    # turns a 2-minute serial pass into over an hour, so the read is pooled.
    n_workers_cluster: int = 8
    force: bool = False

    # -- derived paths --------------------------------------------------------
    @property
    def cache(self) -> Path:
        return self.root / "cache"

    @property
    def cif_cache(self) -> Path:
        return self.cache / "cif"

    @property
    def structures(self) -> Path:
        return self.root / "structures"

    @property
    def sidecars(self) -> Path:
        return self.root / "sidecars"

    @property
    def parquet(self) -> Path:
        return self.root / "parquet"

    @property
    def summary_csv(self) -> Path:
        return self.cache / "sabdab_summary.csv"

    @property
    def candidates_csv(self) -> Path:
        return self.cache / "candidates.csv"

    @property
    def rcsb_csv(self) -> Path:
        return self.cache / "rcsb_metadata.csv"

    @property
    def resolved_csv(self) -> Path:
        """Stage 3 output.  Kept separate from candidates.csv so that a stage
        can always be re-run without having to re-run the stage before it."""
        return self.cache / "resolved.csv"

    @property
    def annotations_parquet(self) -> Path:
        return self.cache / "annotations.parquet"

    @property
    def clusters_parquet(self) -> Path:
        """Stage 7 output: one row per written example, with its clusters."""
        return self.cache / "clusters.parquet"

    @property
    def sidecar_parquet(self) -> Path:
        """Stage 6 output: one row per residue, with its framework/CDR role."""
        return self.sidecars / "framework_sidecar.parquet"

    @property
    def date_column(self) -> str:
        """The written-table column the date-based filters read.

        One property rather than an `f"{field}_date"` in each stage, because
        the corpus cut-off and the temporal split must agree about which date
        they mean -- a disagreement would cut the corpus on one date and
        split it on another.
        """
        return f"{self.temporal_date_field}_date"

    @property
    def cluster_work(self) -> Path:
        """Scratch directory for mmseqs inputs and outputs."""
        return self.cache / "cluster"

    def resolve_mmseqs(self) -> str:
        """The mmseqs executable: explicit, else MMSEQS_EXEC, else PATH."""
        return self.mmseqs_exec or os.environ.get("MMSEQS_EXEC") or "mmseqs"

    @property
    def manifest_json(self) -> Path:
        return self.root / "build_manifest.json"

    def __post_init__(self) -> None:
        # A root given as a string is the common case from the CLI and from
        # scripts, and every path property divides on it.
        self.root = Path(self.root)
        # Validated here rather than at the use sites, because each of these
        # is read by a different stage and one of them (antigen_length_basis)
        # was read after stage 7's SASA pass -- so a typo cost an hour of
        # measurement before it raised.  Now a bad value fails in
        # `config_from_args`, before any stage starts.
        for field, allowed in (
                ("split_mode", ("cluster", "temporal", "random")),
                ("temporal_date_field", ("deposit", "release")),
                ("antigen_length_basis", ("deposited", "resolved")),
        ):
            value = getattr(self, field)
            if value not in allowed:
                raise ValueError(
                    f"{field} must be one of {allowed}, not {value!r}")

    def mkdirs(self) -> None:
        for p in (self.cache, self.cif_cache, self.structures,
                  self.sidecars, self.parquet, self.cluster_work):
            p.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["root"] = str(self.root)
        return d


# "flag not given" must be distinguishable from "flag given as None", because
# slice_size=None is the meaningful value that takes the whole corpus.  With
# None as the argparse default, `--slice-size none` was silently ignored and the
# build quietly produced a 200-entry slice instead.
UNSET = object()


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Expose every BuildConfig field as a flag, so defaults are overridable."""
    defaults = BuildConfig()
    for f in dataclasses.fields(defaults):
        value = getattr(defaults, f.name)
        flag = "--" + f.name.replace("_", "-")
        if f.name == "force":
            parser.add_argument(flag, action="store_true", default=UNSET,
                                help="redo work even if the cache has it")
        elif isinstance(value, tuple):
            parser.add_argument(flag, nargs="*", default=UNSET,
                                help=f"default: {list(value)}")
        elif isinstance(value, bool):
            parser.add_argument(flag, type=_boolish, default=UNSET,
                                help=f"default: {value}")
        elif isinstance(value, Path):
            parser.add_argument(flag, type=Path, default=UNSET,
                                help=f"default: {value}")
        elif value is None or isinstance(value, int) and not isinstance(value, bool):
            parser.add_argument(flag, type=_int_or_none, default=UNSET,
                                help=f"default: {value}; \"none\" is accepted")
        elif isinstance(value, float):
            parser.add_argument(flag, type=float, default=UNSET,
                                help=f"default: {value}")
        else:
            parser.add_argument(flag, default=UNSET, help=f"default: {value}")
    return parser


def _boolish(s: str) -> bool:
    if s.lower() in ("1", "true", "yes", "y", "on"):
        return True
    if s.lower() in ("0", "false", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"not a boolean: {s}")


def _int_or_none(s: str) -> int | None:
    if s.lower() in ("none", "null", ""):
        return None
    return int(s)


def config_from_args(args: argparse.Namespace) -> BuildConfig:
    """Build a config from parsed args, leaving unspecified flags at default."""
    kwargs = {}
    for f in dataclasses.fields(BuildConfig):
        v = getattr(args, f.name, UNSET)
        if v is UNSET:
            continue
        if isinstance(getattr(BuildConfig(), f.name), tuple):
            v = tuple(v)
        kwargs[f.name] = v
    return BuildConfig(**kwargs)


def record_stage(cfg: BuildConfig, stage: str, payload: dict) -> None:
    """Append one stage's counts to the build manifest.

    Per-filter drop counts live here instead of in a log line, because the
    question "how many complexes did we lose, and to which filter" is the one
    that gets asked after the build, not during it.

    `config` is the configuration of the stage that ran most recently, not of
    the stage that ran first.  It used to be written with `setdefault`, which
    froze it at stage 2 and then described the build wrongly for every flag a
    later stage changed: the full build's manifest claims `slice_size: 200`
    for a corpus-wide run, and a relaxed build's claimed `n_test: 0` for a
    stage 8 invoked with 250.  Overwriting alone would be no better -- it
    would describe the build by whichever stage happened to run last -- so
    every change is also appended to `config_history`, which makes a build run
    with inconsistent flags visible instead of silently plausible.
    """
    cfg.root.mkdir(parents=True, exist_ok=True)
    manifest: dict = {}
    if cfg.manifest_json.exists():
        manifest = json.loads(cfg.manifest_json.read_text())

    current = json.loads(json.dumps(cfg.to_dict(), default=str))
    previous = manifest.get("config")
    if previous is None:
        manifest["config_history"] = [{"stage": stage, "config": current}]
    else:
        changed = {k: {"was": previous.get(k), "now": v}
                   for k, v in current.items() if previous.get(k) != v}
        if changed:
            manifest.setdefault("config_history", []).append(
                {"stage": stage, "changed": changed})
    manifest["config"] = current

    manifest.setdefault("stages", {})[stage] = payload
    cfg.manifest_json.write_text(json.dumps(manifest, indent=2, default=str))
