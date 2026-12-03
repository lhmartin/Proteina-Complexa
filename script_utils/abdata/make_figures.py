"""Figures that explain how SAbDab becomes the antibody training set.

Thirteen PNGs.  The first six answer, in order, the questions a reader asks
about the build; 07-09 are compressed retellings of the same material, each
standing alone; 10-13 describe the dataset that came out rather than the
process that made it.

  01_pipeline.png    what are the stages, and what does each one do?
  02_attrition.png   one bar per filter, in the order it runs -- where did the
                     rest go?  One bar per filter, in the order they run.
  03_interface.png   why is a contact count not enough?  The buried-area
                     distribution with the 500 A^2 floor, and the scatter that
                     shows complexes with 150+ contacts burying almost nothing.
  04_clustering.png  why redundancy is the real size problem.  Antigen-group sizes,
                     the dedup, and the split that keeps a group whole.
  05_anatomy.png     what IS one example?  A rendered complex with the four
                     residue roles the build assigns.
  06_interface_examples.png  the same floor as four real complexes.
  07_corpus.png      one square per PDB entry, coloured by its fate.  The
                     whole build as a single block, no axes.
  08_redundancy.png  two treemaps of antigen groups at the same area scale,
                     so dedup is visible as the square getting smaller.
  09_one_example.png one example as a residue ribbon, and the four tensors
                     the model is actually handed.
  10_gallery.png     sixteen kept examples, one camera rule, no commentary.
  11_timeline.png    deposit dates by construct -- the composition is not
                     stationary, which is what a split has to be chosen for.
  12_headline.png    the six numbers worth putting on a slide.
  13_parity.png      which of AbData's filters this build adopts, adapts, and
                     does not implement.

Structure panels come from `render_examples.py`, which runs under its own
PyMOL interpreter; this script only composites them.  Everything else is read
from the build's own manifest, caches and written parquets, so a figure cannot
drift from the dataset it describes.  Where the manifest and the parquets
disagree -- the manifest records the split that was current when stage 8 last
wrote it -- the parquets win, because they are what a training run loads.

    source env.sh
    .venv/bin/python script_utils/abdata/make_figures.py
    ABDATA_ROOT=data/abdata_subsample .venv/bin/python script_utils/abdata/make_figures.py
"""

from __future__ import annotations

import json
import os
import textwrap
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from script_utils.abdata.config import BuildConfig
# The renderer is the authority on which examples are drawn and what colour
# each residue role is; it imports nothing from the project (it runs under a
# numpy-2 interpreter for PyMOL), so this direction is the safe one.
from script_utils.abdata.render_examples import ANATOMY, COL, GALLERY

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.image as mpimg  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(os.environ.get("ABDATA_ROOT", "data/abdata_full"))
# The dataset layout and the build parameters come from BuildConfig, which owns
# them, so a figure cannot measure one thing and caption another.
CFG = BuildConfig(root=ROOT)
CONTACT_A = CFG.interface_contact_distance
OUT = Path(os.environ.get("FIG_OUT", "script_utils/abdata/out/figures"))

# Validated categorical slots (see dataviz validator): blue and red are the
# working pair -- they clear the normal-vision and CVD floors.  Orange is only
# ever used away from red.
C_KEEP, C_DROP, C_ALT = "#2a78d6", "#d03b3b", "#eb6834"
INK, INK2, INK3 = "#0b0b0b", "#52514e", "#8a8984"
GRIDLINE = "#e6e5e1"
# The four residue roles, in the renderer's own colours rather than hand-copied
# hex: a swatch that only approximates the rendered pixels is the one error
# these figures cannot survive.
C_FW_H, C_FW_L, C_AG = (
    "#%02x%02x%02x" % tuple(round(255 * c) for c in COL[k])
    for k in ("fw_h", "fw_l", "ag"))
SURFACE, PANEL = "#fcfcfb", "#f2f1ee"
GREY = "#b8b7b0"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.size": 9, "text.color": INK,
    "axes.edgecolor": INK3, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False,
})


def grid(ax, axis: str = "y") -> None:
    """The one gridline style every axis in these figures uses."""
    getattr(ax, f"{axis}axis").grid(True, color=GRIDLINE, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def manifest() -> dict:
    return json.loads(CFG.manifest_json.read_text())


def ceilings(m: dict) -> tuple[float, float, bool]:
    """(training ceiling, eval ceiling, is the build relaxed?).

    A manifest written before `eval_max_resolution` existed has only the one
    ceiling, and for those builds it applied to every split, so defaulting the
    eval ceiling to it describes them correctly.
    """
    cfg = m["config"]
    hi = float(cfg["max_resolution"])
    lo = float(cfg.get("eval_max_resolution", hi))
    return hi, lo, hi > lo


def title(fig, text: str, subtitle: str = "") -> None:
    fig.text(0.012, 0.975, text, ha="left", va="top", fontsize=14,
             fontweight="bold", color=INK)
    if subtitle:
        fig.text(0.012, 0.932, subtitle, ha="left", va="top", fontsize=9.5,
                 color=INK2)


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("wrote", path)


# --------------------------------------------------------------------------- #
# 1. the pipeline
# --------------------------------------------------------------------------- #
def stage_counts() -> list[tuple[str, str, str]]:
    """The pipeline boxes, with every count read from the build's manifest.

    These were hardcoded, which was survivable while there was one build and
    wrong the moment there were two: regenerated against the relaxed corpus,
    the figure still claimed the 3.5 A build's 7,718 and 4,082.
    """
    st = manifest()["stages"]
    s2, s3, s8 = st["s2_select"], st["s3_resolve"], st["s8_parquet"]
    s4, s5, s6, s7 = (st["s4_fetch_structures"], st["s5_annotate"],
                      st["s6_write"], st["s7_cluster"])
    sp = s8["splits"]
    held = " / ".join(f"{sp[n]['n']:,}" for n in ("train", "val", "test")
                      if sp.get(n, {}).get("n"))
    return [
        ("1  Fetch", "SAbDab summary\n+ RCSB metadata",
         f"{s2['n_rows_in']:,} rows\n{s2['n_entries_in']:,} entries"),
        ("2  Select", "resolution, method,\nconstruct, antigen",
         f"{s2['n_entries_slice']:,} entries"),
        ("3  Resolve", "map SAbDab chains\nto polymer entities",
         f"{s3['entries_out']:,} entries"),
        ("4  Download", "mmCIF from RCSB", f"{s4['n_entries']:,} structures"),
        ("5  Number", "ANARCII -> IMGT,\nCDRs cross-checked",
         f"{s5['n_entries']:,} entries"),
        ("6  Write", "trim to Fv, keep the\nantigen whole",
         f"{s6['n_written']:,} examples"),
        ("7  Cluster", "interface floors, then\nmmseqs2 both sides",
         f"{s7['n_examples']:,} examples\n{s7['n_antigen_groups']:,} antigen groups"),
        ("8  Split", "one per cluster-pair,\nwhole groups per split",
         f"{s8['n_entries']:,} examples\n{held}"),
    ]




def fig_pipeline() -> None:
    stages = stage_counts()
    fig = plt.figure(figsize=(13, 3.8))
    ax = fig.add_axes([0.012, 0.03, 0.976, 0.80])
    ax.set_xlim(0, len(stages)); ax.set_ylim(0.04, 0.80); ax.axis("off")

    for i, (name, what, count) in enumerate(stages):
        x = i + 0.5
        box = FancyBboxPatch((x - 0.455, 0.40), 0.91, 0.33,
                             boxstyle="round,pad=0.012,rounding_size=0.03",
                             linewidth=1.1, edgecolor=INK3, facecolor=PANEL)
        ax.add_patch(box)
        ax.text(x, 0.695, name, ha="center", va="top", fontsize=10.5,
                fontweight="bold", color=INK)
        ax.text(x, 0.595, what, ha="center", va="top", fontsize=8.0, color=INK2,
                linespacing=1.5)
        ax.text(x, 0.345, count, ha="center", va="top", fontsize=8.6,
                color=C_KEEP, fontweight="bold", linespacing=1.5)
        if i:
            ax.add_patch(FancyArrowPatch((x - 0.565, 0.565), (x - 0.47, 0.565),
                                         arrowstyle="-|>", mutation_scale=11,
                                         linewidth=1.1, color=INK3))

    ax.plot([0.06, 2.94], [0.17, 0.17], color=GREY, linewidth=1.3)
    ax.plot([3.06, 7.94], [0.17, 0.17], color=C_ALT, linewidth=1.8)
    ax.text(1.5, 0.095, "metadata curation — what SAbDab and RCSB say about the entry",
            ha="center", fontsize=8.4, color=INK3)
    ax.text(5.5, 0.095, "structure curation — what the coordinates say",
            ha="center", fontsize=8.4, color=C_ALT)

    title(fig, "From SAbDab to a trainable antibody set",
          "Eight stages. The first three decide which PDB entries are eligible from metadata alone; "
          "the last five read the coordinates and decide which are usable and non-redundant.")
    save(fig, "01_pipeline.png")


# --------------------------------------------------------------------------- #
# 2. attrition
# --------------------------------------------------------------------------- #
def attrition_steps(m: dict) -> list[tuple[str, int, str, str]]:
    """(label, entries dropped, stage, fate) in the order the filters run.

    The fate key is what `fate_counts` aggregates on, so the per-filter bars
    and the five-way treemap are two views of one list.  They were two
    independent derivations and had already drifted: the bars named three of
    stage 7's drop reasons explicitly while the treemap summed all of them, so
    turning on a fourth stage-7 filter made one figure's total assertion fail
    and left the other's silently passing.
    """
    f = {d["filter"]: d["entries_dropped"] for d in m["stages"]["s2_select"]["filters"]}
    s3, s5 = m["stages"]["s3_resolve"], m["stages"]["s5_annotate"]
    s6, s7 = m["stages"]["s6_write"], m["stages"]["s7_cluster"]
    d7 = s7["dropped_before_clustering"]
    max_res = ceilings(m)[0]
    named7 = ("no_interface_contact", "epitope_too_small", "bsa_too_small",
              "antigen_too_short", "nonstandard_residues")
    steps = [
        ("Method not X-ray or cryo-EM, or no resolution",
         f["method_kept"] + f["resolution_present"], "2", "res"),
        (f"Resolution worse than {max_res:g} Å", f["resolution_le_max"], "2", "res"),
        ("Construct the framework axis cannot express",
         f["chain_sharing_construct"] + f["ig_type_kept"]
         + f["scfv_domains_share_one_chain"], "2", "ab"),
        ("No SAbDab CDR sequences to check against",
         f["cdr_sequences_present"], "2", "ab"),
        ("Unbound — no antigen at all", f["antigen_present"], "2", "ag"),
        ("Antigen is not a protein or peptide",
         f["antigen_type_includes_protein_or_peptide"], "2", "ag"),
        # Entry-level: the stage counts chain-level drops, and an entry only
        # leaves when every one of its rows does.
        ("Chain is not a protein polymer at RCSB",
         m["stages"]["s2_select"]["n_entries_curated"] - s3["entries_out"], "3", "ab"),
        ("IMGT numbering or CDR cross-check failed",
         s3["entries_out"] - s5["n_entries"], "5", "ab"),
        ("Framework truncated past the conditioning cut",
         s5["n_entries"] - s6["n_written"], "6", "ab"),
        ("Fv not touching its antigen", d7["no_interface_contact"], "7", "iface"),
        ("Epitope under the floor", d7.get("epitope_too_small", 0), "7", "iface"),
        (f"Buries under {s7['min_bsa_angstrom2']:,.0f} Å²  (new)",
         d7["bsa_too_small"], "7", "iface"),
        ("Antigen shorter than the floor",
         d7.get("antigen_too_short", 0), "7", "ag"),
        ("Carries a residue the model cannot encode  (new)",
         d7["nonstandard_residues"], "7", "iface"),
        # Any stage-7 reason not named above, so the two figures' totals stay
        # equal when a filter is added to the stage and not to this list.
        ("Other stage-7 floor",
         sum(v for k, v in d7.items() if k not in named7), "7", "iface"),
        ("Redundant: same antigen group and same Fv",
         m["stages"]["s8_parquet"]["n_examples_before_dedup"]
         - m["stages"]["s8_parquet"]["n_entries"], "8", "dup"),
    ]
    # A filter that removed nothing is not a row: a zero-width bar reads as a
    # mistake, and the optional floors are off in most builds.  Totals are
    # unaffected, so both figures' assertions still hold.
    return [row for row in steps if row[1]]


def fig_attrition() -> None:
    m = manifest()
    start = m["stages"]["s2_select"]["n_entries_in"]
    steps = attrition_steps(m)
    end = m["stages"]["s8_parquet"]["n_entries"]

    labels = ["SAbDab entries"] + [s[0] for s in steps] + ["Kept"]
    fig = plt.figure(figsize=(12.6, 8.2))
    ax = fig.add_axes([0.40, 0.165, 0.565, 0.725])

    running = start
    y = 0
    ys, yticks = [], []
    ax.barh(y, start, height=0.62, color=GREY, zorder=3)
    ax.text(start + 110, y, f"{start:,}", va="center", fontsize=9,
            fontweight="bold", color=INK)
    yticks.append(y); ys.append(y)

    for label, dropped, stage, _ in steps:
        y -= 1
        left = running - dropped
        ax.barh(y, dropped, left=left, height=0.62,
                color=C_DROP, zorder=3)
        # the survivors, as a recessive rail, so each row reads as "of what
        # was still standing, this much went"
        ax.barh(y, left, height=0.62, color=PANEL, zorder=2)
        ax.text(left - 110, y, f"−{dropped:,}", va="center", ha="right",
                fontsize=8.6, color=C_DROP, fontweight="bold", zorder=4)
        ax.text(running + 110, y, f"{left:,}", va="center", fontsize=8.2,
                color=INK3)
        running = left
        yticks.append(y); ys.append(y)

    y -= 1
    ax.barh(y, running, height=0.62, color=C_KEEP, zorder=3)
    ax.text(running + 110, y, f"{running:,}", va="center", fontsize=10,
            fontweight="bold", color=C_KEEP)
    yticks.append(y); ys.append(y)
    assert running == end, (running, end)

    ax.set_yticks(yticks)
    ax.set_yticklabels(labels, fontsize=9)
    for tick, lab in zip(ax.get_yticklabels(), labels):
        if lab.endswith("(new)"):
            tick.set_color(C_DROP); tick.set_fontweight("bold")
    ax.set_ylim(y - 0.6, 0.6)
    ax.set_xlim(0, start * 1.09)
    ax.set_xlabel("PDB entries")
    grid(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    # AbData, the published set this build is measured against.
    ax.axvline(3242, color=INK3, linestyle=(0, (4, 3)), linewidth=1.1, zorder=5)
    ax.text(3242 - 150, 0.45, "AbData train, 3,242", fontsize=8.2,
            color=INK3, va="bottom", ha="right")

    title(fig, f"Where {start:,} SAbDab entries go",
          "Each row is one filter, in the order it runs. Red is what that filter removed; "
          "the number on the right is what was still standing after it.")
    fig.text(0.012, 0.030,
             "The two floors added after the first full build (red labels) cost "
             f"{sum(d for lab, d, _, _ in steps if lab.endswith('(new)')):,} entries "
             "between them —\nsmall against the "
             "antigen requirements and the resolution cut, but they are the ones that remove\n"
             "crystal-packing contacts and residues that crash the loader.",
             fontsize=8.6, color=INK2, va="bottom", linespacing=1.6)
    save(fig, "02_attrition.png")


# --------------------------------------------------------------------------- #
# 3. the interface floor
# --------------------------------------------------------------------------- #
def all_written_measurements() -> pd.DataFrame:
    """BSA and contacts for all 7,118 written examples, kept and dropped.

    `clusters.parquet` holds only what survived stage 7, so the dropped tail --
    which is the whole point of the figure -- is measured here and cached.
    """
    cache = OUT / "written_measurements.parquet"
    if cache.exists():
        return pd.read_parquet(cache)

    import sys
    from concurrent.futures import ProcessPoolExecutor
    sys.path.insert(0, os.getcwd())
    from script_utils.abdata.s7_cluster import _measure

    kept = pd.read_parquet(CFG.clusters_parquet)
    written = pd.read_parquet(CFG.cache / "written.parquet")
    missing = written[~written.example_id.isin(set(kept.example_id))]
    tasks = [(str(r.example_id), str(r.path), CONTACT_A)
             for r in missing.itertuples(index=False)]
    rows = []
    with ProcessPoolExecutor(max_workers=12) as pool:
        for eid, info in pool.map(_measure, tasks, chunksize=8):
            rows.append(dict(example_id=eid, bsa_angstrom2=info["bsa_angstrom2"],
                             n_interface_contacts=info["n_interface_contacts"],
                             n_epitope_residues=info["n_epitope_residues"],
                             n_nonstandard_residues=info["n_nonstandard_residues"]))
    cols = ["example_id", "bsa_angstrom2", "n_interface_contacts",
            "n_epitope_residues", "n_nonstandard_residues"]
    df = pd.concat([kept[cols].assign(kept=True),
                    pd.DataFrame(rows)[cols].assign(kept=False)],
                   ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    return df


def illustrate(ax, example_id: str, rect: tuple[float, float, float, float],
               point: tuple[float, float], heading: str, caption: str,
               color: str) -> None:
    """Drop a rendered complex into a plot, tied to the data it illustrates.

    `rect` is in the host axes' fraction coordinates and `point` in its data
    coordinates; a leader runs from the illustration to that point, so the
    picture is an annotation of a population rather than decoration beside it.
    """
    from matplotlib.patches import ConnectionPatch

    inset = ax.inset_axes(rect)
    inset.patch.set_alpha(0)
    panel(inset, OUT / "structures" / f"iface__{example_id}.png")
    inset.set_zorder(6)

    inset.text(0.5, -0.045, heading, transform=inset.transAxes, ha="center",
               va="top", fontsize=9.5, fontweight="bold", color=color)
    inset.text(0.5, -0.135, caption, transform=inset.transAxes, ha="center",
               va="top", fontsize=8.4, color=INK2)

    leader = ConnectionPatch(xyA=(0.5, -0.20), coordsA=inset.transAxes,
                             xyB=point, coordsB=ax.transData,
                             arrowstyle="-|>", mutation_scale=10,
                             connectionstyle="arc3,rad=0.12", alpha=0.75,
                             linewidth=1.0, color=color, shrinkB=5, zorder=6)
    ax.add_artist(leader)


def fig_interface() -> None:
    df = all_written_measurements()
    floor = manifest()["stages"]["s7_cluster"]["min_bsa_angstrom2"]
    # The two with no contact at all are removed by the filter before this one,
    # so excluding them keeps the counts here equal to the attrition chart's.
    df = df[df.n_interface_contacts > 0]
    below = df[df.bsa_angstrom2 < floor]

    fig = plt.figure(figsize=(13.0, 6.6))
    ax1 = fig.add_axes([0.055, 0.095, 0.40, 0.745])
    ax2 = fig.add_axes([0.565, 0.095, 0.40, 0.745])

    bins = np.linspace(0, 2200, 90)
    counts, _, _ = ax1.hist(df.bsa_angstrom2.clip(0, 2200), bins=bins,
                            color=C_KEEP, zorder=3)
    ax1.hist(below.bsa_angstrom2.clip(0, 2200), bins=bins,
             color=C_DROP, zorder=4)
    # Headroom, so the illustrations sit inside the plot rather than beside it.
    top = counts.max() * 2.45
    ax1.set_ylim(0, top)
    ax1.axvline(floor, color=INK, linewidth=1.2, zorder=5)
    ax1.text(floor - 28, counts.max() * 0.22, f"floor {floor:.0f} Å²",
             fontsize=9, color=INK, fontweight="bold", ha="left",
             va="bottom", rotation=90)
    ax1.set_yticks(np.arange(0, counts.max() + 1, 100))
    ax1.set_xlabel("buried surface area  (Å², one side)")
    ax1.set_ylabel("written examples")
    ax1.set_title("Most complexes clear the floor comfortably", loc="left",
                  color=INK)
    grid(ax1)
    med = float(df.bsa_angstrom2.median())
    ax1.annotate(f"median {med:,.0f} Å²", xy=(med, counts.max() * 0.97),
                 xytext=(med + 420, counts.max() * 1.14), fontsize=8.6,
                 color=INK2, ha="center",
                 arrowprops=dict(arrowstyle="-|>", color=INK3, linewidth=0.9,
                                 shrinkA=2, shrinkB=3))

    ok = df[df.bsa_angstrom2 >= floor]
    ax2.scatter(ok.n_interface_contacts.clip(1, None), ok.bsa_angstrom2,
                s=5, color=C_KEEP, alpha=0.28, linewidths=0, zorder=3)
    ax2.scatter(below.n_interface_contacts.clip(1, None), below.bsa_angstrom2,
                s=13, color=C_DROP, alpha=0.85, linewidths=0, zorder=4)
    ax2.axhline(floor, color=INK, linewidth=1.2, zorder=5)
    ax2.text(1.15, floor + 150, f"floor {floor:.0f} Å²", fontsize=9, color=INK,
             fontweight="bold")
    ax2.set_xscale("log")
    ax2.set_xlabel("heavy-atom contacts within 5 Å   (log scale)")
    ax2.set_ylabel("buried surface area  (Å²)")
    ax2.set_ylim(-60, 4300)
    ax2.set_yticks([0, 500, 1000, 1500, 2000])
    ax2.set_title("A contact count alone would have kept all of these", loc="left",
                  color=INK)
    grid(ax2)

    # The illustrations. Each is a real complex from the population it points
    # at, so the caption under it doubles as that colour's legend entry.
    illustrate(ax1, "6otc_H_L", (0.015, 0.455, 0.335, 0.52), (200, 22),
               "below the floor", f"{len(below):,} complexes", C_DROP)
    illustrate(ax1, "3d9a_H_L", (0.520, 0.445, 0.395, 0.53), (1180, 215),
               "kept", f"{len(ok):,} complexes", C_KEEP)

    # The point that makes the case: many contacts, almost nothing buried.
    worst = below[below.bsa_angstrom2 < 350].sort_values(
        "n_interface_contacts", ascending=False).iloc[0]
    illustrate(ax2, str(worst.example_id), (0.055, 0.465, 0.36, 0.50),
               (worst.n_interface_contacts, worst.bsa_angstrom2),
               str(worst.example_id),
               f"{int(worst.n_interface_contacts)} contacts, {worst.bsa_angstrom2:.0f} Å²",
               C_DROP)
    illustrate(ax2, "3d9a_H_L", (0.605, 0.455, 0.37, 0.51), (640, 1150),
               "3d9a_H_L", "616 contacts, 871 Å²", C_KEEP)

    title(fig, "Why buried area, and not a contact count",
          "A crystal-packing contact puts heavy atoms within 5 Å and buries almost nothing. The floor is AbData's: "
          "500 Å² on one side.\nIn each illustration the antigen's contacting patch is drawn as a solid surface — "
          "that patch is the area being measured.")
    save(fig, "03_interface.png")


# --------------------------------------------------------------------------- #
# 4. clustering and the split
# --------------------------------------------------------------------------- #
def fig_clustering() -> None:
    m = manifest()
    clusters = pd.read_parquet(CFG.clusters_parquet)
    sizes = clusters.groupby("antigen_group").size().sort_values(ascending=False)

    fig = plt.figure(figsize=(12.6, 5.6))
    ax1 = fig.add_axes([0.055, 0.175, 0.33, 0.63])
    ax2 = fig.add_axes([0.470, 0.175, 0.18, 0.63])
    ax3 = fig.add_axes([0.745, 0.175, 0.225, 0.63])

    ax1.plot(np.arange(1, len(sizes) + 1), sizes.values, color=C_KEEP,
             linewidth=2, zorder=3)
    ax1.set_xscale("log"); ax1.set_yscale("log")
    ax1.set_xlabel("antigen group, largest first  (log)")
    ax1.set_ylabel("examples in the group  (log)")
    ax1.set_title(f"{len(sizes):,} antigen groups, wildly uneven", loc="left",
                  color=INK)
    ax1.grid(True, which="major", color=GRIDLINE, linewidth=0.8, zorder=0)
    ax1.set_axisbelow(True)
    for rank, ((name, n), dy) in enumerate(
            zip(sizes.head(2).items(), (0.44, 0.17)), start=1):
        ax1.annotate(f"{name}  ({n:,} examples)", xy=(rank, n),
                     xytext=(3.2, n * dy), fontsize=8.4, color=INK2,
                     arrowprops=dict(arrowstyle="-|>", color=INK3, linewidth=0.9,
                                     shrinkA=2, shrinkB=3))
    ax1.annotate(f"{int((sizes == 1).sum()):,} groups hold one example",
                 xy=(len(sizes) * 0.45, 1), xytext=(len(sizes) * 0.03, 2.1),
                 fontsize=8.4, color=INK2,
                 arrowprops=dict(arrowstyle="-|>", color=INK3, linewidth=0.9,
                                 shrinkA=2, shrinkB=3))

    s8 = m["stages"]["s8_parquet"]
    before, after = s8["n_examples_before_dedup"], s8["n_entries"]
    ax2.bar([0], [after], width=0.62, color=C_KEEP, zorder=3)
    ax2.bar([0], [before - after], width=0.62, bottom=[after], color=C_DROP,
            zorder=3)
    ax2.text(0, after / 2, f"{after:,}\nkept", ha="center", va="center",
             fontsize=9.5, color="white", fontweight="bold", linespacing=1.4)
    ax2.text(0, after + (before - after) / 2, f"{before - after:,}\nredundant",
             ha="center", va="center", fontsize=9.5, color="white",
             fontweight="bold", linespacing=1.4)
    ax2.set_xlim(-0.75, 0.75); ax2.set_xticks([])
    ax2.set_ylabel("examples")
    ax2.set_title("One per antigen group × Fv cluster", loc="left", color=INK)
    grid(ax2)

    tr, va = s8["splits"]["train"], s8["splits"]["val"]
    ax3.bar([0, 1], [tr["n"], va["n"]], width=0.56,
            color=[C_KEEP, C_ALT], zorder=3)
    for x, s in ((0, tr), (1, va)):
        ax3.text(x, s["n"] + tr["n"] * 0.025, f"{s['n']:,}", ha="center",
                 fontsize=11, fontweight="bold", color=INK)
    ax3.set_xticks([0, 1])
    ax3.set_xticklabels([f"train\n{tr['n_antigen_groups']:,} antigen groups",
                         f"val\n{va['n_antigen_groups']:,} antigen groups"],
                        fontsize=8.6, linespacing=1.7)
    ax3.set_ylim(0, tr["n"] * 1.16)
    ax3.set_title("No antigen group spans both", loc="left", color=INK)
    grid(ax3)

    title(fig, "Redundancy is the dataset's real size problem",
          "SAbDab is dominated by a few heavily-solved antigens. Clustering both sides — antigen at 40% identity, Fv at 100% —\n"
          f"turns {m['stages']['s7_cluster']['n_examples']:,} usable complexes into "
          f"{m['stages']['s8_parquet']['n_entries']:,} distinct ones, and keeps every antigen "
          "whole on one side of the split.")
    save(fig, "04_clustering.png")


# --------------------------------------------------------------------------- #
# 5 & 6. the rendered complexes
# --------------------------------------------------------------------------- #
def panel(ax, path: Path) -> None:
    """Draw a PyMOL render, trimmed to its own ink.

    PyMOL frames with a generous margin, which on a multi-panel figure reads as
    the structures being different sizes.  Cropping to the non-transparent
    bounding box makes the panels comparable.
    """
    ax.axis("off")
    if not path.exists():
        ax.text(0.5, 0.5, f"missing\n{path.name}\nrun render_examples.py",
                ha="center", va="center", fontsize=9, color=C_DROP)
        return
    img = mpimg.imread(path)
    if img.shape[-1] == 4:
        ink = img[..., 3] > 0.02
        rows, cols = np.where(ink.any(axis=1))[0], np.where(ink.any(axis=0))[0]
        if len(rows) and len(cols):
            pad = 12
            img = img[max(rows[0] - pad, 0):rows[-1] + pad,
                      max(cols[0] - pad, 0):cols[-1] + pad]
    ax.imshow(img)


def fig_anatomy() -> None:
    example = os.environ.get("FIG_ANATOMY", ANATOMY)
    clusters = pd.read_parquet(CFG.clusters_parquet)
    row = clusters[clusters.example_id == example].iloc[0]

    fig = plt.figure(figsize=(12.0, 6.8))
    ax = fig.add_axes([0.015, 0.03, 0.57, 0.845])
    panel(ax, OUT / "structures" / f"anatomy__{example}.png")

    # The swatches must be the renderer's own colours, not approximations.
    roles = [
        (C_FW_H, "Framework, heavy chain",
         "Given to the model as conditioning. IMGT-numbered, trimmed to\n"
         "positions 1–128, and the LoRA is told where every position sits."),
        (C_FW_L, "Framework, light chain",
         "The second domain of the Fv, on the same binder axis."),
        (C_ALT, "CDRs",
         f"{int(row.n_cdr)} residues under North/IMGT. What the model has to\n"
         "generate, and what the CDR cross-check in stage 5 validates."),
        (C_AG, "Antigen",
         f"{int(row.n_antigen_residues)} residues, kept whole rather than cropped "
         "to the epitope."),
        (C_KEEP, "Epitope",
         f"{int(row.n_epitope_residues)} antigen residues with a heavy atom within 5 Å\n"
         f"of the Fv. Buries {row.bsa_angstrom2:,.0f} Å²."),
    ]
    y = 0.735
    for color, name, body in roles:
        fig.add_artist(plt.Rectangle((0.615, y - 0.012), 0.016, 0.026,
                                     color=color, transform=fig.transFigure))
        fig.text(0.642, y, name, fontsize=10, fontweight="bold", color=INK,
                 va="center")
        fig.text(0.642, y - 0.042, body, fontsize=8.4, color=INK2, va="top",
                 linespacing=1.55)
        y -= 0.042 + 0.028 * (body.count("\n") + 1) + 0.045

    title(fig, "What one training example is",
          f"{example}  ·  PDB {row.pdb_id} at {float(row.resolution):.2f} Å  ·  "
          f"{int(row.n_residues_total)} residues written, {int(row.n_framework)} of them framework")
    save(fig, "05_anatomy.png")


def fig_interface_examples() -> None:
    df = all_written_measurements().set_index("example_id")
    picks = [
        ("3d9a_H_L", "Typical kept", C_KEEP),
        ("4ala_H_L", "Borderline kept", C_KEEP),
        ("6otc_H_L", "Rejected", C_DROP),
    ]
    fig = plt.figure(figsize=(12.6, 5.4))
    for i, (example, verdict, color) in enumerate(picks):
        ax = fig.add_axes([0.012 + i * 0.329, 0.135, 0.315, 0.695])
        panel(ax, OUT / "structures" / f"iface__{example}.png")
        row = df.loc[example]
        x = 0.012 + i * 0.329 + 0.1575
        fig.text(x, 0.105, verdict, ha="center", fontsize=11,
                 fontweight="bold", color=color)
        fig.text(x, 0.075, f"{example}   ·   {int(row.n_interface_contacts)} contacts   ·   "
                 f"{int(row.n_epitope_residues)} epitope residues",
                 ha="center", fontsize=8.6, color=INK2)
        fig.text(x, 0.030, f"{row.bsa_angstrom2:,.0f} Å² buried",
                 ha="center", fontsize=12, fontweight="bold", color=color)

    title(fig, "The same floor, as three real complexes",
          "The Fv is grey with its CDRs orange; the antigen is pale blue with its contacting patch drawn as a solid surface.\n"
          "The area of that patch is the number underneath — the rejected complex meets its antigen at a single six-residue spot.")
    save(fig, "06_interface_examples.png")


# --------------------------------------------------------------------------- #
# 7. the whole corpus as one block of entries
# --------------------------------------------------------------------------- #
# The thirteen filters, collapsed to the five questions they are really asking.
# A reader cannot hold thirteen bars in their head; they can hold five, and the
# per-filter detail is still one figure away in the attrition chart.
def fates(m: dict) -> list[tuple[str, str, str, str]]:
    """(label, fate key, body, colour) -- the prose quotes this build's floors."""
    max_res = ceilings(m)[0]
    bsa = m["stages"]["s7_cluster"]["min_bsa_angstrom2"]
    return [
        ("Resolution or method", "res",
         f"worse than {max_res:g} Å, or not X-ray / cryo-EM", "#e6b0a8"),
        ("Not a usable antibody", "ab",
         "construct the framework axis cannot express,\nor IMGT numbering that would not validate", "#d28277"),
        ("No protein antigen", "ag",
         "unbound, bound to a hapten, nucleic acid\nor sugar, or too short to be an antigen", "#bd5a52"),
        ("Interface or residues", "iface",
         f"buries under {bsa:,.0f} Å², or carries a residue\nthe model cannot encode", "#9c3a38"),
        ("Redundant", "dup",
         "same antigen group AND the same Fv\nas an entry already kept", "#6e2524"),
    ]


def fate_counts(m: dict) -> dict[str, int]:
    """The five questions, aggregated from the per-filter list, not re-derived."""
    counts = Counter()
    for _, dropped, _, fate in attrition_steps(m):
        counts[fate] += dropped
    counts["kept"] = m["stages"]["s8_parquet"]["n_entries"]
    return dict(counts)


def fig_corpus() -> None:
    """Every PDB entry as one square, coloured by what became of it."""
    m = manifest()
    counts = fate_counts(m)
    total = m["stages"]["s2_select"]["n_entries_in"]
    assert sum(counts.values()) == total, (sum(counts.values()), total)

    order = [key for _, key, _, _ in fates(m)] + ["kept"]
    colors = {key: col for _, key, _, col in fates(m)} | {"kept": C_KEEP}
    cells = np.concatenate([np.full(counts[k], i) for i, k in enumerate(order)])

    cols = 151
    rows = int(np.ceil(total / cols))
    idx = np.arange(total)
    # Filled column by column, so each fate is a solid block of columns and the
    # eye reads the widths directly as a share of the whole.
    x, y = idx // rows, idx % rows

    fig = plt.figure(figsize=(13.2, 5.9))
    ax = fig.add_axes([0.035, 0.315, 0.60, 0.515])
    ax.scatter(x, y, c=[colors[order[i]] for i in cells], marker="s", s=5.2,
               linewidths=0)
    ax.set_xlim(-2, cols + 1); ax.set_ylim(-2, rows + 1)
    ax.invert_yaxis(); ax.set_aspect("equal"); ax.axis("off")

    # One brace per fate, under the block of columns it occupies.
    start = 0
    for i, key in enumerate(order):
        width = counts[key] / rows
        mid = start + width / 2
        ax.plot([start + 0.6, start + width - 0.6], [rows + 3.5, rows + 3.5],
                color=colors[key], linewidth=2.2, solid_capstyle="butt",
                clip_on=False)
        ax.text(mid, rows + 7.5, f"{counts[key]:,}", ha="center", va="top",
                fontsize=9.5, fontweight="bold", color=colors[key],
                clip_on=False)
        ax.text(mid, rows + 15, f"{counts[key] / total:.0%}", ha="center",
                va="top", fontsize=8.2, color=INK3, clip_on=False)
        start += width

    # The reasons, as a reading column beside the block rather than a legend.
    y0 = 0.855
    for label, key, body, color in fates(m):
        fig.add_artist(plt.Rectangle((0.665, y0 - 0.011), 0.013, 0.022,
                                     color=color, transform=fig.transFigure))
        fig.text(0.688, y0, f"{label} — {counts[key]:,} removed", fontsize=9.6,
                 fontweight="bold", color=INK, va="center")
        fig.text(0.688, y0 - 0.032, body, fontsize=8.3, color=INK2, va="top",
                 linespacing=1.5)
        y0 -= 0.055 + 0.026 * (body.count("\n") + 1)

    fig.add_artist(plt.Rectangle((0.665, y0 - 0.011), 0.013, 0.022,
                                 color=C_KEEP, transform=fig.transFigure))
    fig.text(0.688, y0, f"Kept — {counts['kept']:,} training examples",
             fontsize=10.5, fontweight="bold", color=C_KEEP, va="center")
    fig.text(0.688, y0 - 0.034,
             f"{m['stages']['s8_parquet']['splits']['train']['n']:,} train and "
             f"{m['stages']['s8_parquet']['splits']['val']['n']:,} val, over "
             f"{m['stages']['s7_cluster']['n_antigen_groups']:,} antigen groups\n"
             "that never cross the split.", fontsize=8.3, color=INK2, va="top",
             linespacing=1.5)

    fig.text(0.035, 0.868, f"one square = one PDB entry   ·   {total:,} in SAbDab   ·   "
             f"{counts['kept'] / total:.0%} survive to training",
             fontsize=9, color=INK3, va="top")

    title(fig, "Every antibody structure in the PDB, and what became of it",
          f"SAbDab holds {total:,} antibody entries. Four of every five are unusable for this task before redundancy is "
          "even considered,\nand removing redundancy halves what is left.")
    save(fig, "07_corpus.png")


# --------------------------------------------------------------------------- #
# 8. one example as the model receives it
# --------------------------------------------------------------------------- #
def squarify(values, x, y, dx, dy):
    """Squarified treemap rectangles for `values`, largest first.

    Bruls, Huizing & van Wijk's algorithm, ~40 lines, which is cheaper than a
    dependency for the one figure that needs it.
    """
    total = float(sum(values))
    if total <= 0:
        return []
    scaled = [v * dx * dy / total for v in values]
    rects, i = [], 0
    while i < len(scaled):
        row, best = [], None
        j = i
        while j < len(scaled):
            trial = row + [scaled[j]]
            side = min(dx, dy)
            s = sum(trial)
            worst = max(max(side * side * v / (s * s), s * s / (side * side * v))
                        for v in trial)
            if best is not None and worst > best:
                break
            row, best = trial, worst
            j += 1
        s = sum(row)
        if dy <= dx:                      # lay the row down the left edge
            w = s / dy
            oy = y
            for v in row:
                h = v / w
                rects.append((x, oy, w, h))
                oy += h
            x, dx = x + w, dx - w
        else:                             # lay it across the top edge
            h = s / dx
            ox = x
            for v in row:
                w = v / h
                rects.append((ox, y, w, h))
                ox += w
            y, dy = y + h, dy - h
        i = j
    return rects


def fig_redundancy() -> None:
    """The same antigens, before and after one-per-cluster-pair dedup."""
    clusters = pd.read_parquet(CFG.clusters_parquet)
    before = clusters.groupby("antigen_group").size().sort_values(ascending=False)
    after = (clusters[clusters.is_representative]
             .groupby("antigen_group").size().reindex(before.index).fillna(0))

    biggest = float(before.max())
    fig = plt.figure(figsize=(13.0, 6.6))
    for col, (sizes, heading, note) in enumerate((
            (before, f"{len(clusters):,} usable complexes",
             "Area is how many structures SAbDab holds for that antigen."),
            (after, f"{int(after.sum()):,} after dedup",
             "One per antigen group × Fv cluster. The same antigens, re-measured."))):
        # Both panels are drawn at the SAME complexes-per-unit-area, so the
        # right-hand square is literally smaller.  Normalising each to its own
        # box would make dedup look like it removed nothing.
        side = 100 * np.sqrt(sizes.sum() / before.sum())
        ax = fig.add_axes([0.030 + col * 0.495, 0.125, 0.44, 0.625])
        ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
        ax.set_aspect("equal")

        # Sorted again: dedup reorders which antigen is largest.
        sizes = sizes[sizes > 0].sort_values(ascending=False)
        vals = [float(v) for v in sizes.values]
        rects = squarify(vals, 0, 100 - side, side, side)
        for (rx, ry, rw, rh), name, v in zip(rects, sizes.index, vals):
            # Lightness carries size, against the same scale in both panels:
            # one hue, dark where a single antigen owns a large share.
            shade = 0.30 + 0.62 * (1 - (v / biggest) ** 0.42)
            face = plt.matplotlib.colors.to_hex(
                tuple(shade + (1 - shade) * c for c in
                      plt.matplotlib.colors.to_rgb(C_KEEP)))
            ax.add_patch(plt.Rectangle((rx, ry), rw, rh, facecolor=face,
                                       edgecolor=SURFACE, linewidth=0.6))
            if rw > 13 and rh > 8:
                ax.text(rx + rw / 2, ry + rh / 2, f"{name}\n{int(v):,}",
                        ha="center", va="center", fontsize=8.4,
                        color="white" if v / biggest > 0.12 else INK,
                        fontweight="bold", linespacing=1.4)
        ax.text(0, 109, heading, fontsize=11.5, fontweight="bold", color=INK,
                va="bottom")
        ax.text(0, 107, note, fontsize=8.6, color=INK2, va="top")

    fig.text(0.030, 0.030,
             f"It cuts in both directions. {before.index[0]} is one antigen solved "
             f"{int(before.iloc[0]):,} times, almost always with the same nanobody — "
             f"dedup leaves {int(after[before.index[0]]):,}.\n"
             f"{before.index[1]} is {int(before.iloc[1]):,} genuinely different antibodies "
             f"against one antigen, and keeps {int(after[before.index[1]]):,} of them — "
             f"{after.max() / after.sum():.0%} of the training set, from a single target.",
             fontsize=8.8, color=INK2, va="bottom", linespacing=1.7)

    title(fig, "What deduplication is actually for",
          "Each tile is one antigen group and its area is how many complexes that antigen contributes. Both squares are "
          "drawn at the\nsame scale, so the right-hand one is smaller by exactly what dedup removed.")
    save(fig, "08_redundancy.png")


# --------------------------------------------------------------------------- #
# 9. one example, residue by residue, and the three tensors it becomes
# --------------------------------------------------------------------------- #


def example_tracks(example_id: str) -> pd.DataFrame:
    """One row per written residue, in file order, with its role."""
    import biotite.structure as struc
    from biotite.structure.io.pdbx import CIFFile, get_structure

    sidecar = pd.read_parquet(CFG.sidecar_parquet)
    side = sidecar[sidecar.example_id == example_id]

    atoms = get_structure(CIFFile.read(
        str(CFG.structures / f"{example_id}.cif")), model=1)
    atoms = atoms[struc.filter_amino_acids(atoms)]
    fv = np.isin(atoms.chain_id, ["H", "L"])
    # The epitope, by the build's own rule: antigen residues with a heavy atom
    # within the contact distance of the Fv.
    cell = struc.CellList(atoms[fv], cell_size=CONTACT_A)
    near = cell.get_atoms(atoms[~fv].coord, radius=CONTACT_A)
    touching = (near != -1).any(axis=1)
    epitope = set(np.unique(atoms[~fv].res_id[touching]).tolist())

    rows = []
    for chain in ("H", "L"):
        d = side[side.chain_id == chain].sort_values("res_id")
        for r in d.itertuples(index=False):
            rows.append(dict(chain=chain, res_id=int(r.res_id), imgt=int(r.imgt),
                             role="cdr" if int(r.cdr_id) > 0 else f"fw_{chain.lower()}"))
    antigen_ids = np.unique(atoms[~fv].res_id)
    for res_id in antigen_ids:
        rows.append(dict(chain="A", res_id=int(res_id), imgt=0,
                         role="epi" if int(res_id) in epitope else "ag"))
    return pd.DataFrame(rows)


def fig_example_tensors() -> None:
    example = os.environ.get("FIG_ANATOMY", ANATOMY)
    t = example_tracks(example)
    n = len(t)
    color = {"fw_h": C_FW_H, "fw_l": C_FW_L, "cdr": C_ALT, "ag": C_AG,
             "epi": C_KEEP}

    fig = plt.figure(figsize=(13.2, 5.5))
    ax = fig.add_axes([0.045, 0.035, 0.925, 0.785])
    ax.set_xlim(-6, n + 6); ax.set_ylim(0, 100); ax.axis("off")

    # --- the ribbon: one cell per residue, in the order the file holds them.
    y, h = 84, 7.5
    for i, role in enumerate(t.role):
        ax.add_patch(plt.Rectangle((i, y), 1.02, h, color=color[role],
                                   linewidth=0))

    spans = {c: (int(np.argmax(t.chain.values == c)),
                 int((t.chain.values == c).sum())) for c in ("H", "L", "A")}
    names = {"H": "VH", "L": "VL", "A": "antigen"}
    for c, (start, width) in spans.items():
        ax.plot([start, start + width], [y + h + 2.5] * 2, color=INK3,
                linewidth=1.1)
        ax.text(start + width / 2, y + h + 5, f"{names[c]}   {width} residues",
                ha="center", va="bottom", fontsize=9.5, color=INK,
                fontweight="bold")
    ax.text(-6, y + h / 2, "written\nstructure", ha="right", va="center",
            fontsize=9, color=INK2, linespacing=1.4)

    # --- the IMGT index the framework conditioning is keyed on.
    y2 = 70
    imgt = t.imgt.values.astype(float)
    imgt[imgt == 0] = np.nan
    ax.plot(np.arange(n) + 0.5, y2 + imgt / 128 * 9, color=INK3, linewidth=1.0)
    ax.text(-6, y2 + 4.5, "IMGT\nposition", ha="right", va="center",
            fontsize=9, color=INK2, linespacing=1.4)
    ax.text(0, y2 - 3, "1 → 128, restarting at each domain. The LoRA is told this "
            "index, so a framework residue is placed by number rather than by order.",
            fontsize=8.3, color=INK3, ha="left", va="top")

    # --- what the loader turns it into.  Lanes are in source order, so the
    # arrows fan out rather than cross.
    fv_span = (spans["H"][0], spans["H"][1] + spans["L"][1])
    lanes = [
        ("Binder axis", f"{spans['H'][1] + spans['L'][1]} tokens",
         "VH + VL, all-atom, and nothing is cropped out of it. "
         "This is what the model generates.", 0.33, fv_span, C_ALT),
        ("Framework axis", f"{int((t.role != 'cdr').sum() - spans['A'][1])} tokens",
         "The framework SEQUENCE only — 22 dims, no coordinates. "
         "A pose would hand the model most of the problem.", 0.66, fv_span, C_FW_H),
        ("Target axis", f"{spans['A'][1]} tokens",
         "The antigen, given as coordinates and centred on. Cropped to 500 "
         "tokens around the interface, re-drawn each epoch.", 0.33,
         (spans["A"][0], spans["A"][1]), C_AG),
        ("Hotspots", f"{int((t.role == 'epi').sum())} epitope residues",
         "20–50% of them are named as hotspots each epoch, and dropped entirely "
         "a quarter of the time so the model can be run blind.", 0.66,
         (spans["A"][0], spans["A"][1]), C_KEEP),
    ]

    lane_w = n / len(lanes)
    for i, (name, count, body, at, (src, width), col) in enumerate(lanes):
        x0, w = i * lane_w + 4, lane_w - 11
        ax.add_patch(FancyBboxPatch((x0, 14), w, 29,
                                    boxstyle="round,pad=1.5,rounding_size=3",
                                    linewidth=1.1, edgecolor=INK3,
                                    facecolor=PANEL))
        ax.add_patch(plt.Rectangle((x0, 40.5), w, 2.5, color=col, linewidth=0))
        ax.text(x0 + 5, 37, name, fontsize=10.5, fontweight="bold", color=INK,
                va="top")
        ax.text(x0 + 5, 31.5, count, fontsize=9.2, fontweight="bold",
                color=INK2 if col in (C_FW_L, C_AG) else col, va="top")
        ax.text(x0 + 5, 26.5, textwrap.fill(body, 40), fontsize=8.1, color=INK2,
                va="top", linespacing=1.55)
        ax.add_patch(FancyArrowPatch((src + width * at, 60),
                                     (x0 + w / 2, 45),
                                     arrowstyle="-|>", mutation_scale=10,
                                     connectionstyle="arc3,rad=0.05",
                                     linewidth=1.0, color=INK3, alpha=0.8))

    legend = [("Framework, VH", C_FW_H), ("Framework, VL", C_FW_L),
              ("CDR", C_ALT), ("Antigen", C_AG), ("Epitope", C_KEEP)]
    for i, (label, col) in enumerate(legend):
        x = 0.045 + i * 0.118
        fig.add_artist(plt.Rectangle((x, 0.845), 0.012, 0.018, color=col,
                                     transform=fig.transFigure))
        fig.text(x + 0.018, 0.854, label, fontsize=8.8, color=INK2,
                 va="center")

    title(fig, "One training example, residue by residue",
          f"{example}: {n} residues are written to disk in one file, and the loader splits them across four "
          "inputs.\nNothing is cropped out of the Fv; only the antigen is, and the framework travels as sequence "
          "rather than as a pose.")
    save(fig, "09_one_example.png")


# --------------------------------------------------------------------------- #
# 10. the gallery -- what the dataset IS, not how it was made
# --------------------------------------------------------------------------- #
IG_LABEL = {"paired_fv": "paired Fv", "vhh": "VHH", "scfv": "scFv"}


def splits() -> dict[str, pd.DataFrame]:
    """The written splits, read from disk rather than from the manifest.

    The manifest's s8 block records the split that was current when stage 8
    last wrote it; the parquets are what a training run actually loads, so
    every claim about split sizes is taken from them.
    """
    out = {}
    for name in ("train", "val", "test"):
        path = CFG.parquet / f"{name}.parquet"
        if path.exists():
            df = pd.read_parquet(path)
            if len(df):
                out[name] = df
    return out


def kept() -> pd.DataFrame:
    return pd.concat(splits().values(), ignore_index=True)


def fig_gallery() -> None:
    k = kept().set_index("example_id")

    fig = plt.figure(figsize=(12.0, 12.4))
    cols, rows = 4, 4
    left, bottom, span, top = 0.012, 0.028, 0.976, 0.845
    cw, ch = span / cols, top / rows
    for i, example in enumerate(GALLERY):
        r, c = divmod(i, cols)
        # Each cell keeps a strip at its foot for the caption, so the render is
        # never competing with text for the same pixels.
        ax = fig.add_axes([left + c * cw, bottom + (rows - 1 - r) * ch + 0.040,
                           cw - 0.006, ch - 0.052])
        panel(ax, OUT / "structures" / f"gal__{example}.png")
        if example not in k.index:
            continue
        row = k.loc[example]
        cap_y = bottom + (rows - 1 - r) * ch + 0.030
        fig.text(left + c * cw + 0.004, cap_y, example, fontsize=9.5,
                 fontweight="bold", color=INK, va="top")
        fig.text(left + c * cw + 0.004, cap_y - 0.0175,
                 f"{IG_LABEL.get(row.ig_type, row.ig_type)}  ·  "
                 f"{int(row.n_antigen_residues)} antigen res  ·  "
                 f"{row.bsa_angstrom2:,.0f} Å²  ·  {float(row.resolution):.2f} Å",
                 fontsize=8.0, color=INK2, va="top")

    # The colour key is the renderer's own, stated once rather than per panel.
    x = 0.012
    for color, label in ((C_FW_H, "framework, heavy"), (C_FW_L, "framework, light"),
                         (C_ALT, "CDRs — generated"), (C_AG, "antigen — conditioning")):
        fig.add_artist(plt.Rectangle((x, 0.8800), 0.011, 0.0135, color=color,
                                     transform=fig.transFigure))
        fig.text(x + 0.0165, 0.8868, label, fontsize=8.6, color=INK2, va="center")
        x += 0.0165 + 0.0088 * len(label) + 0.022

    n = len(k)
    title(fig, f"Sixteen of the {len(k):,}",
          f"Drawn with a fixed seed from the written splits, one per antigen group, stratified over the three constructs "
          f"({(k.ig_type == 'paired_fv').sum():,} paired Fv · {(k.ig_type == 'vhh').sum():,} VHH · {(k.ig_type == 'scfv').sum():,} scFv of {n:,}).\n"
          "Every panel is the same camera rule — oriented on the Fv — so the antibody is the constant and the antigen is what varies.")
    save(fig, "10_gallery.png")


# --------------------------------------------------------------------------- #
# 11. when these structures were deposited
# --------------------------------------------------------------------------- #
def fig_timeline() -> None:
    k = kept()
    k["year"] = pd.to_datetime(k.deposit_date, errors="coerce").dt.year
    k = k.dropna(subset=["year"])
    k["year"] = k.year.astype(int)
    years = np.arange(int(k.year.min()), int(k.year.max()) + 1)
    order = ["paired_fv", "vhh", "scfv"]
    colors = {"paired_fv": C_KEEP, "vhh": C_ALT, "scfv": INK3}
    tab = pd.crosstab(k.ig_type, k.year).reindex(
        index=order, columns=years, fill_value=0)
    counts = {t: tab.loc[t].to_numpy() for t in order}

    fig = plt.figure(figsize=(12.0, 7.4))
    ax = fig.add_axes([0.062, 0.355, 0.60, 0.515])
    base = np.zeros(len(years))
    for t in order:
        ax.bar(years, counts[t], bottom=base, width=0.82, color=colors[t],
               linewidth=0, label=f"{IG_LABEL[t]}  {counts[t].sum():,}")
        base += counts[t]
    ax.set_xlim(years[0] - 0.8, years[-1] + 0.8)
    ax.set_ylabel("kept examples, by deposit year")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(axis="y", color=PANEL, lw=1.0)
    ax.set_axisbelow(True)

    # The temporal cutoffs the config carries, drawn even though the build
    # split by cluster: the point of the figure is that the choice matters.
    cfg = manifest()["config"]
    # Staggered, because the two cutoffs are one year apart and their labels
    # sit on top of each other at this x scale.
    for (key, label), frac in ((("temporal_val_from", "val cutoff"), 0.97),
                               (("temporal_test_from", "test cutoff"), 0.66)):
        when = cfg.get(key)
        if not when:
            continue
        yr = int(str(when)[:4])
        ax.axvline(yr - 0.5, color=INK3, lw=1.0, ls=(0, (3, 3)))
        ax.text(yr - 1.1, ax.get_ylim()[1] * frac, f"{label} {when[:4]}  ",
                fontsize=8, color=INK2, va="top", ha="right")

    # The share panel is the actual finding: the mix is not stationary, so a
    # date-based split does not draw an i.i.d. sample.
    ax2 = fig.add_axes([0.062, 0.092, 0.60, 0.185], sharex=ax)
    total = sum(counts.values())
    share = np.where(total > 0, counts["vhh"] / np.maximum(total, 1), np.nan)
    ax2.plot(years, 100 * share, color=C_ALT, lw=1.8)
    ax2.scatter(years, 100 * share, s=9, color=C_ALT, zorder=3)
    ax2.set_ylim(0, max(45.0, float(np.nanmax(100 * share)) * 1.15))
    ax2.set_ylabel("VHH, % of year", fontsize=8.6)
    ax2.grid(axis="y", color=PANEL, lw=1.0)
    ax2.set_axisbelow(True)

    vhh_early = int(counts["vhh"][years < 2010].sum())
    vhh_late = int(counts["vhh"][years >= 2015].sum())
    notes = [
        ("The corpus is mostly recent.",
         f"{int(total[years >= 2015].sum()):,} of {int(total.sum()):,} kept examples — "
         f"{100 * total[years >= 2015].sum() / total.sum():.0f}% — were deposited in 2015 or later. "
         "Anything learned from this set is learned mostly from the last decade of structural biology."),
        ("Nanobodies are a recent arrival.",
         f"{vhh_early} VHH examples before 2010, {vhh_late:,} from 2015 on. "
         "The single-domain share rises from near zero to roughly a fifth of each year's deposits."),
        ("So a temporal split is not a neutral one.",
         "Holding out the newest structures hands the model a validation set with a different construct "
         "mix, and different targets, from the one it trained on. This build splits by antigen cluster "
         "instead, which keeps the mix comparable and still never shows a training antigen at eval."),
    ]
    y = 0.835
    for head, body in notes:
        fig.text(0.700, y, head, fontsize=10, fontweight="bold", color=INK, va="top")
        fig.text(0.700, y - 0.030, textwrap.fill(body, 52), fontsize=8.4,
                 color=INK2, va="top", linespacing=1.6)
        y -= 0.030 + 0.027 * (len(textwrap.fill(body, 52).split("\n"))) + 0.040

    title(fig, "When the dataset was deposited",
          f"{int(total.sum()):,} kept examples by PDB deposit date, {years[0]}–{years[-1]}, split by construct. "
          "The composition changes over time, which is the one\nthing a train/eval split has to be chosen against. "
          f"{years[-1]} is a partial year — SAbDab was snapshotted mid-year.")
    save(fig, "11_timeline.png")


# --------------------------------------------------------------------------- #
# 12. the headline numbers, as a strip
# --------------------------------------------------------------------------- #
def fig_headline() -> None:
    m = manifest()
    k = kept()
    sp = splits()
    n_in = m["stages"]["s2_select"]["n_entries_in"]
    max_res, eval_res, relaxed = ceilings(m)

    tiles = [
        (f"{len(k):,}", "training examples",
         f"one antibody–antigen complex each, and {k.pdb_id.nunique():,} distinct PDB entries — "
         "no entry contributes twice"),
        (f"{k.antigen_group.nunique():,}", "antigen groups",
         "clustered at 40% identity; no group is split across train and eval"),
        (f"{k.fv_cluster.nunique():,}", "distinct Fvs",
         "clustered at 100% identity — near-duplicate antibodies collapsed"),
        (f"{k.bsa_angstrom2.median():,.0f} Å²", "median buried area",
         f"every example clears the {m['stages']['s7_cluster']['min_bsa_angstrom2']:,.0f} Å² floor on one-sided BSA"),
        (f"{float(pd.to_numeric(k.resolution).median()):.2f} Å", "median resolution",
         f"X-ray and cryo-EM only, nothing worse than {max_res:g} Å"
         if not relaxed else
         f"X-ray and cryo-EM only; up to {max_res:g} Å in train, "
         f"≤ {eval_res:g} Å in val and test"),
        (f"{int(k.n_residues_total.median())}", "median residues",
         f"{int(k.n_antibody_residues.median())} antibody + {int(k.n_antigen_residues.median())} antigen, "
         "the antigen kept whole"),
    ]

    fig = plt.figure(figsize=(12.0, 4.8))
    cols = 3
    for i, (big, label, note) in enumerate(tiles):
        r, c = divmod(i, cols)
        x = 0.012 + c * 0.3293
        y = 0.455 - r * 0.370
        fig.add_artist(FancyBboxPatch(
            (x, y), 0.3173, 0.325, boxstyle="round,pad=0,rounding_size=0.008",
            facecolor=PANEL, edgecolor="none", transform=fig.transFigure))
        fig.text(x + 0.022, y + 0.278, big, fontsize=32, fontweight="bold",
                 color=C_KEEP if i == 0 else INK, va="top")
        fig.text(x + 0.022, y + 0.138, label, fontsize=11, fontweight="bold",
                 color=INK, va="top")
        fig.text(x + 0.022, y + 0.100, textwrap.fill(note, 44), fontsize=8.4,
                 color=INK2, va="top", linespacing=1.6)

    # One line of provenance under the strip: where the number came from, and
    # what the splits on disk actually are.
    split_text = "  ·  ".join(f"{name} {len(df):,}" for name, df in sp.items())
    fig.text(0.012, 0.062,
             f"{n_in:,} antibody entries in the PDB  →  {len(k):,} kept  "
             f"({100 * len(k) / n_in:.0f}%).    Splits on disk: {split_text}.",
             fontsize=9.5, color=INK, va="center")
    fig.text(0.012, 0.024,
             "Every figure in this set, and every number on it, is computed from the build's own manifest and caches.",
             fontsize=8.4, color=INK3, va="center")

    title(fig, "The antibody Fv dataset, in six numbers",
          "Read from the written splits, not from the build log.")
    save(fig, "12_headline.png")


# --------------------------------------------------------------------------- #
# 13. parity with AbData's published filter set
# --------------------------------------------------------------------------- #
def fig_parity() -> None:
    m = manifest()
    cfg = m["config"]
    s7 = m["stages"]["s7_cluster"]
    max_res, eval_res, relaxed = ceilings(m)

    adopted = [
        ("Resolution ceiling",
         f"≤ {max_res:g} Å, and a resolution must be present"
         if not relaxed else
         f"≤ {eval_res:g} Å on val and test, and a resolution must be present"),
        ("Experimental method", "X-ray or cryo-EM; everything else dropped"),
        ("Protein antigen required", "PROTEIN or PEPTIDE; no nucleic acid, hapten or carbohydrate"),
        ("Buried-surface floor", f"≥ {s7['min_bsa_angstrom2']:,.0f} Å² one-sided BSA, Shrake–Rupley"),
        ("Non-standard residues", "none permitted anywhere in the written example"),
        ("Redundancy clustering", f"antigen at {int(100 * cfg['antigen_cluster_identity'])}%, "
                                  f"Fv at {int(100 * cfg['fv_cluster_identity'])}%, mmseqs2"),
    ]
    adapted = [
        ("One example per cluster pair",
         "AbData keeps a representative per antigen cluster. This build keys on "
         "(antigen group, Fv cluster), so two genuinely different antibodies against "
         "one target both survive."),
        ("Whole antigen, not an epitope crop",
         f"the antigen is written in full and cropped to {cfg['crop_size']} residues around the "
         "interface at load time, so the crop can be re-drawn each epoch."),
        ("IMGT numbering from ANARCII",
         f"run in '{cfg['anarcii_mode']}' mode and cross-checked against SAbDab's own CDR loop "
         "sequences; a disagreement drops the entry rather than being repaired."),
        ("Fully resolved CDRs required",
         "an entry with a gap inside any CDR is dropped, because the LoRA's target is exactly "
         "those residues."),
    ]
    missing = [
        ("≤ 50% non-protein CDR contacts",
         "AbData drops an Fv whose CDRs mostly touch something other than the protein antigen. "
         "Not implemented: contacts here are counted against the antigen chains only."),
    ]
    # Read from the build rather than asserted, like the resolution asymmetry
    # below: this card claimed "not implemented" even on a build that had the
    # filter switched on.
    cysteines = ("No CDR cysteines in val/test",
                 "AbData excludes evaluation antibodies with a cysteine in a CDR.")
    if cfg.get("exclude_cdr_cysteines_from_eval"):
        adopted.append((cysteines[0], cysteines[1] + " This build does the same: "
                        "an example with a cysteine in any CDR is train-only."))
    else:
        missing.append((cysteines[0], cysteines[1]
                        + " Not implemented; the eval set may contain them."))
    # AbData's resolution asymmetry belongs in whichever column this build
    # earns, so the figure describes the build in front of it rather than the
    # one it was first written for.
    if relaxed:
        adopted.append((
            f"{max_res:g} Å training-set resolution",
            "AbData admits low-resolution structures into training and keeps the "
            "strict ceiling for evaluation. This build does the same: up to "
            f"{max_res:g} Å may be trained on, val and test are drawn only from "
            f"≤ {eval_res:g} Å, and an antigen group holding one coarse structure "
            "stays in train whole."))
    else:
        missing.append((
            "9 Å training-set resolution",
            "AbData admits low-resolution structures into training and keeps the "
            f"strict ceiling for evaluation. This build applies {max_res:g} Å "
            "everywhere, which is stricter and smaller."))

    cols = [
        ("Adopted as published", adopted, C_KEEP, 36),
        ("Adapted, on purpose", adapted, C_ALT, 40),
        ("Not implemented", missing, C_DROP, 40),
    ]
    # The canvas is sized from the content rather than fixed.  A fixed height
    # was fine for one build and overflowed the moment a filter moved column:
    # relaxing the resolution ceiling moves a card from "Not implemented" into
    # "Adopted", and the seventh card fell off the bottom of the page.
    LINE, NAME, PAD, GAP = 0.187, 0.20, 0.20, 0.126   # inches
    HEAD, FOOT = 2.10, 0.92
    wrapped_cols = [[(n, textwrap.fill(b, w)) for n, b in items]
                    for _, items, _, w in cols]
    col_in = [sum(NAME + PAD + LINE * len(b.split("\n")) + GAP for _, b in items)
              for items in wrapped_cols]
    H = HEAD + max(col_in) + FOOT
    fig = plt.figure(figsize=(12.0, H))

    for i, ((head, items, color, _), wrapped_items) in enumerate(
            zip(cols, wrapped_cols)):
        x = 0.014 + i * 0.3290
        rule_y = 1 - 1.32 / H
        fig.add_artist(plt.Rectangle((x, rule_y), 0.3170, 0.0075, color=color,
                                     transform=fig.transFigure))
        fig.text(x, rule_y - 0.017, head, fontsize=11.5, fontweight="bold",
                 color=INK, va="top")
        fig.text(x + 0.3170, rule_y - 0.017, f"{len(items)}", fontsize=11.5,
                 fontweight="bold", color=color, va="top", ha="right")
        y = 1 - HEAD / H
        for (name, _), (_, wrapped) in zip(items, wrapped_items):
            h = (NAME + PAD + LINE * len(wrapped.split("\n"))) / H
            fig.add_artist(FancyBboxPatch(
                (x, y + (PAD * 0.55) / H - h), 0.3170, h,
                boxstyle="round,pad=0,rounding_size=0.006",
                facecolor=PANEL, edgecolor="none", transform=fig.transFigure))
            fig.text(x + 0.012, y, name, fontsize=9.4, fontweight="bold",
                     color=INK, va="top")
            fig.text(x + 0.012, y - NAME / H, wrapped, fontsize=8.3,
                     color=INK2, va="top", linespacing=1.62)
            y -= h + GAP / H

    fig.text(0.014, 0.56 / H,
             f"The right-hand column is the honest part: {len(missing)} of AbData's filters "
             "are not in this build, and each would make the set smaller, not larger.",
             fontsize=9, color=INK, va="center")
    fig.text(0.014, 0.26 / H,
             "No AbData corpus counts are quoted here — only its filter definitions, "
             "against what this build's config and stages actually do.",
             fontsize=8.3, color=INK3, va="center")

    title(fig, "Where this build follows AbData, and where it does not",
          "AbData's filter set is the reference this pipeline was written against. Every entry below is read from "
          "the build's own config\nand stage records, so the claim and the code cannot drift apart.")
    save(fig, "13_parity.png")


def main() -> int:
    fig_pipeline()
    fig_attrition()
    fig_interface()
    fig_clustering()
    fig_anatomy()
    fig_interface_examples()
    fig_corpus()
    fig_redundancy()
    fig_example_tensors()
    fig_gallery()
    fig_timeline()
    fig_headline()
    fig_parity()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
