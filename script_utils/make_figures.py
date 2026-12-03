"""Figures for the overfit and ablation results.

Three figures, each answering one question that a table of numbers answers
badly:

  1. loss_and_separation.png -- did the loss actually move the structure?  The
     loss curve with the sampled structure at each end, so the 3.53 -> 0.26
     descent is shown next to what it bought: two fused domains at 2.3 A
     becoming a separated Fv at 22.6 A against a real 22.8 A.
  2. cent_d_per_example.png -- did one adapter set hold all five complexes, or
     trade them off?  Before/after against each example's own real value.
  3. epitope_recall.png -- the contact count said the interface was right.
     This shows it was not, per seed, which is the only level the failure is
     visible at.

All three structures of an example share one frame (`coords_nm`, target
centred), so they are projected through a SINGLE basis computed once from the
real complex.  Projecting each separately would let a rotation masquerade as a
change in the structure.

Colours are the validated categorical slots 1 and 2 (blue VH, orange VL) with
the antigen in neutral grey -- the antigen is conditioning, not a series, and
is identical in every panel.

    .venv/bin/python script_utils/make_figures.py
    FIG_OUT=/tmp/figs .venv/bin/python script_utils/make_figures.py
"""

from __future__ import annotations

import csv
import os
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

RUN = os.environ.get("FIG_RUN",
                     "script_utils/framework_cond/out/overfit_5ex_ag2")
LOSS_CSV = os.environ.get("FIG_LOSS", "/tmp/claude-1000/-home-luke-code-Proteina-Complexa/"
                          "970aa296-058b-42ec-b52b-3a733e191756/scratchpad/loss_ag2.csv")
OUT = os.environ.get("FIG_OUT", "script_utils/framework_cond/out/figures")

# Validated light-mode slots: 1 blue, 2 orange.  Text and grid wear text
# tokens, never a series colour.
C_VH, C_VL = "#2a78d6", "#eb6834"
C_AG = "#b8b7b0"
INK, INK2, INK3 = "#0b0b0b", "#52514e", "#8a8984"
SURFACE = "#fcfcfb"
GOOD, CRIT = "#0ca30c", "#d03b3b"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.size": 9, "text.color": INK,
    "axes.edgecolor": INK3, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8,
})


def ca_by_chain(path):
    """{chain_id: (n,3) CA coordinates} from a PDB."""
    out = {}
    with open(path) as fh:
        for ln in fh:
            if ln.startswith("ATOM") and ln[12:16] == " CA ":
                out.setdefault(ln[21], []).append(
                    [float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
    return {k: np.asarray(v) for k, v in out.items()}


def basis_from(chains, keys=("H", "L")):
    """Two orthonormal axes that best display the binder, from its own CAs.

    Computed once per example from the REAL complex and reused for every panel
    of that example, so the panels differ only where the structures differ.
    """
    pts = np.concatenate([chains[k] for k in keys if k in chains])
    c = pts.mean(0)
    u, s, vt = np.linalg.svd(pts - c, full_matrices=False)
    return c, vt[:2]


def draw_structure(ax, path, basis, title=None, note=None, note_color=None,
                   show_antigen=True):
    """One structure as a 2D projection: VH, VL, and the antigen behind them."""
    chains = ca_by_chain(path)
    c, B = basis

    def proj(p):
        return (p - c) @ B.T

    if show_antigen and "A" in chains:
        a = proj(chains["A"])
        ax.plot(a[:, 0], a[:, 1], color=C_AG, lw=1.0, zorder=1,
                solid_capstyle="round")
    for key, col in (("H", C_VH), ("L", C_VL)):
        if key not in chains:
            continue
        p = proj(chains[key])
        # A 2px surface-coloured underlay so crossing traces stay readable
        # where the two domains overlap.
        ax.plot(p[:, 0], p[:, 1], color=SURFACE, lw=3.2, zorder=2,
                solid_capstyle="round")
        ax.plot(p[:, 0], p[:, 1], color=col, lw=1.6, zorder=3,
                solid_capstyle="round")
    ax.set_aspect("equal")
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=9, color=INK, pad=4)
    if note:
        ax.text(0.5, -0.04, note, transform=ax.transAxes, ha="center", va="top",
                fontsize=8, color=note_color or INK2)


def panel_images(out, example, tags, pad=8):
    """Ray-traced panels for one example, cropped to a SHARED bounding box.

    render_pymol gives every phase one camera, which leaves each panel mostly
    empty where the other phases' structures sit.  Cropping each to its own
    content would undo the shared camera and let a size change masquerade as a
    structural one, so the crop is the union of all phases' content.

    Returns {} when the renders are absent, and the caller falls back to the
    CA-trace drawing.
    """
    import matplotlib.image as mpimg

    d = os.path.join(out, "structures")
    imgs = {}
    for t in tags:
        f = os.path.join(d, f"{example}__{t}.png")
        if os.path.exists(f):
            imgs[t] = mpimg.imread(f)
    if not imgs:
        return {}
    ys, xs = [], []
    for im in imgs.values():
        a = im[..., 3] > 0.02 if im.shape[-1] == 4 else np.ones(im.shape[:2], bool)
        if not a.any():
            continue
        yy, xx = np.where(a)
        ys += [yy.min(), yy.max()]
        xs += [xx.min(), xx.max()]
    if not ys:
        return imgs
    h, w = next(iter(imgs.values())).shape[:2]
    y0, y1 = max(0, min(ys) - pad), min(h, max(ys) + pad)
    x0, x1 = max(0, min(xs) - pad), min(w, max(xs) + pad)
    return {t: im[y0:y1, x0:x1] for t, im in imgs.items()}


def read_summary(run):
    """{(example_id, phase): {metric: float}} from a run's summary.csv."""
    rows = {}
    with open(os.path.join(run, "summary.csv")) as fh:
        for r in csv.DictReader(fh):
            rows[(r["example_id"], r["phase"])] = {
                k: (float(v) if v not in ("", None) else float("nan"))
                for k, v in r.items() if k not in ("example_id", "phase")}
    return rows


def read_epitope(run):
    """{(example_id, phase, seed): (recall, touched)} from epitope.csv."""
    p = os.path.join(run, "epitope.csv")
    if not os.path.exists(p):
        return {}
    out = {}
    with open(p) as fh:
        for r in csv.DictReader(fh):
            out[(r["example_id"], r["phase"], r["seed"])] = (
                float(r["epitope_recall_pct"]), int(r["antigen_res_touched"]))
    return out


# -- figure 1 ------------------------------------------------------------------


def fig_loss_and_separation(run, loss_csv, out, example="1a2y_B_A"):
    step, loss, mean20 = [], [], []
    with open(loss_csv) as fh:
        for r in csv.DictReader(fh):
            if r.get("train/loss") in ("", None):
                continue
            step.append(float(r["_step"]))
            loss.append(float(r["train/loss"]))
            mean20.append(float(r["train/loss_mean20"]) if r.get("train/loss_mean20")
                          else float("nan"))
    step, loss, mean20 = np.array(step), np.array(loss), np.array(mean20)

    s = read_summary(run)
    ex_dir = os.path.join(run, example)
    basis = basis_from(ca_by_chain(os.path.join(ex_dir, "real_complex.pdb")))

    fig = plt.figure(figsize=(12.0, 7.0))
    # Structures sit in a band of their own above the curve, each one over the
    # step it was sampled at, so the link is positional before it is drawn.
    ax = fig.add_axes([0.075, 0.085, 0.905, 0.40])

    ax.plot(step, loss, color=C_VH, lw=0.5, alpha=0.22, zorder=2)
    ax.plot(step, mean20, color=C_VH, lw=2.0, zorder=3, solid_capstyle="round")
    ax.set_yscale("log")
    ax.set_xlabel("training step  (one shared LoRA adapter set, five complexes)")
    ax.set_ylabel("flow-matching loss")
    ax.grid(True, which="major", axis="y", color=INK3, alpha=0.16, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlim(-80, step.max() + 80)

    # Only the two endpoints are labelled: a number on every point is noise.
    for x, y, txt, dx, ha in ((step[0], mean20[0], f"{mean20[0]:.2f}", 10, "left"),
                              (step[-1], mean20[-1], f"{mean20[-1]:.2f}", -10, "right")):
        ax.plot([x], [y], "o", ms=7, color=C_VH, mec=SURFACE, mew=1.6, zorder=6)
        ax.annotate(txt, (x, y), textcoords="offset points", xytext=(dx, -14),
                    ha=ha, fontsize=9.5, color=INK, fontweight="bold")

    sa = s[(example, "after")]
    panels = [
        ("before_seed0", "frozen checkpoint", [0.075, 0.545, 0.215, 0.29],
         step[0], mean20[0],
         f"VH–VL centroid {s[(example, 'before')]['cent_d']:.1f} Å\n"
         f"{int(s[(example, 'before')]['hl_ct'])} inter-chain contacts", CRIT),
        ("after_seed0", "after 4000 steps", [0.545, 0.545, 0.215, 0.29],
         step[-1], mean20[-1],
         f"VH–VL centroid {sa['cent_d']:.1f} Å\n"
         f"per-chain RMSD {sa['rmsd_h']:.2f} / {sa['rmsd_l']:.2f} Å", GOOD),
        ("real", "the real Fv", [0.775, 0.545, 0.215, 0.29], None, None,
         f"VH–VL centroid {s[(example, 'real')]['cent_d']:.1f} Å\n"
         f"{int(s[(example, 'real')]['hl_ct'])} inter-chain contacts", INK2),
    ]
    rendered = panel_images(out, example, [p[0] for p in panels])
    for tag, title, box, ax_x, ax_y, note, col in panels:
        a = fig.add_axes(box)
        if tag in rendered:
            a.imshow(rendered[tag])
            a.set_axis_off()
            a.set_title(title, fontsize=9.5, color=INK, pad=4)
            a.text(0.5, -0.04, note, transform=a.transAxes, ha="center", va="top",
                   fontsize=8.5, color=col)
        else:
            draw_structure(a, os.path.join(ex_dir, f"{tag}_complex.pdb"), basis,
                           title=title, note=note, note_color=col)
        if ax_x is None:
            continue
        # A straight leader from the panel down to the step it was sampled at.
        # Straight, not arced: the arc read as a trend line over the curve.
        ax.annotate("", xy=(ax_x, ax_y), xycoords=ax.transData,
                    xytext=(0.5, -0.14), textcoords=a.transAxes,
                    arrowprops=dict(arrowstyle="-", color=INK3, lw=0.8,
                                    shrinkA=0, shrinkB=4, alpha=0.75),
                    zorder=1)

    fig.text(0.075, 0.975,
             "The loss moved the structure, not just the number",
             fontsize=14.5, color=INK, fontweight="bold", va="top")
    fig.text(0.075, 0.935,
             f"{example}. The frozen checkpoint fuses VH onto VL; 4000 steps of LoRA "
             "separate them to within 0.25 Å of the real Fv.",
             fontsize=10, color=INK2, va="top")
    fig.text(0.075, 0.895,
             "Thin line: loss at each step.  Thick line: 20-step mean.  "
             "Structures are sampled from the model as it stood at that step.",
             fontsize=8.5, color=INK3, va="top")

    # Inside the axes on a surface-coloured plate: every band outside the
    # plot is already carrying a panel title or a note.
    leg = [Line2D([], [], color=C_VH, lw=2.4, label="VH"),
           Line2D([], [], color=C_VL, lw=2.4, label="VL"),
           Line2D([], [], color=C_AG, lw=2.4, label="antigen (given, identical in all three)")]
    ax.legend(handles=leg, loc="upper center", ncol=3, frameon=True,
              facecolor=SURFACE, edgecolor="none", framealpha=0.92,
              fontsize=9, handlelength=1.8, columnspacing=1.6,
              labelcolor=INK2).set_zorder(7)

    p = os.path.join(out, "loss_and_separation.png")
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


# -- figure 2 ------------------------------------------------------------------


def fig_cent_d(run, out):
    s = read_summary(run)
    exs = sorted({e for e, _ in s})
    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    y = np.arange(len(exs))[::-1]

    for yi, e in zip(y, exs):
        b, a, r = (s[(e, "before")]["cent_d"], s[(e, "after")]["cent_d"],
                   s[(e, "real")]["cent_d"])
        ax.plot([b, a], [yi, yi], color=INK3, lw=1.4, alpha=0.5, zorder=1,
                solid_capstyle="round")
        ax.plot([b], [yi], "o", ms=8, color=C_VL, mec=SURFACE, mew=1.6, zorder=3)
        ax.plot([a], [yi], "o", ms=8, color=C_VH, mec=SURFACE, mew=1.6, zorder=4)
        ax.plot([r], [yi], "|", ms=16, color=INK, mew=2.0, zorder=5)
        ax.annotate(f"{b:.1f}", (b, yi), textcoords="offset points", xytext=(0, 11),
                    ha="center", fontsize=8, color=INK2)
        ax.annotate(f"{a:.1f}", (a, yi), textcoords="offset points", xytext=(0, 11),
                    ha="center", fontsize=8, color=INK)

    ax.set_yticks(y, exs, fontsize=9)
    ax.set_xlabel("VH–VL centroid distance (Å)")
    ax.set_xlim(0, 27)
    ax.grid(True, axis="x", color=INK3, alpha=0.16, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    ax.set_title("One adapter set separated all five complexes",
                 fontsize=12.5, color=INK, fontweight="bold", loc="left", pad=22)
    ax.text(0, 1.045, "Gap closed: 99–101%, median 100%, spread 2 points. "
            "The tick is each complex's own real value.",
            transform=ax.transAxes, fontsize=9.5, color=INK2, va="bottom")
    ax.legend(handles=[
        Line2D([], [], marker="o", color=C_VL, lw=0, ms=8, label="frozen checkpoint"),
        Line2D([], [], marker="o", color=C_VH, lw=0, ms=8, label="after training"),
        Line2D([], [], marker="|", color=INK, lw=0, ms=12, mew=2, label="real Fv"),
    ], loc="lower right", frameon=False, fontsize=8.5, labelcolor=INK2)

    fig.tight_layout()
    p = os.path.join(out, "cent_d_per_example.png")
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


# -- figure 3 ------------------------------------------------------------------


def fig_epitope(run, out):
    ep = read_epitope(run)
    s_sum = read_summary(run)
    if not ep:
        return None
    exs = sorted({e for e, _, _ in ep})
    seeds = sorted({sd for _, ph, sd in ep if ph == "after"})

    fig, (axl, axr) = plt.subplots(
        1, 2, figsize=(12.4, 5.0), gridspec_kw={"width_ratios": [1.0, 1.1]})

    # Left: recall per (example, seed).  A dot plot, not a heatmap: the values
    # are bimodal, and a colour ramp would imply a continuum that is not there.
    y = np.arange(len(exs))[::-1]
    for yi, e in zip(y, exs):
        for j, sd in enumerate(seeds):
            rec, touched = ep.get((e, "after", sd), (float("nan"), 0))
            x = j * 1.0
            hit = rec >= 50
            axl.plot([x], [yi], "o", ms=17,
                     color=C_VH if hit else SURFACE,
                     mec=C_VH if hit else CRIT, mew=1.8, zorder=3)
            axl.annotate(f"{rec:.0f}", (x, yi), ha="center", va="center",
                         fontsize=8, fontweight="bold",
                         color=SURFACE if hit else CRIT, zorder=4)
    axl.set_xticks(np.arange(len(seeds)), [f"seed {s_}" for s_ in seeds], fontsize=9)
    axl.set_yticks(y, exs, fontsize=9)
    axl.set_xlim(-0.6, len(seeds) - 0.4)
    axl.set_ylim(-0.7, len(exs) - 0.3)
    for sp in ("left", "bottom"):
        axl.spines[sp].set_visible(False)
    axl.tick_params(length=0)
    axl.set_title("Epitope recall is bimodal, not noisy",
                  fontsize=12.5, color=INK, fontweight="bold", loc="left", pad=48)
    axl.text(0, 1.012, "% of the real epitope each design touches.\n"
             "Right face or wrong face, nothing between.",
             transform=axl.transAxes, fontsize=9, color=INK2, va="bottom")

    # Right: the same samples, per seed.  x is the number of antigen residues
    # touched relative to the real epitope's size, NOT the per-example median
    # contact count -- a median would put all three seeds of an example at one
    # x and hide the very thing the panel is about.
    for e in exs:
        # The real epitope size: from epitope.csv, whose "real" row the
        # backfill wrote with seed "-".  summary.csv for this run predates
        # ep_n, so it cannot supply it.
        real_n = next((v[1] for (e2, ph, sd), v in ep.items()
                       if e2 == e and ph == "real"), 0)
        for sd in seeds:
            rec, touched = ep.get((e, "after", sd), (float("nan"), 0))
            hit = rec >= 50
            axr.plot([touched / real_n if real_n else np.nan], [rec], "o", ms=10,
                     color=C_VH if hit else SURFACE,
                     mec=C_VH if hit else CRIT, mew=1.7, zorder=3)
    axr.axvline(1.0, color=INK3, lw=0.9, ls=(0, (4, 3)), zorder=1)
    axr.axhline(50, color=INK3, lw=0.9, ls=(0, (4, 3)), zorder=1)
    axr.set_xlabel("antigen residues touched, relative to the real epitope")
    axr.set_ylabel("epitope recall (%)")
    axr.set_ylim(-10, 112)
    axr.set_xlim(0.1, 1.5)
    axr.grid(True, color=INK3, alpha=0.14, lw=0.6)
    axr.set_axisbelow(True)
    axr.set_title("Touching the right amount is not touching the right place",
                  fontsize=12.5, color=INK, fontweight="bold", loc="left", pad=48)
    axr.text(0, 1.012, "At the dashed line a design touches as many antigen\n"
             "residues as the real complex. Three of those share none of them.",
             transform=axr.transAxes, fontsize=9, color=INK2, va="bottom")
    axr.annotate("right size,\nwrong face", xy=(1.0, 0), xytext=(1.30, 22),
                 fontsize=9, color=CRIT, ha="center",
                 arrowprops=dict(arrowstyle="->", color=CRIT, lw=1.1,
                                 connectionstyle="arc3,rad=-0.25"))
    axr.legend(handles=[
        Line2D([], [], marker="o", color=C_VH, lw=0, ms=9,
               label="recovers ≥ half the epitope"),
        Line2D([], [], marker="o", color=SURFACE, mec=CRIT, mew=1.7, lw=0, ms=9,
               label="misses it"),
    ], loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2,
        frameon=False, fontsize=9, labelcolor=INK2)

    fig.tight_layout()
    p = os.path.join(out, "epitope_recall.png")
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


def main():
    os.makedirs(OUT, exist_ok=True)
    if not os.path.isdir(RUN):
        print(f"no run at {RUN}")
        return 2
    made = []
    for fn, args in ((fig_loss_and_separation, (RUN, LOSS_CSV, OUT)),
                     (fig_cent_d, (RUN, OUT)),
                     (fig_epitope, (RUN, OUT)),
                     (fig_gallery, (RUN, OUT)),
                     (fig_footprint, (RUN, OUT)),
                     (fig_sse_barcode, (RUN, OUT)),
                     (fig_chain_collision, (OUT,)),
                     (fig_progress, (RUN, OUT)),
                     (fig_heldout, (OUT,)),
                     (fig_hotspot_ablation, (OUT,))):
        try:
            p = fn(*args)
            if p:
                made.append(p)
                print(f"wrote {p}")
        except Exception as exc:
            print(f"{fn.__name__} failed: {type(exc).__name__}: {exc}")
    return 0 if made else 1



# -- figure 4: the contact sheet ----------------------------------------------


def fig_gallery(run, out):
    """Every complex, every phase, one frame per example.

    The per-example numbers say the collapse is uniform and the recovery is
    uniform.  A reader should be able to check that claim by eye rather than
    take it from a table -- and the one example whose failure mode is
    different (1k4c, a helical bundle rather than a fused Fv) is visible
    immediately here and invisible in cent_d alone.
    """
    s = read_summary(run)
    exs = sorted({e for e, _ in s})
    phases = [("real", "real Fv"), ("before_seed0", "frozen"), ("after_seed0", "trained")]

    fig, axes = plt.subplots(len(exs), 3, figsize=(7.6, 2.25 * len(exs)))
    for r, e in enumerate(exs):
        ex_dir = os.path.join(run, e)
        basis = basis_from(ca_by_chain(os.path.join(ex_dir, "real_complex.pdb")))
        rendered = panel_images(out, e, [t for t, _ in phases])
        for c, (tag, label) in enumerate(phases):
            ax = axes[r, c]
            if tag in rendered:
                ax.imshow(rendered[tag])
                ax.set_axis_off()
            else:
                draw_structure(ax, os.path.join(ex_dir, f"{tag}_complex.pdb"), basis)
            if r == 0:
                ax.set_title(label, fontsize=10.5, color=INK, pad=8)
            key = {"real": "real", "before_seed0": "before", "after_seed0": "after"}[tag]
            cd = s[(e, key)]["cent_d"]
            # Against this example's OWN real value, not a fixed threshold:
            # 1k4c's frozen sample is 12 A, which is neither collapsed nor
            # correct, and a <10 rule would have called it a success.
            real_cd = s[(e, "real")]["cent_d"]
            col = INK2 if key == "real" else (GOOD if abs(cd - real_cd) < 2 else CRIT)
            ax.text(0.5, 0.015, f"{cd:.1f} Å", transform=ax.transAxes, ha="center",
                    va="bottom", fontsize=9, color=col, fontweight="bold")
        axes[r, 0].text(-0.08, 0.5, e, transform=axes[r, 0].transAxes,
                        rotation=90, ha="center", va="center",
                        fontsize=9.5, color=INK)

    fig.suptitle("Five complexes, one adapter set", x=0.065, y=0.985,
                 ha="left", fontsize=13.5, color=INK, fontweight="bold")
    fig.text(0.065, 0.966,
             "VH blue, VL orange, antigen grey. Numbers are VH–VL centroid distance.\n"
             "All three panels of a row share one camera, so a binder drawn somewhere "
             "else really is somewhere else.\n"
             "Two things only the pictures show: 1k4c's frozen sample is a helical "
             "bundle rather than a fused Fv, and the trained\n"
             "1k4c and 1bj1 binders dock on a different part of the antigen than the "
             "real ones despite 0.3 Å per-chain RMSD.",
             fontsize=8.5, color=INK2, va="top")
    fig.tight_layout(rect=[0.02, 0, 1, 0.895])
    p = os.path.join(out, "gallery.png")
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


# -- figure 5: the epitope footprint ------------------------------------------


def fig_footprint(run, out, example="1bj1_H_L"):
    """Where on the antigen each design actually landed.

    The clearest statement of the pose failure: the same antigen, the same
    adapters, three seeds, and two completely different faces.  Antigen
    residues are drawn in their own projection; the real epitope is outlined
    and each design's footprint filled.
    """
    ex_dir = os.path.join(run, example)
    real_ch = ca_by_chain(os.path.join(ex_dir, "real_complex.pdb"))
    ag = real_ch["A"]
    # Project the ANTIGEN on its own axes: this figure is about the antigen's
    # surface, not the binder's.
    c = ag.mean(0)
    _, _, vt = np.linalg.svd(ag - c, full_matrices=False)
    B = vt[:2]
    P = (ag - c) @ B.T

    def footprint(path):
        d = ca_by_chain(path)
        b = np.concatenate([d[k] for k in ("H", "L") if k in d])
        dist = np.linalg.norm(ag[:, None] - b[None, :], axis=-1)
        return (dist < 8.0).any(axis=1)

    real_fp = footprint(os.path.join(ex_dir, "real_complex.pdb"))
    seeds = [0, 1, 2]
    fig, axes = plt.subplots(1, 4, figsize=(13.0, 3.9))

    panels = [("the real epitope", real_fp, None)] + [
        (f"seed {sd}", footprint(os.path.join(ex_dir, f"after_seed{sd}_complex.pdb")), sd)
        for sd in seeds]

    for ax, (label, fp, sd) in zip(axes, panels):
        ax.plot(P[:, 0], P[:, 1], color=C_AG, lw=0.8, zorder=1, alpha=0.9)
        ax.scatter(P[~fp, 0], P[~fp, 1], s=14, c=C_AG, zorder=2, linewidths=0)
        if sd is None:
            col, n_sh = INK, None
        else:
            shared = int((fp & real_fp).sum())
            col = C_VH if shared >= 0.5 * real_fp.sum() else CRIT
            n_sh = shared
        ax.scatter(P[fp, 0], P[fp, 1], s=52, c=col, zorder=3,
                   edgecolors=SURFACE, linewidths=1.0)
        # The real epitope outlined in every panel, so a design's footprint is
        # always read against where it should have been.
        if sd is not None:
            ax.scatter(P[real_fp, 0], P[real_fp, 1], s=130, facecolors="none",
                       edgecolors=INK, linewidths=1.1, zorder=2, alpha=0.65)
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.set_title(label, fontsize=11, color=INK, pad=6)
        note = (f"{int(fp.sum())} residues" if sd is None
                else f"{int(fp.sum())} touched · {n_sh} of {int(real_fp.sum())} shared")
        ax.text(0.5, -0.02, note, transform=ax.transAxes, ha="center", va="top",
                fontsize=9, color=col if sd is not None else INK2,
                fontweight="bold" if sd is not None else "normal")

    fig.suptitle(f"The same antigen, the same adapters, two different faces  ({example})",
                 x=0.012, y=0.985, ha="left", fontsize=13.5, color=INK, fontweight="bold")
    fig.text(0.012, 0.915,
             "Each dot is an antigen residue, projected on the antigen's own axes. "
             "Filled dots are what the binder touches; thin rings mark the real epitope.",
             fontsize=9, color=INK2, va="top")
    fig.tight_layout(rect=[0, 0.02, 1, 0.88])
    p = os.path.join(out, "epitope_footprint.png")
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


# -- figure 6: the secondary-structure barcode --------------------------------


def fig_sse_barcode(run, out):
    """Per-residue secondary structure, before and after, for every example.

    `sheet 0.0 -> 40.4 %` is a summary of this picture.  The picture also
    shows WHERE: 1k4c's frozen sample is helix end to end, and training
    replaces it with the strand pattern of an Ig domain rather than adding
    strands to a helical scaffold.
    """
    import biotite.structure as struc
    from biotite.structure.io.pdb import PDBFile

    s = read_summary(run)
    exs = sorted({e for e, _ in s})
    phases = [("before_seed0", "frozen"), ("after_seed0", "trained"), ("real", "real")]
    # Sheet and helix are states, not series: a two-colour status-like pair,
    # with coil receding into the surface.
    COL = {"b": C_VH, "a": C_VL, "c": "#e4e3de"}

    fig, axes = plt.subplots(len(exs), 1, figsize=(10.2, 1.52 * len(exs)), sharex=True)
    for ax, e in zip(axes, exs):
        for k, (tag, label) in enumerate(phases):
            path = os.path.join(run, e, f"{tag}.pdb")
            try:
                arr = PDBFile.read(path).get_structure(model=1)
                arr = arr[struc.filter_amino_acids(arr)]
                sse = struc.annotate_sse(arr)
            except Exception:
                continue
            y = len(phases) - 1 - k
            for i, ch in enumerate(sse):
                ax.add_patch(plt.Rectangle((i, y - 0.34), 1.0, 0.68,
                                           color=COL.get(str(ch), COL["c"]),
                                           linewidth=0))
            pct = (sse == "b").mean() * 100 if len(sse) else float("nan")
            ax.text(-4, y, label, ha="right", va="center", fontsize=8.5, color=INK2)
            ax.text(len(sse) + 4, y, f"{pct:.0f}% β", ha="left", va="center",
                    fontsize=8.5, color=INK, fontweight="bold")
        ax.set_xlim(-46, 268)
        ax.set_ylim(-0.6, len(phases) - 0.4)
        ax.set_yticks([])
        ax.set_axis_off()
        ax.text(-46, len(phases) - 0.35, e, fontsize=9.5, color=INK, va="center")

    axes[-1].set_axis_on()
    axes[-1].set_yticks([])
    for sp in ("left", "right", "top"):
        axes[-1].spines[sp].set_visible(False)
    axes[-1].set_xlabel("residue index along the binder (VH then VL)")
    axes[-1].set_xlim(-46, 268)

    fig.suptitle("Training rebuilds the fold, not just the spacing", x=0.012, y=0.985,
                 ha="left", fontsize=13.5, color=INK, fontweight="bold")
    fig.text(0.012, 0.945,
             "Per-residue secondary structure. 1k4c's frozen sample is helix end to end; "
             "training replaces it with the strand pattern of an Ig domain.",
             fontsize=9, color=INK2, va="top")
    fig.legend(handles=[
        Line2D([], [], color=C_VH, lw=7, label="β strand"),
        Line2D([], [], color=C_VL, lw=7, label="α helix"),
        Line2D([], [], color=COL["c"], lw=7, label="coil"),
    ], loc="upper right", bbox_to_anchor=(0.99, 0.995), frameon=False,
        ncol=3, fontsize=9, handlelength=1.4, labelcolor=INK2)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    p = os.path.join(out, "sse_barcode.png")
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


# -- figure 7: the chain-index collision --------------------------------------


def fig_chain_collision(out, n_h=116, n_l=107, sat=62, offset=500):
    """What rel_seq_sep saw before and after the offset.

    The bug behind the collapse, drawn.  `SequenceSeparationPairFeat` bins
    residue_pdb_idx[i] - residue_pdb_idx[j] with no chain term, and stage 6
    renumbers every chain from 1.  VH residue i and VL residue i therefore
    came out at separation ZERO -- the diagonal bin, the feature's way of
    saying "these are the same residue".  The off-diagonal stripe in the left
    panel is the model being told the two domains are one chain.
    """
    def sep_matrix(off):
        idx = np.concatenate([np.arange(1, n_h + 1), np.arange(1, n_l + 1) + off])
        return np.clip(idx[:, None] - idx[None, :], -sat, sat)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.6))
    fig.subplots_adjust(top=0.70, bottom=0.14)
    for ax, (off, label) in zip(axes, ((0, "stage 6 as built"),
                                       (offset, f"with the +{offset} offset"))):
        m = sep_matrix(off)
        im = ax.imshow(m, cmap="RdBu_r", vmin=-sat, vmax=sat, interpolation="nearest")
        ax.axhline(n_h - 0.5, color=INK, lw=0.9)
        ax.axvline(n_h - 0.5, color=INK, lw=0.9)
        ax.set_title(label, fontsize=11.5, color=INK, pad=10)
        ax.set_xticks([n_h / 2, n_h + n_l / 2], ["VH", "VL"], fontsize=9.5)
        ax.set_yticks([n_h / 2, n_h + n_l / 2], ["VH", "VL"], fontsize=9.5)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        if off == 0:
            # Point at the pale stripe running through the VH x VL block: that
            # stripe IS the bug -- cross-domain pairs landing in the zero bin.
            ax.annotate("every VH residue i reads as the\nSAME residue as VL residue i",
                        xy=(n_h + 34, 34), xycoords="data",
                        xytext=(0.5, -0.115), textcoords="axes fraction",
                        ha="center", va="top",
                        fontsize=9.5, color=CRIT, fontweight="bold",
                        arrowprops=dict(arrowstyle="->", color=CRIT, lw=1.3,
                                        connectionstyle="arc3,rad=0.15"))
        else:
            ax.text(0.5, -0.115, "every cross-domain pair now saturates",
                    transform=ax.transAxes, ha="center", va="top",
                    fontsize=9.5, color=GOOD, fontweight="bold")

    cb = fig.colorbar(im, ax=axes, fraction=0.028, pad=0.02,
                      ticks=[-sat, 0, sat])
    cb.ax.set_yticklabels([f"−{sat}", "0", f"+{sat}"], fontsize=9, color=INK2)
    cb.set_label("binned sequence separation", fontsize=9.5, color=INK2)
    cb.outline.set_visible(False)

    fig.suptitle("The two domains were being told they were one chain",
                 x=0.012, y=0.985, ha="left", fontsize=13.5, color=INK,
                 fontweight="bold")
    fig.text(0.012, 0.925,
             "rel_seq_sep bins residue_pdb_idx[i] − residue_pdb_idx[j] with no chain term, "
             "and stage 6 renumbers every chain from 1.\n"
             "Fixing it moved the overfit's starting point from 1.0 Å with 109 clashing "
             "CA pairs to 3.1 Å with none.",
             fontsize=9, color=INK2, va="top")
    p = os.path.join(out, "chain_index_collision.png")
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


# -- figure 8: where the project actually stands -------------------------------

# Status colours are reserved and always ship with a label, never colour alone.
ST_DONE, ST_OPEN, ST_WAIT = "#0ca30c", "#d03b3b", "#fab219"


def fig_progress(run, out):
    """Three questions, and which of them the measurements have answered.

    Deliberately not a success chart.  Two of the three are settled and the
    third is not, and a figure that showed only the first two would be read as
    a claim the data does not support: every number here comes from examples
    the adapters were TRAINED on, so it measures capacity, not design.
    """
    s = read_summary(run)
    exs = sorted({e for e, _ in s})

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.6))

    # (a) Can it build a separated Fv?  The measured stages, in order.
    ax = axes[0]
    stages = [
        ("frozen prior\n(chain-index bug)", 1.02, ST_OPEN),
        ("+ chain-index offset", 3.13, ST_OPEN),
        ("+ LoRA, 1 complex", 22.83, ST_DONE),
        ("+ LoRA, 5 complexes", float(np.median([s[(e, "after")]["cent_d"] for e in exs])),
         ST_DONE),
    ]
    y = np.arange(len(stages))[::-1]
    real_md = float(np.median([s[(e, "real")]["cent_d"] for e in exs]))
    ax.axvspan(real_md - 1, real_md + 1, color=ST_DONE, alpha=0.10, zorder=0)
    ax.axvline(real_md, color=INK, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.text(real_md, len(stages) - 0.35, " real Fv", fontsize=8.5, color=INK, va="center")
    for yi, (lab, v, col) in zip(y, stages):
        ax.plot([0, v], [yi, yi], color=INK3, lw=1.2, alpha=0.4, zorder=2)
        ax.plot([v], [yi], "o", ms=10, color=col, mec=SURFACE, mew=1.6, zorder=3)
        ax.annotate(f"{v:.1f}", (v, yi), textcoords="offset points", xytext=(11, 0),
                    ha="left", va="center", fontsize=8.5, color=INK,
                    fontweight="bold")
    ax.set_yticks(y, [lab for lab, _, _ in stages], fontsize=8.5)
    ax.set_xlabel("VH–VL centroid distance (Å)")
    ax.set_xlim(0, 27)
    ax.set_title("Can it build a separated Fv?", fontsize=11.5, color=INK,
                 fontweight="bold", loc="left", pad=34)
    ax.text(0, 1.035, "SETTLED — on complexes it was trained on",
            transform=ax.transAxes, fontsize=9, color=ST_DONE, va="bottom",
            fontweight="bold")

    # (b) Is the thing it builds an immunoglobulin?
    ax = axes[1]
    w = 0.34
    xs = np.arange(len(exs))
    bef = [s[(e, "before")]["sheet"] for e in exs]
    aft = [s[(e, "after")]["sheet"] for e in exs]
    real = [s[(e, "real")]["sheet"] for e in exs]
    ax.bar(xs - w / 2, bef, w, color=C_VL, label="frozen", zorder=2)
    ax.bar(xs + w / 2, aft, w, color=C_VH, label="trained", zorder=2)
    ax.plot(xs, real, "_", ms=18, mew=2.2, color=INK, label="real", zorder=4, lw=0)
    # A zero-height bar draws nothing, and 1k4c's frozen 0% beta is the single
    # most informative value in the panel -- it is the helical bundle.
    for xi, v in zip(xs - w / 2, bef):
        if v < 1.0:
            ax.annotate("0%\n(all helix)", (xi, 0), textcoords="offset points",
                        xytext=(0, 6), ha="center", va="bottom", fontsize=8,
                        color=C_VL, fontweight="bold")
    ax.set_xticks(xs, [e.split("_")[0] for e in exs], fontsize=8.5)
    ax.set_ylabel("β-sheet content (%)")
    ax.set_ylim(0, 58)
    ax.grid(True, axis="y", color=INK3, alpha=0.15, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("Is it an immunoglobulin fold?", fontsize=11.5, color=INK,
                 fontweight="bold", loc="left", pad=34)
    ax.text(0, 1.035, "SETTLED — per-chain RMSD 0.19–0.43 Å",
            transform=ax.transAxes, fontsize=9, color=ST_DONE, va="bottom",
            fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK2, ncol=3,
              loc="upper center", bbox_to_anchor=(0.5, -0.14))

    # (c) Does it bind the right place?  It does not, reliably.
    ax = axes[2]
    ep = read_epitope(run)
    recs = [v[0] for (e, ph, sd), v in ep.items() if ph == "after"]
    if recs:
        ax.hist(recs, bins=np.arange(-5, 115, 10), color=C_VH, zorder=2,
                edgecolor=SURFACE, linewidth=1.2)
        ax.axvline(50, color=INK, lw=1.2, ls=(0, (4, 3)), zorder=3)
        hit = sum(1 for v in recs if v >= 50)
        ax.text(0.98, 0.94, f"{hit} of {len(recs)} samples\nrecover half the epitope",
                transform=ax.transAxes, ha="right", va="top", fontsize=9.5,
                color=INK, fontweight="bold")
    ax.set_xlabel("epitope recall (%)")
    ax.set_ylabel("samples")
    ax.grid(True, axis="y", color=INK3, alpha=0.15, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("Does it bind the right place?", fontsize=11.5, color=INK,
                 fontweight="bold", loc="left", pad=34)
    ax.text(0, 1.035, "OPEN — and no epitope was ever specified",
            transform=ax.transAxes, fontsize=9, color=ST_OPEN, va="bottom",
            fontweight="bold")

    fig.suptitle("Where the project stands", x=0.008, y=0.985, ha="left",
                 fontsize=14, color=INK, fontweight="bold")
    fig.text(0.008, 0.935,
             "Every number here is measured on the five complexes the adapters were "
             "TRAINED on, so it shows capacity, not design. "
             "Generalisation is the held-out run, which is a separate question.",
             fontsize=9, color=INK2, va="top")
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    p = os.path.join(out, "progress.png")
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


# -- figures 9-10: the held-out evaluation ------------------------------------


def read_eval(eval_dir):
    """{example_id: {"real": row, "gen": [rows per seed]}} from eval_split."""
    p = os.path.join(eval_dir, "summary.csv")
    if not os.path.exists(p):
        return {}
    out = {}
    with open(p) as fh:
        for r in csv.DictReader(fh):
            e = r["example_id"]
            row = {k: (float(v) if v not in ("", None) else float("nan"))
                   for k, v in r.items() if k not in ("example_id", "phase", "seed")}
            d = out.setdefault(e, {"real": None, "gen": []})
            if r["phase"] == "real":
                d["real"] = row
            else:
                d["gen"].append(row)
    return out


def fig_heldout(out, trained_dir=None, baseline_dir=None, split="test"):
    """The only figure that can speak to design rather than reproduction.

    Reads eval_split output for examples the adapters never saw.  The
    untrained baseline is plotted beside the trained model wherever it exists,
    because a held-out number alone says nothing: the question is whether the
    adapters beat the frozen checkpoint on structures neither has seen.
    """
    trained_dir = trained_dir or os.path.join(
        os.path.dirname(out), f"eval_{split}_trained")
    baseline_dir = baseline_dir or os.path.join(
        os.path.dirname(out), f"eval_{split}_untrained")
    tr, bl = read_eval(trained_dir), read_eval(baseline_dir)
    if not tr:
        return None

    exs = sorted(tr)
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.8))

    def med(rows, k):
        v = [r[k] for r in rows if not np.isnan(r[k])]
        return float(np.median(v)) if v else float("nan")

    # (a) cent_d error against each example's own real value.
    ax = axes[0]
    y = np.arange(len(exs))[::-1]
    for yi, e in zip(y, exs):
        real_cd = tr[e]["real"]["cent_d"]
        t = abs(med(tr[e]["gen"], "cent_d") - real_cd)
        ax.plot([0, t], [yi, yi], color=INK3, lw=1.2, alpha=0.4, zorder=1)
        ax.plot([t], [yi], "o", ms=9, color=C_VH, mec=SURFACE, mew=1.5, zorder=3,
                label="trained" if yi == y[0] else None)
        if e in bl and bl[e]["real"]:
            b = abs(med(bl[e]["gen"], "cent_d") - bl[e]["real"]["cent_d"])
            ax.plot([b], [yi], "o", ms=9, color=C_VL, mec=SURFACE, mew=1.5, zorder=2,
                    label="frozen checkpoint" if yi == y[0] else None)
    ax.axvline(2.0, color=INK3, lw=0.9, ls=(0, (4, 3)))
    ax.set_yticks(y, exs, fontsize=8.5)
    ax.set_xlabel("|cent_d − real| (Å)")
    ax.set_title("Held-out VH–VL geometry", fontsize=11.5, color=INK,
                 fontweight="bold", loc="left", pad=24)
    ax.text(0, 1.02, f"{len(exs)} complexes the adapters never saw",
            transform=ax.transAxes, fontsize=9, color=INK2, va="bottom")
    ax.grid(True, axis="x", color=INK3, alpha=0.15, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK2, loc="lower right")

    # (b) per-chain RMSD and sheet, trained against real.
    ax = axes[1]
    rh = [med(tr[e]["gen"], "rmsd_h") for e in exs]
    rl = [med(tr[e]["gen"], "rmsd_l") for e in exs]
    xs = np.arange(len(exs))
    w = 0.34
    ax.bar(xs - w / 2, rh, w, color=C_VH, label="VH", zorder=2)
    ax.bar(xs + w / 2, rl, w, color=C_VL, label="VL", zorder=2)
    ax.axhline(2.0, color=INK, lw=1.1, ls=(0, (4, 3)), zorder=3)
    ax.text(len(exs) - 0.5, 2.05, "2 Å", fontsize=8.5, color=INK, ha="right", va="bottom")
    ax.set_xticks(xs, [e.split("_")[0] for e in exs], fontsize=8.5, rotation=45)
    ax.set_ylabel("per-chain superposed RMSD (Å)")
    ax.set_title("Held-out fold accuracy", fontsize=11.5, color=INK,
                 fontweight="bold", loc="left", pad=24)
    ax.text(0, 1.02, "against the true VH and VL domains",
            transform=ax.transAxes, fontsize=9, color=INK2, va="bottom")
    ax.grid(True, axis="y", color=INK3, alpha=0.15, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK2, ncol=2)

    # (c) epitope recall, every held-out sample.
    ax = axes[2]
    t_rec = [r["ep_rec"] for e in exs for r in tr[e]["gen"] if not np.isnan(r["ep_rec"])]
    b_rec = [r["ep_rec"] for e in bl for r in bl[e]["gen"] if not np.isnan(r["ep_rec"])]
    bins = np.arange(-5, 115, 10)
    if b_rec:
        ax.hist(b_rec, bins=bins, color=C_VL, alpha=0.55, zorder=2,
                edgecolor=SURFACE, linewidth=1.0, label="frozen checkpoint")
    ax.hist(t_rec, bins=bins, color=C_VH, alpha=0.85, zorder=3,
            edgecolor=SURFACE, linewidth=1.0, label="trained")
    ax.axvline(50, color=INK, lw=1.1, ls=(0, (4, 3)), zorder=4)
    if t_rec:
        hit = sum(1 for v in t_rec if v >= 50)
        ax.text(0.98, 0.94, f"trained: {hit} of {len(t_rec)}\nrecover half the epitope",
                transform=ax.transAxes, ha="right", va="top", fontsize=9.5,
                color=INK, fontweight="bold")
    ax.set_xlabel("epitope recall (%)")
    ax.set_ylabel("held-out samples")
    ax.set_title("Held-out epitope recovery", fontsize=11.5, color=INK,
                 fontweight="bold", loc="left", pad=24)
    ax.text(0, 1.02, "the metric that distinguishes design from reproduction",
            transform=ax.transAxes, fontsize=9, color=INK2, va="bottom")
    ax.grid(True, axis="y", color=INK3, alpha=0.15, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK2, loc="upper left")

    fig.suptitle(f"Held out: {len(exs)} complexes the model never trained on",
                 x=0.008, y=0.985, ha="left", fontsize=14, color=INK,
                 fontweight="bold")
    fig.text(0.008, 0.935,
             "Carved by whole antigen homology groups, so no held-out antigen is a "
             "near-copy of a training one.",
             fontsize=9, color=INK2, va="top")
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    p = os.path.join(out, "heldout.png")
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


# -- figure 11: the hotspot ablation ------------------------------------------


def fig_hotspot_ablation(out, run_off=None, run_on=None):
    """Does telling the model where to bind fix the pose?

    The two runs differ in one thing: ContactTransform supplying 3-8 epitope
    hotspots.  Same five complexes, same 4000 steps, same three seeds, same
    adapters.  Paired per sample, because the interesting quantity is whether
    a given (example, seed) moved, not whether the averages differ.
    """
    run_off = run_off or "script_utils/framework_cond/out/overfit_5ex_ag2"
    run_on = run_on or "script_utils/framework_cond/out/overfit_5ex_hs"
    a, b = read_epitope(run_off), read_epitope(run_on)
    if not a or not b:
        return None
    exs = sorted({e for e, ph, _ in a if ph == "after"})
    seeds = sorted({sd for _, ph, sd in a if ph == "after"})

    fig, (axl, axr) = plt.subplots(1, 2, figsize=(12.2, 5.0),
                                   gridspec_kw={"width_ratios": [1.25, 1]})

    # Left: every sample, paired.  A line that rises is a sample the hotspots
    # rescued; one that falls is a sample they cost.
    xs = [0, 1]
    n_up = n_down = 0
    for e in exs:
        for sd in seeds:
            va = a.get((e, "after", sd), (float("nan"), 0))[0]
            vb = b.get((e, "after", sd), (float("nan"), 0))[0]
            if np.isnan(va) or np.isnan(vb):
                continue
            up = vb > va
            n_up += up
            n_down += vb < va
            axl.plot(xs, [va, vb], color=C_VH if up else C_VL, lw=1.4,
                     alpha=0.75, zorder=2, solid_capstyle="round")
            axl.plot(xs, [va, vb], "o", ms=6, color=C_VH if up else C_VL,
                     mec=SURFACE, mew=1.2, zorder=3)
    axl.axhline(50, color=INK3, lw=0.9, ls=(0, (4, 3)), zorder=1)
    axl.set_xticks(xs, ["no hotspots", "3–8 hotspots"], fontsize=10)
    axl.set_xlim(-0.35, 1.35)
    axl.set_ylim(-8, 108)
    axl.set_ylabel("epitope recall (%)")
    axl.grid(True, axis="y", color=INK3, alpha=0.15, lw=0.6)
    axl.set_axisbelow(True)
    axl.set_title("Telling the model where to bind fixes the pose",
                  fontsize=12.5, color=INK, fontweight="bold", loc="left", pad=46)
    axl.text(0, 1.012, f"Each line is one (complex, seed). {n_up} improved, "
             f"{n_down} got worse.\nThe three zero-recall samples are gone.",
             transform=axl.transAxes, fontsize=9, color=INK2, va="bottom")
    axl.legend(handles=[
        Line2D([], [], color=C_VH, lw=2.2, label="improved"),
        Line2D([], [], color=C_VL, lw=2.2, label="got worse"),
    ], loc="lower right", frameon=False, fontsize=9, labelcolor=INK2)

    # Right: the summary the left panel supports.
    arms = [("no hotspots", [v[0] for (e, ph, sd), v in a.items() if ph == "after"], C_VL),
            ("3–8 hotspots", [v[0] for (e, ph, sd), v in b.items() if ph == "after"], C_VH)]
    for i, (lab, vals, col) in enumerate(arms):
        vals = [v for v in vals if not np.isnan(v)]
        jitter = (np.arange(len(vals)) % 5 - 2) * 0.035
        axr.plot(np.full(len(vals), i) + jitter, vals, "o", ms=8, color=col,
                 mec=SURFACE, mew=1.2, alpha=0.9, zorder=3)
        axr.plot([i - 0.22, i + 0.22], [np.median(vals)] * 2, color=INK, lw=2.4,
                 zorder=4, solid_capstyle="round")
        axr.annotate(f"median {np.median(vals):.0f}%", (i, np.median(vals)),
                     textcoords="offset points", xytext=(0, 14), ha="center",
                     fontsize=9.5, color=INK, fontweight="bold")
        hit = sum(1 for v in vals if v >= 50)
        axr.annotate(f"{hit}/{len(vals)} ≥ 50%", (i, -9), ha="center",
                     fontsize=9, color=col, fontweight="bold")
    axr.axhline(50, color=INK3, lw=0.9, ls=(0, (4, 3)), zorder=1)
    axr.set_xticks([0, 1], [a_[0] for a_ in arms], fontsize=10)
    axr.set_xlim(-0.5, 1.5)
    axr.set_ylim(-12, 112)
    axr.set_ylabel("epitope recall (%)")
    axr.grid(True, axis="y", color=INK3, alpha=0.15, lw=0.6)
    axr.set_axisbelow(True)
    axr.set_title("Median 50% → 78%", fontsize=12.5, color=INK,
                  fontweight="bold", loc="left", pad=46)
    axr.text(0, 1.012, "All 15 samples per arm. Geometry was unaffected:\n"
             "per-chain RMSD 0.19–0.64 Å, framework recovery 100%.",
             transform=axr.transAxes, fontsize=9, color=INK2, va="bottom")

    fig.tight_layout()
    p = os.path.join(out, "hotspot_ablation.png")
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p

if __name__ == "__main__":
    sys.exit(main())
