"""Ray-traced cartoons of the sampled structures, for the figures.

A CA trace shows that two domains moved apart.  A cartoon shows what they
moved into -- whether the thing the adapters built is an immunoglobulin fold
or a bundle of helices of about the right size, which is the distinction the
`sheet` metric exists to catch and the one a reader should be able to make by
eye.

Every phase of an example is rendered from ONE camera.  The view is taken from
the real complex and replayed for the generated ones, which is sound because
they share a frame (`coords_nm`, target-centred) -- the antigen is byte
identical across them.  Rendering each with its own `orient` would let a
camera move masquerade as a change in the structure.

PyMOL needs numpy 2 and the project is pinned to 1.26, so this runs out of its
own interpreter and never imports anything from the project:

    uv venv .pymolenv && uv pip install --python .pymolenv/bin/python pymol-open-source
    .pymolenv/bin/python script_utils/render_pymol.py

It writes `<figures>/structures/<example>__<tag>.png` with a transparent
background, so the figure code composites them onto its own surface.
"""

from __future__ import annotations

import os
import sys

RUN = os.environ.get("FIG_RUN", "script_utils/framework_cond/out/overfit_5ex_ag2")
OUT = os.environ.get("FIG_OUT", "script_utils/framework_cond/out/figures")
TAGS = os.environ.get("PM_TAGS", "real,before_seed0,after_seed0").split(",")
W = int(os.environ.get("PM_W", "1100"))
H = int(os.environ.get("PM_H", "950"))

# The same validated slots the charts use, as PyMOL 0-1 RGB.
COL = {
    "H": (0x2a / 255, 0x78 / 255, 0xd6 / 255),   # blue
    "L": (0xeb / 255, 0x68 / 255, 0x34 / 255),   # orange
    "A": (0xb0 / 255, 0xaf / 255, 0xa8 / 255),   # neutral grey: conditioning
}


def setup(cmd):
    cmd.set("ray_opaque_background", 0)
    cmd.set("antialias", 2)
    cmd.set("ray_shadows", 0)
    cmd.set("specular", 0.15)
    cmd.set("ambient", 0.17)
    cmd.set("direct", 0.72)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("cartoon_transparency", 0.0)
    cmd.set("ray_trace_mode", 0)
    cmd.set("orthoscopic", 1)
    for n, rgb in COL.items():
        cmd.set_color(f"ab_{n}", list(rgb))


def style(cmd, obj):
    cmd.hide("everything", obj)
    cmd.show("cartoon", obj)
    for ch in ("H", "L", "A"):
        sel = f"{obj} and chain {ch}"
        if cmd.count_atoms(sel):
            cmd.color(f"ab_{ch}", sel)
    # The antigen is given, not designed: it recedes so the binder reads first.
    if cmd.count_atoms(f"{obj} and chain A"):
        cmd.set("cartoon_transparency", 0.55, f"{obj} and chain A")


def render_example(cmd, run, example, tags, out_dir):
    """Every phase of one example, from one camera that frames all of them.

    Two passes.  The first loads every phase at once and picks a camera: the
    ORIENTATION comes from the real binder, so the VH/VL arrangement is what
    the view is chosen to display, and the ZOOM comes from all phases
    together, so the collapsed sample -- which sits elsewhere and is the whole
    point of the comparison -- is not cropped out of its own panel.
    """
    cmd.delete("all")
    setup(cmd)

    objs = {}
    for tag in tags:
        src = os.path.join(run, example, f"{tag}_complex.pdb")
        if not os.path.exists(src):
            src = os.path.join(run, example, f"{tag}.pdb")
            if not os.path.exists(src):
                continue
        obj = "o_" + "".join(ch if ch.isalnum() else "_" for ch in tag)
        cmd.load(src, obj)
        style(cmd, obj)
        objs[tag] = obj
    if not objs:
        return []

    anchor = objs.get("real", next(iter(objs.values())))
    cmd.orient(f"{anchor} and chain H+L")
    cmd.zoom("all", buffer=2.0, complete=1)
    view = cmd.get_view()

    made = []
    for tag, obj in objs.items():
        cmd.disable("all")
        cmd.enable(obj)
        cmd.set_view(view)
        dst = os.path.join(out_dir, f"{example}__{tag}.png")
        cmd.png(dst, width=W, height=H, dpi=200, ray=1)
        made.append(dst)
        print(f"  {os.path.basename(dst)}")
    return made


def main():
    import pymol
    from pymol import cmd

    pymol.finish_launching(["pymol", "-qc"])
    out_dir = os.path.join(OUT, "structures")
    os.makedirs(out_dir, exist_ok=True)
    if not os.path.isdir(RUN):
        print(f"no run at {RUN}")
        return 2
    examples = sorted(d for d in os.listdir(RUN) if os.path.isdir(os.path.join(RUN, d))
                      and d != "inputs")
    n = 0
    for e in examples:
        print(e)
        n += len(render_example(cmd, RUN, e, TAGS, out_dir))
    print(f"\n{n} images in {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
