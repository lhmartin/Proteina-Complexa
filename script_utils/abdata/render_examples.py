"""Ray-traced panels of real dataset examples, for the build figures.

The curation numbers are abstract until someone sees what a kept example and a
rejected one actually look like.  Two things are rendered:

  anatomy__<example>.png   one kept complex, coloured the way the build thinks
                           about it: framework (what the LoRA conditions on),
                           CDRs (what it generates), antigen, epitope.
  iface__<example>.png     one complex per interface verdict, from the same
                           kind of camera, so the 871 / 506 / 264 A^2 spread is
                           a picture rather than three numbers.
  gal__<example>.png       a thumbnail of one kept example, same camera rule
                           and same colours for all of them, so a grid of
                           sixteen shows what the dataset IS rather than how
                           it was made.

PyMOL needs numpy 2 and the project is pinned to 1.26, so this runs out of its
own interpreter and never imports anything from the project:

    uv venv .pymolenv && uv pip install --python .pymolenv/bin/python pymol-open-source
    .pymolenv/bin/python script_utils/abdata/render_examples.py

Residue roles come from the build's own framework sidecar, read as plain
parquet via pyarrow, so the picture cannot disagree with the dataset.  Output
is transparent PNG; the figure script composites it onto its own surface.
"""

from __future__ import annotations

import os
import sys

DATA = os.environ.get("ABDATA_ROOT", "data/abdata_full")
OUT = os.environ.get("FIG_OUT", "script_utils/abdata/out/figures") + "/structures"
W = int(os.environ.get("PM_W", "1300"))
H = int(os.environ.get("PM_H", "1100"))

# Two bodies, one highlight each, and nothing else carrying colour.  Earlier
# drafts gave the antigen a saturated blue and the epitope a tint of the same
# blue, which made the one thing the figures are about -- how much of the two
# surfaces actually meet -- the lowest-contrast pair in the picture.  Here both
# bodies are neutral and recede, the Fv's highlight is orange (the CDRs, what
# the model generates) and the antigen's is blue or red (the epitope, and
# whether it passed the floor).  Blue/orange and blue/red both clear the
# colourblind separation check; the greys are neutral, so they cannot collide.
# The two bodies are told apart by hue family (the Fv warm-grey, the antigen
# cool blue-grey) and the two domains of the Fv by lightness; saturation is
# reserved for the two highlights.  An all-grey draft failed here: the pale
# light-chain framework and the pale antigen were the same colour, so the
# viewer could not see where the antibody ended and the antigen began.
COL = {
    "fw_h": (0x6f / 255, 0x6e / 255, 0x68 / 255),   # framework, heavy: dark warm grey
    "fw_l": (0xbe / 255, 0xbd / 255, 0xb5 / 255),   # framework, light: pale warm grey
    "cdr": (0xeb / 255, 0x68 / 255, 0x34 / 255),    # orange: what is generated
    "ag": (0xb3 / 255, 0xc1 / 255, 0xd2 / 255),     # the antigen body: cool, receding
    "epi": (0x2a / 255, 0x78 / 255, 0xd6 / 255),    # blue: an epitope that passed
    "bad": (0xd0 / 255, 0x3b / 255, 0x3b / 255),    # red: one that did not
}

ANATOMY = "3d9a_H_L"

# Sixteen kept examples for the gallery, drawn once with a fixed seed from the
# written splits: one per antigen group, antigens between 60 and 300 residues
# so a thumbnail is legible, and stratified 12 / 3 / 1 over paired_fv / vhh /
# scfv, which is roughly their share of the kept set (3,205 / 771 / 106).
GALLERY = [
    "1mhp_H_L", "4qhu_H_L", "7lf7_H_L", "3b2u_N_O",
    "8ygt_H_L", "1kb5_H_L", "9x0j_E_B", "8f5n_H_L",
    "3wd5_H_L", "7u8g_D_E", "5vl3_C_D", "4nnp_H_L",
    "9j7y_H", "6i6j_C", "6fe4_I", "7jum_I_I",
]
GW = int(os.environ.get("PM_GW", "620"))
# The interface verdicts.  The value is `rejected`: True where the complex
# failed the 500 A^2 floor, so the epitope patch is drawn red rather than blue.
IFACE = {
    "3d9a_H_L": False,   # typical kept, 871 A^2
    "4ala_H_L": False,   # borderline kept, 506 A^2
    "6otc_H_L": True,    # rejected, 264 A^2 behind 156 contacts
    "8uit_A_B": True,    # rejected, 335 A^2 behind 314 contacts
}


_CDRS: dict[str, dict[str, list[int]]] = {}


def cdr_residues(example_id: str) -> dict[str, list[int]]:
    """{chain: [res_id, ...]} for the CDR residues, from the build's sidecar.

    Read once for every example rather than once per panel: the `filters=`
    pushdown still opens the file and decodes a row group, which cost ~0.3 s
    for each of the 21 panels a full run draws.
    """
    if not _CDRS:
        import pyarrow.compute as pc
        import pyarrow.parquet as pq

        t = pq.read_table(
            os.path.join(DATA, "sidecars", "framework_sidecar.parquet"),
            columns=["example_id", "chain_id", "res_id", "cdr_id"])
        t = t.filter(pc.greater(t["cdr_id"], 0)).to_pydict()
        for eid, chain, res in zip(t["example_id"], t["chain_id"], t["res_id"]):
            _CDRS.setdefault(str(eid), {}).setdefault(str(chain), []).append(int(res))
    return _CDRS.get(example_id, {})


def setup(cmd) -> None:
    cmd.set("ray_opaque_background", 0)
    cmd.set("antialias", 2)
    cmd.set("ray_shadows", 0)
    cmd.set("specular", 0.15)
    cmd.set("ambient", 0.18)
    cmd.set("direct", 0.70)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("orthoscopic", 1)
    cmd.set("cartoon_side_chain_helper", 1)
    cmd.set("surface_quality", 1)
    cmd.set("transparency_mode", 2)
    # Without this the inside of a surface patch ray-traces black, which reads
    # as a hole in the antigen rather than as the near face of the epitope.
    cmd.set("ray_interior_color", "grey70")
    cmd.set("two_sided_lighting", 1)
    for name, rgb in COL.items():
        cmd.set_color(f"ab_{name}", list(rgb))


def sel(chain: str, residues: list[int]) -> str:
    return f"(chain {chain} and resi {'+'.join(str(r) for r in residues)})"


def load(cmd, example_id: str) -> None:
    """Load one example and apply the colour convention every panel shares.

    One function rather than the same nine lines in each renderer: the colours
    are the thing the figures cannot verify against the data, so they have to
    be impossible to change in one panel and not the others.
    """
    cmd.delete("all")
    cmd.load(os.path.join(DATA, "structures", f"{example_id}.cif"), "cpx")
    cmd.hide("everything")
    cmd.show("cartoon")
    cmd.color("ab_fw_h", "chain H")
    cmd.color("ab_fw_l", "chain L")
    for chain, residues in cdr_residues(example_id).items():
        cmd.color("ab_cdr", sel(chain, residues))
    cmd.color("ab_ag", "not chain H+L")


def render(cmd, path: str, w: int = W, h: int = H) -> None:
    cmd.ray(w, h)
    cmd.png(path, dpi=200)
    print("wrote", path)


def anatomy(cmd, example_id: str) -> None:
    """The four roles a residue can play in one training example."""
    load(cmd, example_id)
    antigen = "not chain H+L"
    # The epitope is defined exactly as the build defines it: antigen residues
    # with a heavy atom within the contact distance of the Fv.
    cmd.select("epitope", f"byres ({antigen} within 5 of (chain H+L))")
    cmd.color("ab_epi", "epitope")
    cmd.show("sticks", "epitope and sidechain")
    cmd.set("stick_radius", 0.14)
    cmd.set("cartoon_transparency", 0.15, antigen)

    cmd.orient("chain H+L")
    cmd.turn("y", 20)
    cmd.zoom("all", 4.0)
    render(cmd, os.path.join(OUT, f"anatomy__{example_id}.png"))


def interface(cmd, example_id: str, rejected: bool) -> None:
    """One complex framed on its interface, buried surface shown as sticks."""
    load(cmd, example_id)
    fv, antigen = "chain H+L", "not chain H+L"

    # The epitope is drawn as a solid surface patch, not as sticks: the area of
    # that patch IS the quantity the floor is a threshold on, so the picture
    # and the number say the same thing.
    cmd.select("epitope", f"byres ({antigen} within 5 of {fv})")
    cmd.color("ab_bad" if rejected else "ab_epi", "epitope")
    cmd.show("surface", "epitope")
    cmd.set("cartoon_transparency", 0.20, antigen)

    # Framed on the interface itself, not on the complex: the question the
    # panel answers is how much of the two surfaces actually meet.
    if cmd.count_atoms("epitope"):
        cmd.orient("epitope")
        cmd.turn("x", -90)
        cmd.zoom("all", 4.0)
    else:
        cmd.orient("all")
        cmd.zoom("all", 3.0)
    render(cmd, os.path.join(OUT, f"iface__{example_id}.png"))


def thumb(cmd, example_id: str) -> None:
    """One kept example, same colours and same camera rule as every other."""
    load(cmd, example_id)

    # Oriented on the Fv, not the complex: the antibody is the constant across
    # the grid, so putting it in the same pose every time makes the thing that
    # actually varies -- the antigen -- the thing the eye picks up.
    cmd.orient("chain H+L")
    cmd.turn("y", 20)
    cmd.zoom("all", 3.0)
    render(cmd, os.path.join(OUT, f"gal__{example_id}.png"), GW, GW)


def main() -> int:
    from pymol import cmd

    os.makedirs(OUT, exist_ok=True)
    setup(cmd)
    anatomy(cmd, ANATOMY)
    for example_id, rejected in IFACE.items():
        interface(cmd, example_id, rejected=rejected)
    for example_id in GALLERY:
        thumb(cmd, example_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
