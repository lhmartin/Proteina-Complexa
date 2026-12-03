"""Regroup a flat overfit output directory into one directory per PDB id.

Runs before this layout change wrote every PDB into one directory, named
`<example_id>_<phase>_seed<N>[_complex].pdb`.  With five examples that is sixty
files sorted by example id, which puts `11ho_D_E_after_seed0` next to
`11ho_D_E_before_seed0` only by luck of the alphabet and separates the three
files you actually want to compare.

This moves them to:

    <out>/<example_id>/real.pdb
                      /real_complex.pdb
                      /before_seed0.pdb ... /after_seed2_complex.pdb
                      /view.pml

It is idempotent -- already-grouped directories are left alone -- and it only
ever moves files whose names it can parse, so anything unexpected stays where
it is and is reported rather than silently relocated.

    .venv/bin/python script_utils/regroup_overfit_out.py <dir> [<dir> ...]
    .venv/bin/python script_utils/regroup_overfit_out.py --dry-run <dir>
"""

from __future__ import annotations

import os
import re
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from script_utils.overfit_complexes import VIEW_PML  # noqa: E402

# <example_id>_<phase>[_seed<n>][_complex].pdb, where example ids look like
# 1a2y_B_A -- four characters, then chain ids -- so the phase keyword is what
# splits the name rather than the underscores.
PHASES = ("ref_TRUE", "real", "before", "after")
PAT = re.compile(
    r"^(?P<ex>.+?)_(?P<phase>" + "|".join(PHASES) + r")(?P<rest>(?:_seed\d+)?(?:_complex)?)\.pdb$")


# Single-example runs wrote `after_seed0.pdb` with no example prefix, so the id
# has to come from the directory name -- matched against the ids the build
# actually contains rather than guessed from the underscores, since a tag
# ("overfit_1a2y_B_A_offset") is indistinguishable from part of an id.
BARE = re.compile(r"^(?P<phase>" + "|".join(PHASES) + r")(?P<rest>(?:_seed\d+)?(?:_complex)?)\.pdb$")


def known_ids():
    try:
        import pandas as pd
        p = os.path.join(os.environ.get("DATA_PATH", "data"), "abdata", "parquet", "train.parquet")
        return set(pd.read_parquet(p, columns=["example_id"]).example_id)
    except Exception:
        return set()


def infer_example(out: str, ids) -> str | None:
    """The example id a single-example run directory belongs to, or None."""
    base = os.path.basename(out.rstrip("/"))
    hits = sorted((i for i in ids if i in base), key=len, reverse=True)
    return hits[0] if hits else None


def plan(out: str, fallback_ex: str | None = None):
    """(source, destination) pairs for one directory, plus unparsed names."""
    moves, skipped = [], []
    for name in sorted(os.listdir(out)):
        src = os.path.join(out, name)
        if not os.path.isfile(src) or not name.endswith(".pdb"):
            continue
        m = PAT.match(name)
        if not m:
            bare = BARE.match(name)
            if bare and fallback_ex:
                phase = "real" if bare.group("phase") in ("ref_TRUE", "real") else bare.group("phase")
                moves.append((src, os.path.join(out, fallback_ex, f"{phase}{bare.group('rest')}.pdb")))
            else:
                skipped.append(name)
            continue
        ex, phase, rest = m.group("ex"), m.group("phase"), m.group("rest")
        # ref_TRUE was the old name for the reference; call it what it is.
        phase = "real" if phase in ("ref_TRUE", "real") else phase
        moves.append((src, os.path.join(out, ex, f"{phase}{rest}.pdb")))
    return moves, skipped


def regroup(out: str, dry_run: bool = False, force: bool = False, ids=frozenset()) -> int:
    if not os.path.isdir(out):
        print(f"  {out}: not a directory")
        return 1
    name = os.path.basename(out.rstrip("/"))
    print(f"  {name}")
    # A run still writing would keep producing flat names after the move,
    # leaving a half-grouped directory that is worse than either layout.
    age = time.time() - os.path.getmtime(out)
    if age < 600 and not force and not dry_run:
        print(f"    skipped: modified {age / 60:.1f} min ago, so a run may still be writing "
              "(pass --force to regroup anyway)")
        return 0
    moves, skipped = plan(out, infer_example(out, ids))
    if not moves:
        subdirs = [d for d in sorted(os.listdir(out)) if os.path.isdir(os.path.join(out, d))]
        print("    nothing flat to move"
              + (f"; already grouped into {len(subdirs)} example director"
                 f"{'y' if len(subdirs) == 1 else 'ies'}" if subdirs else ""))
    collisions = [(s, d) for s, d in moves if os.path.exists(d)]
    if collisions:
        print(f"    {len(collisions)} destination(s) already exist; not overwriting:")
        for s, d in collisions[:5]:
            print(f"    {os.path.basename(s)} -> {os.path.relpath(d, out)}")
        return 1
    for src, dst in moves:
        if dry_run:
            print(f"    {os.path.basename(src)} -> {os.path.relpath(dst, out)}")
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.move(src, dst)
    examples = sorted({os.path.basename(os.path.dirname(d)) for _, d in moves})
    if not dry_run:
        # Every example directory, not only the ones this call moved into, so a
        # second run repairs view scripts rather than reporting nothing to do.
        for ex in sorted(d for d in os.listdir(out) if os.path.isdir(os.path.join(out, d))):
            # Only write a view script where the files it loads exist, so
            # pymol does not fail on a run that was interrupted.
            ex_dir = os.path.join(out, ex)
            have = set(os.listdir(ex_dir))
            if {"real_complex.pdb", "before_seed0_complex.pdb", "after_seed0_complex.pdb"} <= have:
                body = VIEW_PML.format(ex=ex)
            elif {"real.pdb", "before_seed0.pdb", "after_seed0.pdb"} <= have:
                # Runs from before the antigen was written out have no
                # _complex files, so the view loads the binder alone.
                body = (VIEW_PML.format(ex=ex)
                        .replace("_complex.pdb", ".pdb")
                        .replace("# Chain A is the antigen (given, identical in all three); "
                                 "H and L are designed.",
                                 "# Binder only: this run predates writing the antigen out.")
                        .replace("color grey60,  chain A\n", "")
                        .replace("select iface, (chain H+L) within 8 of (chain A)\n", "")
                        .replace("show sticks, iface\n", "")
                        .replace("color yellow, iface and real\n", "")
                        .replace("color orange, iface and before\n", "")
                        .replace("color green,  iface and after\n", ""))
            else:
                continue
            with open(os.path.join(ex_dir, "view.pml"), "w") as fh:
                fh.write(body)
        # A view script written against the flat names no longer resolves.
        # A view script written against the flat names no longer resolves once
        # the PDBs it loads have moved into example directories.
        stale = os.path.join(out, "view.pml")
        if os.path.exists(stale):
            loads = re.findall(r"^load\s+([^,\s]+)", open(stale).read(), re.M)
            if loads and not all(os.path.exists(os.path.join(out, f)) for f in loads):
                os.remove(stale)
                print("    removed the top-level view.pml, which pointed at the flat names")
        if moves:
            print(f"    moved {len(moves)} file(s) into {len(examples)} example "
                  f"director{'y' if len(examples) == 1 else 'ies'}: {', '.join(examples)}")
    if skipped:
        print(f"    left in place (name not recognised): {', '.join(skipped[:6])}"
              + (" ..." if len(skipped) > 6 else ""))
    return 0


def main(argv):
    dry = "--dry-run" in argv
    force = "--force" in argv
    dirs = [a for a in argv if not a.startswith("-")]
    if not dirs:
        default = os.path.join(os.path.dirname(os.path.abspath(__file__)), "framework_cond", "out")
        dirs = [os.path.join(default, d) for d in sorted(os.listdir(default))
                if d.startswith("overfit_")] if os.path.isdir(default) else []
        if not dirs:
            print(__doc__)
            return 2
        print(f"no directory given; regrouping every overfit run under {default}")
    print("dry run, nothing will move" if dry else "regrouping")
    ids = known_ids()
    rc = 0
    for d in dirs:
        rc |= regroup(d, dry_run=dry, force=force, ids=ids)
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
