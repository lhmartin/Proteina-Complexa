#!/usr/bin/env python
"""Can we pick the good seed WITHOUT the answer?

Every arm number on this project is oracle best-of-10: the winning seed is
identified by its DockQ against the native complex.  A real campaign has no
native, so the seed must be chosen from the design alone.  This script asks
whether an AF2 score can do that choosing.

For each target it takes the 10 generated seeds, pairs each one's DockQ (from
the eval's summary.csv) with each one's AF2 scores (from iptm_score.py's
iptm_scores.csv), and compares four ways of spending a single pick:

  oracle    max DockQ over the 10            -- what we have been reporting
  selected  DockQ of the seed the scorer ranks first
  random    mean DockQ over the 10           -- one seed, no selection
  worst     min DockQ over the 10

`recovered` is (selected - random) / (oracle - random): the fraction of the
headroom that best-of-10 offers which the scorer actually captures.  0 means
the scorer is no better than picking blind; 1 means selection is solved.

Reported per candidate selector, because which AF2 quantity ranks best is an
empirical question -- iptm_score.py's own note says the antibody-aligned ipTM
discriminates where global ipTM barely moves, but that was measured across
TRAINING STATES on one target, not across seeds of one model, so it does not
settle this.

Spearman is computed per target and then taken as a median, never pooled:
pooling across targets would mostly measure that some targets are easier than
others, which tells us nothing about choosing among seeds of one target.

Usage:
  SC_DIR=script_utils/framework_cond/out/eval_test_arm2_temporal_s10 \
    python script_utils/selection_corr.py
Env: SC_DIR (eval dir, holds summary.csv and per-target PDBs),
     SC_SCORES (default <SC_DIR>/iptm_scores.csv), SC_OUT (per-seed join csv).
"""
from __future__ import annotations

import csv
import os
import re
import sys

import numpy as np

DIR = os.environ.get("SC_DIR", "")
if not DIR:
    sys.exit("set SC_DIR to an eval output directory")
SCORES = os.environ.get("SC_SCORES", os.path.join(DIR, "iptm_scores.csv"))
OUT = os.environ.get("SC_OUT", os.path.join(DIR, "selection.csv"))
THRESH = 0.23
SELECTORS = ["iptm_ab", "absci_score", "iptm", "ptm", "i_plddt", "plddt"]
SEED_RE = re.compile(r"gen_seed(\d+)_complex\.pdb$")


def spearman(a, b):
    """Rank correlation, ties averaged.  No scipy dependency in this venv."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3:
        return np.nan
    ra, rb = _rank(a), _rank(b)
    if ra.std() == 0 or rb.std() == 0:    # a constant column has no ranking
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def _rank(x):
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), float)
    r[order] = np.arange(len(x), dtype=float)
    # average tied ranks, or ties would create a spurious ordering
    for v in np.unique(x):
        m = x == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def main():
    dockq = {}                       # (target, seed) -> dockq
    with open(os.path.join(DIR, "summary.csv")) as fh:
        for r in csv.DictReader(fh):
            if r["phase"] != "gen" or not r.get("seed"):
                continue
            try:
                dockq[(r["example_id"], int(r["seed"]))] = float(r["dockq"])
            except (ValueError, TypeError):
                continue

    scored = {}                      # (target, seed) -> {selector: value}
    with open(SCORES) as fh:
        for r in csv.DictReader(fh):
            m = SEED_RE.search(r["pdb"])
            if not m:                # real_complex.pdb -- the native ceiling
                continue
            key = (os.path.dirname(r["pdb"]), int(m.group(1)))
            scored[key] = {k: float(r[k]) for k in SELECTORS if r.get(k)}

    targets = {}
    for key, sc in scored.items():
        if key in dockq:
            targets.setdefault(key[0], []).append((key[1], dockq[key], sc))

    joined = {t: v for t, v in targets.items() if len(v) >= 3}
    dropped = len(targets) - len(joined)
    print(f"{len(joined)} targets with >=3 scored seeds"
          + (f" ({dropped} dropped for too few)" if dropped else ""))
    if not joined:
        sys.exit("nothing to correlate: check that SC_SCORES covers this dir")

    with open(OUT, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["example_id", "seed", "dockq"] + SELECTORS)
        for t, rows in sorted(joined.items()):
            for seed, dq, sc in sorted(rows):
                w.writerow([t, seed, dq] + [sc.get(k, "") for k in SELECTORS])

    oracle = np.array([max(r[1] for r in v) for v in joined.values()])
    rand = np.array([np.mean([r[1] for r in v]) for v in joined.values()])
    worst = np.array([min(r[1] for r in v) for v in joined.values()])

    print(f"\n{'selector':>12} {'rho':>7} {'DockQ':>7} {'succ':>7} "
          f"{'top1':>7} {'recov':>7}")
    print(f"{'oracle':>12} {'-':>7} {oracle.mean():7.3f} "
          f"{100 * (oracle > THRESH).mean():6.1f}% {'-':>7} {1.0:7.2f}")

    for sel in SELECTORS:
        rhos, picked, top1 = [], [], []
        for v in joined.values():
            have = [(s, dq, sc[sel]) for s, dq, sc in v if sel in sc]
            if len(have) < 3:
                continue
            dqs = [h[1] for h in have]
            vals = [h[2] for h in have]
            rhos.append(spearman(vals, dqs))
            i = int(np.argmax(vals))
            picked.append(dqs[i])
            top1.append(int(i == int(np.argmax(dqs))))
        if not picked:
            print(f"{sel:>12} {'absent':>7}")
            continue
        picked = np.array(picked)
        # headroom is measured on the SAME targets the selector covered
        n = len(picked)
        orc, rnd = oracle[:n].mean(), rand[:n].mean()
        recov = (picked.mean() - rnd) / (orc - rnd) if orc > rnd else np.nan
        rho = np.nanmedian(rhos) if rhos else np.nan
        print(f"{sel:>12} {rho:7.3f} {picked.mean():7.3f} "
              f"{100 * (picked > THRESH).mean():6.1f}% "
              f"{100 * np.mean(top1):6.1f}% {recov:7.2f}")

    print(f"{'random':>12} {'-':>7} {rand.mean():7.3f} "
          f"{100 * (rand > THRESH).mean():6.1f}% {'-':>7} {0.0:7.2f}")
    print(f"{'worst':>12} {'-':>7} {worst.mean():7.3f} "
          f"{100 * (worst > THRESH).mean():6.1f}% {'-':>7}")
    print(f"\nper-seed join -> {OUT}")
    print("rho is the MEDIAN over per-target Spearmans; succ is DockQ > 0.23\n"
          "over targets; top1 is how often the selector's first pick is the\n"
          "true best seed (chance = 1/nseeds); recov is the fraction of the\n"
          "oracle-over-random headroom the selector captures.")


if __name__ == "__main__":
    main()
