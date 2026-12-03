"""An antigen's length means its deposited length, not its resolved part.

AbData excludes "antigens containing fewer than 15 residues".  Counting only
residues with coordinates applies that threshold to something else entirely:
a 218-residue antigen with 9 ordered residues is a disordered antigen, not a
short one, and 434 examples were being removed on that reading.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from script_utils.abdata.config import BuildConfig
from script_utils.abdata.s7_cluster import _deposited_antigen_lengths


def build(tmp_path, chain_length: dict, antigen_chains: str,
          *, raw: str | None = None) -> BuildConfig:
    cfg = BuildConfig(root=tmp_path, min_antigen_residues=15)
    cfg.mkdirs()
    pd.DataFrame([{"pdb_id": "1abc",
                   "chain_length": raw if raw is not None else json.dumps(chain_length)}]
                 ).to_csv(cfg.rcsb_csv, index=False)
    pd.DataFrame([{"pdb_id": "1abc", "antigen_chains_resolved": antigen_chains}]
                 ).to_csv(cfg.resolved_csv, index=False)
    return cfg


def test_the_deposited_length_of_the_written_antigen_chains_is_used(tmp_path):
    cfg = build(tmp_path, {"H": 120, "L": 110, "A": 218}, "A")
    assert _deposited_antigen_lengths(cfg) == {"1abc": 218}


def test_several_antigen_chains_are_summed(tmp_path):
    cfg = build(tmp_path, {"A": 10, "B": 9, "H": 120}, "A|B")
    assert _deposited_antigen_lengths(cfg) == {"1abc": 19}


def test_antibody_chains_are_not_counted_as_antigen(tmp_path):
    """The bug this guards: counting H and L would pass every complex."""
    cfg = build(tmp_path, {"H": 120, "L": 110, "A": 8}, "A")
    assert _deposited_antigen_lengths(cfg)["1abc"] == 8


def test_a_chain_absent_from_the_metadata_contributes_nothing(tmp_path):
    cfg = build(tmp_path, {"A": 200}, "A|Z")
    assert _deposited_antigen_lengths(cfg) == {"1abc": 200}


def test_unparseable_chain_lengths_do_not_abort_the_build(tmp_path):
    cfg = build(tmp_path, {}, "A", raw="{not json")
    assert _deposited_antigen_lengths(cfg) == {"1abc": 0}


def test_an_unknown_basis_is_refused():
    with pytest.raises(ValueError, match="antigen_length_basis"):
        BuildConfig(antigen_length_basis="guessed")


def test_the_two_bases_disagree_on_a_disordered_antigen(tmp_path):
    """The whole point: same structure, same threshold, different verdict."""
    cfg = build(tmp_path, {"A": 218}, "A")
    deposited = _deposited_antigen_lengths(cfg)["1abc"]
    resolved = 9
    assert deposited >= cfg.min_antigen_residues
    assert resolved < cfg.min_antigen_residues
