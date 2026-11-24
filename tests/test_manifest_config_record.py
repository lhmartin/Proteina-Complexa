"""The manifest's config block must describe the build that actually ran.

`record_stage` used to write `config` with `setdefault`, so it froze at the
first stage and then misreported every flag a later stage changed.  Two real
builds carry a wrong manifest because of it.
"""

from __future__ import annotations

import json

from script_utils.abdata.config import BuildConfig, record_stage


def test_a_later_stages_flags_replace_an_earlier_stages(tmp_path):
    record_stage(BuildConfig(root=tmp_path, n_test=0), "s2_select", {"n": 1})
    record_stage(BuildConfig(root=tmp_path, n_test=250), "s8_parquet", {"n": 2})
    m = json.loads((tmp_path / "build_manifest.json").read_text())
    assert m["config"]["n_test"] == 250


def test_an_inconsistent_flag_is_recorded_rather_than_hidden(tmp_path):
    record_stage(BuildConfig(root=tmp_path, max_resolution=9.0), "s2_select", {})
    record_stage(BuildConfig(root=tmp_path, max_resolution=3.5), "s7_cluster", {})
    m = json.loads((tmp_path / "build_manifest.json").read_text())
    changes = [h for h in m["config_history"] if h.get("changed")]
    assert len(changes) == 1
    assert changes[0]["stage"] == "s7_cluster"
    assert changes[0]["changed"]["max_resolution"] == {"was": 9.0, "now": 3.5}


def test_an_unchanged_rerun_adds_no_history(tmp_path):
    for stage in ("s2_select", "s3_resolve", "s4_fetch_structures"):
        record_stage(BuildConfig(root=tmp_path), stage, {})
    m = json.loads((tmp_path / "build_manifest.json").read_text())
    assert len(m["config_history"]) == 1


def test_stage_payloads_survive_the_config_rewrite(tmp_path):
    record_stage(BuildConfig(root=tmp_path), "s2_select", {"kept": 10})
    record_stage(BuildConfig(root=tmp_path, n_val=7), "s8_parquet", {"kept": 20})
    m = json.loads((tmp_path / "build_manifest.json").read_text())
    assert m["stages"]["s2_select"] == {"kept": 10}
    assert m["stages"]["s8_parquet"] == {"kept": 20}
