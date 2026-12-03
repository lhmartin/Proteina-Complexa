"""Stage 6 - write the trimmed complex and its framework sidecar.

One mmCIF per surviving instance, holding the trimmed Fv and the whole antigen,
under our own chain convention: `H`, then `L`, then the antigen chains from `A`
onwards (skipping H and L).  Because we write the file, `label_asym_id` and
`auth_asym_id` are set identically, which is what makes the convention survive
`load_any` -- that returns `label_asym_id`, and in 145 of the 200 slice entries
at least one deposited auth id differs from its label id.

Trimming cuts the antibody to the IMGT variable-domain range, discarding CH1,
CL and whole-IgG bulk; constant domains otherwise double the antibody token
count and are a conditioning signal the framework conditioner cannot represent.
Antigen chains are kept whole: cropping them here would sidestep the crop path,
and the crop code has to change regardless.

**Residues are renumbered sequentially per chain.**  `(chain_id, res_id)` is
the sidecar key and is not unique in deposited numbering: biotite splits `100A`
into `res_id=100` plus a separate `ins_code` annotation, and
`atomarray_to_atom37` passes only `extra_annotations=["chain_id"]` before
casting `token.res_id[0]` to long, so insertion codes never reach the batch.
Renumbering makes the key unique by construction.  The original
`(res_id, ins_code)` is kept in the sidecar as provenance, so nothing is
unrecoverable; what is given up is the gap structure of deposited numbering,
which `SequenceSeparationPairFeat` could otherwise read.

An scFv's two domains are written as chains `H` and `L` like any other paired
Fv, rather than as one chain with an internal break.  The linker is discarded
either way, so the two domains are not covalently continuous in the written
file; a uniform convention means the role resolution and the `framework_chain`
VH=0/VL=1 encoding have one code path instead of two.

    python -m script_utils.abdata.s6_write
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import gemmi
import pandas as pd
from loguru import logger

from script_utils.abdata.config import (
    BuildConfig,
    add_common_args,
    config_from_args,
    record_stage,
)
from script_utils.abdata.s4_fetch_structures import cif_path

ANTIGEN_CHAIN_LETTERS = [c for c in "ABCDEFGIJKMNOPQRSTUVWXYZ" if c not in ("H", "L")]


def _copy_residue(res: gemmi.Residue, new_seqid: int, subchain: str) -> gemmi.Residue:
    out = gemmi.Residue()
    out.name = res.name
    out.seqid = gemmi.SeqId(new_seqid, " ")
    out.het_flag = "A"
    out.subchain = subchain
    for atom in res:
        if atom.element == gemmi.Element("H"):
            continue
        out.add_atom(atom)
    return out


def write_one(cfg: BuildConfig, inst: pd.Series, side: pd.DataFrame
              ) -> tuple[Path, pd.DataFrame] | tuple[None, str]:
    """Write one trimmed complex, returning its path and its sidecar rows."""
    src = cif_path(cfg, inst["pdb_id"])
    if not src.exists():
        return None, "cif_missing"

    st = gemmi.read_structure(str(src))
    st.setup_entities()
    st.remove_alternative_conformations()
    st.remove_hydrogens()
    st.remove_ligands_and_waters()
    if len(st) == 0:
        return None, "no_model"
    model = st[0]

    out_st = gemmi.Structure()
    out_st.name = inst["example_id"]
    out_st.spacegroup_hm = st.spacegroup_hm
    out_st.cell = st.cell
    out_model = gemmi.Model("1")

    sidecar_rows: list[dict] = []

    # --- the antibody chains, trimmed to the variable domain ----------------
    for role in ("H", "L"):
        want = side[side["role"] == role]
        if want.empty:
            continue
        src_chain_name = str(want["chain_id"].iloc[0])
        src_chain = model.find_chain(src_chain_name)
        if src_chain is None:
            return None, f"chain_{src_chain_name}_absent"

        # (res_id, ins_code) -> the annotation row for it
        by_key = {(int(r["res_id"]), str(r["ins_code"] or "").strip()): r
                  for _, r in want.iterrows()}

        out_chain = gemmi.Chain(role)
        new_seqid = 0
        for res in src_chain:
            key = (int(res.seqid.num), (res.seqid.icode or "").strip())
            ann = by_key.get(key)
            if ann is None:
                continue          # outside the variable domain, or the linker
            new_seqid += 1
            out_chain.add_residue(_copy_residue(res, new_seqid, role))
            sidecar_rows.append({
                "example_id": inst["example_id"],
                "chain_id": role,
                "res_id": new_seqid,            # the key the loader will see
                "orig_res_id": int(res.seqid.num),
                "orig_ins_code": (res.seqid.icode or "").strip(),
                "orig_chain_id": src_chain_name,
                "res_name": res.name,
                "aa1": str(ann["aa1"]),
                "imgt": int(ann["imgt"]),
                "cdr_id": int(ann["cdr_id"]),
                "is_framework": bool(ann["is_framework"]),
                "chain_type": str(ann["chain_type"]),
                "framework_chain": 0 if role == "H" else 1,
            })
        if len(out_chain) == 0:
            return None, f"chain_{role}_empty_after_trim"
        out_model.add_chain(out_chain)

    if not any(r["chain_id"] == "H" for r in sidecar_rows):
        return None, "no_heavy_chain_written"

    # --- the framework has to actually be there ------------------------------
    # Checked per domain rather than per example, because an example's total
    # hides a truncated light chain behind an intact heavy one.
    for role in ("H", "L"):
        domain = [r for r in sidecar_rows if r["chain_id"] == role]
        if not domain:
            continue
        if min(r["imgt"] for r in domain) > cfg.max_domain_start_imgt:
            return None, f"domain_{role}_truncated_n_terminus"
        if sum(r["is_framework"] for r in domain) < cfg.min_framework_residues_per_domain:
            return None, f"domain_{role}_framework_too_short"

    # --- the antigen chains, whole ------------------------------------------
    antigen = [c for c in str(inst["antigen_chains"]).split("|") if c]
    letters = iter(ANTIGEN_CHAIN_LETTERS)
    n_antigen_res = 0
    for src_name in antigen:
        src_chain = model.find_chain(src_name)
        if src_chain is None:
            return None, f"antigen_chain_{src_name}_absent"
        try:
            name = next(letters)
        except StopIteration:
            return None, "too_many_antigen_chains"
        out_chain = gemmi.Chain(name)
        new_seqid = 0
        for res in src_chain:
            info = gemmi.find_tabulated_residue(res.name)
            if info is None or not info.is_amino_acid():
                continue
            new_seqid += 1
            out_chain.add_residue(_copy_residue(res, new_seqid, name))
        if len(out_chain) == 0:
            continue
        n_antigen_res += len(out_chain)
        out_model.add_chain(out_chain)

    if n_antigen_res == 0:
        return None, "antigen_empty"

    out_st.add_model(out_model)
    out_st.setup_entities()
    # setup_entities reassigns subchains; force label == auth so that the
    # convention survives load_any, which returns label_asym_id.  One subchain
    # per chain also keeps each written chain a single entity.
    for chain in out_st[0]:
        for res in chain:
            res.subchain = chain.name
    # Rebuild entities against those subchains and then assign label_seq_id.
    # Overwriting subchain by hand leaves label_seq_id unset, and atomworks'
    # load_any rejects a polymer whose label_seq_id is missing
    # ("CIF polymer label_asym_id 'H' has missing label_seq_id values"), so
    # without this the written files are simply unloadable.
    out_st.ensure_entities()
    out_st.deduplicate_entities()
    out_st.assign_label_seq_id()
    for chain in out_st[0]:
        for i, res in enumerate(chain, start=1):
            if res.label_seq is None or int(res.label_seq) < 1:
                res.label_seq = i

    dest = cfg.structures / f"{inst['example_id']}.cif"
    doc = out_st.make_mmcif_document()
    doc.write_file(str(dest))
    return dest, pd.DataFrame(sidecar_rows)


def _write_and_measure(cfg: BuildConfig, inst: pd.Series, side: pd.DataFrame
                       ) -> tuple[dict | None, pd.DataFrame | None, str | None]:
    """write_one plus the measurements, as one unit of work for a worker."""
    dest, payload = write_one(cfg, inst, side)
    if dest is None:
        return None, None, payload       # payload is the failure reason
    st = gemmi.read_structure(str(dest))
    n_res = sum(len(c) for c in st[0])
    row = {
        **{k: inst[k] for k in (
            "example_id", "pdb_id", "ig_type", "resolution",
            "deposit_date", "release_date", "is_pinned")},
        "path": str(dest.resolve()),
        "n_residues_total": n_res,
        "n_framework": int(payload["is_framework"].sum()),
        "n_cdr": int((payload["cdr_id"] > 0).sum()),
        "n_antibody_residues": len(payload),
        "n_antigen_residues": n_res - len(payload),
        "chains_written": "|".join(c.name for c in st[0]),
    }
    return row, payload, None


def _shard_paths(cfg: BuildConfig, example_id: str) -> tuple[Path, Path]:
    d = cfg.cache / "write_shards"
    return d / f"{example_id}.row.parquet", d / f"{example_id}.sidecar.parquet"


def _write_shard(cfg: BuildConfig, example_id: str, row: dict,
                 payload: pd.DataFrame) -> None:
    """Persist one entry's result so a crashed run resumes instead of restarting."""
    row_path, side_path = _shard_paths(cfg, example_id)
    row_path.parent.mkdir(parents=True, exist_ok=True)
    payload.to_parquet(side_path, index=False)
    # Parquet, not JSON: the row carries a float resolution, dates and a bool,
    # and round-tripping those through JSON would change their dtypes in
    # written.parquet.  The sidecar is written first so a row shard on disk
    # always implies its sidecar is too, which is what makes resume sound.
    pd.DataFrame([row]).to_parquet(row_path, index=False)


def _worker(args: tuple[BuildConfig, pd.Series, pd.DataFrame]
            ) -> tuple[str, str | None]:
    """Run one entry in a worker process and shard its result to disk.

    Results go to disk rather than back through the pool because the point of
    the subprocess is to survive a worker that dies mid-task: a shard already on
    disk is kept even if the process holding its return value never returns.
    """
    cfg, inst, side = args
    example_id = str(inst["example_id"])
    try:
        row, payload, reason = _write_and_measure(cfg, inst, side)
    except Exception as exc:  # noqa: BLE001 - counted, not fatal
        return example_id, f"exception: {exc}"
    if row is None:
        return example_id, reason
    _write_shard(cfg, example_id, row, payload)
    return example_id, None


def _collect_shards(cfg: BuildConfig, example_ids: list[str]
                    ) -> tuple[list[pd.DataFrame], list[pd.DataFrame]]:
    rows, sidecars = [], []
    for example_id in example_ids:
        row_path, side_path = _shard_paths(cfg, example_id)
        if row_path.exists() and side_path.exists():
            rows.append(pd.read_parquet(row_path))
            sidecars.append(pd.read_parquet(side_path))
    return rows, sidecars


def write(cfg: BuildConfig) -> pd.DataFrame:
    """Write every surviving complex, one worker process per entry.

    Entries are farmed out to a process pool rather than written in-process
    because gemmi segfaults non-deterministically somewhere in this stage on
    corpus-scale input: the same script over the same 7,241 inputs died at entry
    24 on one run and 3,565 on the next, always inside `_copy_residue`'s atom
    loop, with flat RSS and 4 open descriptors, so neither memory nor descriptor
    exhaustion explains it.  The crash point moving with allocation pattern is
    the signature of a heap bug below Python, which this stage cannot fix.
    Isolating each entry bounds the damage to that entry: the pool notices the
    dead worker, the entry is recorded as a failure, and the remaining 7,240 are
    unaffected.  `max_tasks_per_child` also retires workers periodically, so no
    single process accumulates whatever state precedes the crash.

    Results are sharded to `cache/write_shards/` as they are produced, so a run
    killed for any reason resumes from what is already on disk instead of
    redoing the whole stage.  Set `force=True` to ignore the shards.
    """
    inst_path = cfg.cache / "instances.parquet"
    if not inst_path.exists() or not cfg.annotations_parquet.exists():
        raise FileNotFoundError("run s5_annotate first")
    instances = pd.read_parquet(inst_path)
    annotations = pd.read_parquet(cfg.annotations_parquet)
    cfg.mkdirs()
    (cfg.cache / "write_shards").mkdir(parents=True, exist_ok=True)

    by_example = dict(tuple(annotations.groupby("example_id")))
    failures: dict[str, int] = {}

    todo: list[tuple[BuildConfig, pd.Series, pd.DataFrame]] = []
    all_ids: list[str] = []
    n_resumed = 0
    for _, inst in instances.iterrows():
        example_id = str(inst["example_id"])
        all_ids.append(example_id)
        side = by_example.get(example_id)
        if side is None or side.empty:
            failures["no_annotation_rows"] = failures.get("no_annotation_rows", 0) + 1
            continue
        row_path, side_path = _shard_paths(cfg, example_id)
        if not cfg.force and row_path.exists() and side_path.exists():
            n_resumed += 1
            continue
        todo.append((cfg, inst, side))

    n_proc = max(1, min(cfg.n_workers_write, len(todo))) if todo else 1
    logger.info(f"writing {len(todo)} complexes to {cfg.structures} "
                f"({n_resumed} already done, {n_proc} processes)")

    # Workers are retired by building a fresh pool per chunk rather than with
    # ProcessPoolExecutor's max_tasks_per_child.  That option deadlocks when
    # every worker reaches its limit at the same moment, which is exactly what
    # a uniform workload does: the full corpus stalled at 2,400 of 7,241, which
    # is 12 workers times 200 tasks, and sat there with one live worker until it
    # was killed.  Rebuilding the pool costs nothing here -- 2,400 entries take
    # about 13 seconds -- and bounds how long any process lives just as well.
    done = 0
    for start in range(0, len(todo), cfg.write_chunk_size):
        chunk = todo[start:start + cfg.write_chunk_size]
        crashed: list[tuple[BuildConfig, pd.Series, pd.DataFrame]] = []
        try:
            with ProcessPoolExecutor(max_workers=n_proc) as pool:
                futures = {pool.submit(_worker, item): item for item in chunk}
                for fut in as_completed(futures):
                    item = futures[fut]
                    try:
                        example_id, reason = fut.result()
                    except BrokenProcessPool:
                        crashed.append(item)
                        continue
                    if reason is not None:
                        key = reason.split(":")[0]
                        failures[key] = failures.get(key, 0) + 1
                        if key == "exception":
                            logger.warning(f"{example_id}: {reason}")
                    done += 1
                    if done % 500 == 0:
                        logger.info(f"  {done}/{len(todo)}")
        except BrokenProcessPool:
            # The pool died with futures still unresolved; anything without a
            # shard on disk has not been done and is retried.
            crashed = [item for item in chunk
                       if not _shard_paths(cfg, str(item[1]["example_id"]))[0].exists()]

        if not crashed:
            continue
        # A worker died on one of these.  Retry them one at a time, one process
        # each, so the single offending entry is identified rather than taking
        # its chunk down with it.
        logger.warning(f"{len(crashed)} entries were in flight when a worker "
                       "died; retrying them individually")
        for item in crashed:
            example_id = str(item[1]["example_id"])
            try:
                with ProcessPoolExecutor(max_workers=1) as solo:
                    _, reason = solo.submit(_worker, item).result()
            except BrokenProcessPool:
                logger.error(f"{example_id}: worker died writing this entry; "
                             "recorded as a failure and skipped")
                failures["worker_crash"] = failures.get("worker_crash", 0) + 1
                continue
            if reason is not None:
                key = reason.split(":")[0]
                failures[key] = failures.get(key, 0) + 1
            done += 1

    rows, sidecars = _collect_shards(cfg, all_ids)
    written = (pd.concat(rows, ignore_index=True) if rows else pd.DataFrame())
    sidecar = (pd.concat(sidecars, ignore_index=True) if sidecars
               else pd.DataFrame())

    if failures:
        logger.warning("failures: " + ", ".join(
            f"{k}={v}" for k, v in sorted(failures.items(), key=lambda kv: -kv[1])))

    sidecar_path = cfg.sidecar_parquet
    sidecar.to_parquet(sidecar_path, index=False)
    written.to_parquet(cfg.cache / "written.parquet", index=False)
    logger.info(f"wrote {len(written)} structures and {len(sidecar)} sidecar rows")
    if len(written):
        logger.info(f"residues per complex: min={written['n_residues_total'].min()} "
                    f"median={int(written['n_residues_total'].median())} "
                    f"max={written['n_residues_total'].max()}")
        logger.info(f"framework tokens: min={written['n_framework'].min()} "
                    f"median={int(written['n_framework'].median())} "
                    f"max={written['n_framework'].max()}")
        over = int((written["n_residues_total"] > cfg.crop_size).sum())
        logger.info(f"{over}/{len(written)} complexes exceed crop_size="
                    f"{cfg.crop_size}; the rest bypass the crop entirely "
                    f"(transforms.py:588 returns early when n < crop_size)")

    # The sidecar key must be unique, which is the whole point of renumbering.
    if len(sidecar):
        dupes = sidecar.duplicated(subset=["example_id", "chain_id", "res_id"]).sum()
        if dupes:
            raise RuntimeError(
                f"{dupes} duplicate (example_id, chain_id, res_id) sidecar keys; "
                "renumbering failed and the mask would resolve ambiguously")
        logger.info("sidecar key (example_id, chain_id, res_id) is unique")

    record_stage(cfg, "s6_write", {
        "n_instances_in": len(instances),
        "n_written": len(written),
        "failures": failures,
        "n_sidecar_rows": len(sidecar),
        "sidecar_path": str(sidecar_path),
        "residues_per_complex": {
            "min": int(written["n_residues_total"].min()),
            "median": int(written["n_residues_total"].median()),
            "max": int(written["n_residues_total"].max()),
        } if len(written) else {},
        "framework_tokens": {
            "min": int(written["n_framework"].min()),
            "median": int(written["n_framework"].median()),
            "max": int(written["n_framework"].max()),
        } if len(written) else {},
        "n_exceeding_crop_size": int(
            (written["n_residues_total"] > cfg.crop_size).sum()) if len(written) else 0,
    })
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    write(config_from_args(parser.parse_args(argv)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
