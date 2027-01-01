"""CPU nested-grid audit for fixed 12 ft completions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from phase4_engine import simulate
from phase4b_replay import accelerated, record, regrid
from phase4c_study import DIFFUSIVITY
from co2_3d_study import geology
from spe10_geologies import load_spe10_components

STAGES = (1, 3, 6, 7, 8)
PAIR = ("inner-vertical-full", "inner-short-ramp")
CASES = [(c, r) for c, r in (
    ("upper_ness", 2), ("upper_ness", 3), ("upper_ness", 4),
    ("upper_ness", 5), ("upper_ness", 6), ("tarbert", 3),
    ("challenging", 3), ("intermediate", 3), ("friendly", 3))]
MODES = {"daily": (1., 1.), "shutin_quarter_day": (1., .25),
         "injection_half_day": (.5, .25)}


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, allow_nan=False, indent=2))
    temp.replace(path)


def run(data, out, cohort, rep, grid, mode, source_id):
    out.mkdir(exist_ok=True, parents=True)
    spe = load_spe10_components(str(data)) if cohort in ("tarbert", "upper_ness") else None
    parent, provenance = geology(cohort, rep, spe)
    fingerprint = hashlib.sha256(b"".join(a.tobytes() for a in parent)).hexdigest()
    tag = f"{cohort}-{rep}-{grid}-{mode}"
    meta, fields = out/f"{tag}.json", out/f"{tag}.npz"
    injection_dt, shutin_dt = MODES[mode]
    design = dict(source_id=source_id, parent_id=fingerprint, cohort=cohort, rep=rep,
                  grid=grid, mode=mode, pair=list(PAIR), provenance=provenance, spacing_ft=12,
                  width_ft=[120, 60, 12], diffusivity_m2_s=DIFFUSIVITY,
                  injection_dt_days=injection_dt, shutin_dt_days=shutin_dt)
    if meta.exists() and fields.exists():
        if json.loads(meta.read_text())["design"] != design:
            raise ValueError(f"Checkpoint {tag} has different code, geology or configuration")
        with np.load(fields) as saved:
            if set(saved.files) != {f"{s}_{k}" for s in STAGES
                                    for k in ("pressure_mpa", "sg_mobile", "sg_trapped",
                                              "c_dissolved_kg_m3")}:
                raise ValueError(f"Checkpoint {tag} is missing required fields")
        print("Reused", tag, flush=True)
        return
    fields_by_stage = {}

    def save(stage, state, pressure):
        if stage in STAGES:
            fields_by_stage[f"{stage}_pressure_mpa"] = pressure.copy()
            for key in ("sg_mobile", "sg_trapped", "c_dissolved_kg_m3"):
                fields_by_stage[f"{stage}_{key}"] = state[key].copy()

    with accelerated():
        stage_rows = simulate(regrid(parent, grid), PAIR, width=1., snapshot=save,
                              dt=injection_dt, shutin_dt=shutin_dt, diffusivity=DIFFUSIVITY,
                              completion_spacing=12., consistent_phase_fluxes=True,
                              land_scanning=True)
    temp = out/f"{tag}.tmp.npz"
    np.savez_compressed(temp, **fields_by_stage)
    temp.replace(fields)
    write_json(meta, dict(design=design, summary=record(stage_rows), stages=stage_rows))
    print("Completed", tag, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("cohort")
    p.add_argument("rep", type=int)
    p.add_argument("grid", type=int)
    p.add_argument("mode", choices=MODES)
    p.add_argument("source_id")
    run(**vars(p.parse_args()))
