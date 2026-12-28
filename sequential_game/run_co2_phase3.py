"""Phase 3 controlled wells and paired dissolution sensitivity experiment."""
import argparse
from dataclasses import replace
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from co2_3d_study import COHORTS, SOURCE, DAY, LENGTH, RATE, fixed_sources, sources, geology, upscale
from co2_xyz_solver import CO2XYZConfig, CO2XYZSolver, hydrostatic_pressure_field, initial_state
from co2_xyz_wells import Injector, WellControl
from spe10_geologies import load_spe10_components

CASES = {
    "fixed_capacity": (4, 8, 12), "fixed_mobile": (4, 8, 12),
    "vertical": (4, 8, 12), "mixed": (4, 8, 12),
    "fixed_shrinking_capacity": (4, 8, 12), "fixed_shrinking_mobile": (4, 8, 12),
    "fixed_frozen": (4, 8, 16), "mixed_frozen": (4, 8, 16),
    "mixed_box": (4,8,12), "mixed_box_frozen": (4,8,16),
    "solo": (8,), "mixed_half": (8,), "fixed_off": (8,),
    "mixed_capacity": (8,), "vertical_short": (8,)
}


def layout(kind):
    cap = 350000.
    first = Injector("A", (140, 110, 30), (140, 110, 42), RATE, cap)
    if kind == "solo":
        return [first]
    if kind.startswith("mixed"):
        second = Injector("B", (290, 110, 35), (390, 110, 35), RATE, cap)
    else:
        top = 36 if kind == "vertical_short" else 30
        second = Injector("B", (340, 110, top), (340, 110, 42), RATE, cap)
    if kind.startswith("mixed_box"):
        return [replace(w,support_ft=(120,60,12)) for w in (first,second)]
    return [first, second]


def case(args):
    parent, cohort, rep, kind, n, out = args
    name = f"{cohort}_{rep}_{kind}_{n}"
    path = out/"cases"/(name+".json")
    if path.exists():
        data = json.loads(path.read_text())
        if data["name"] != name or [r["stage"] for r in data["stages"]] != list(range(1,9)):
            raise ValueError(f"Invalid checkpoint {path}")
        return data
    start = time.monotonic()
    cfg = CO2XYZConfig(dx_ft=LENGTH[0]/n, dy_ft=LENGTH[1]/n, dz_ft=LENGTH[2]/n,
                       max_dt_s=DAY/2 if kind.endswith("half") else DAY,
                       dissolution_rate_s_inv=0 if kind.endswith("off") else 2e-7,
                       dissolution_model="capacity" if kind.endswith("capacity") else "mobile")
    if kind.endswith("frozen"):
        rock = [np.kron(a, np.ones((n//4,)*3)) for a in upscale(parent, 4)]
    else:
        rock = upscale(parent, n)
    source = sources if "shrinking" in kind else fixed_sources
    solver = CO2XYZSolver(cfg)
    ref = hydrostatic_pressure_field((n,)*3, cfg)
    state = initial_state(ref.shape)
    state["p_pa"] = ref.copy()
    ctrl = None if kind.startswith("fixed") else WellControl(layout(kind), solver, rock, ref)
    meta = dict(cohort=cohort, rep=rep, mode=kind, grid=n)
    pv = rock[-1]*solver.cell_volume
    cumulative = 0.
    rows, operations = [], []
    for stage in range(1,9):
        active = stage <= 6
        wells = list(source(n)) if active and ctrl is None else []
        state, d, _ = solver.advance(*rock, state, wells, 30*DAY,
                                     control=ctrl if active else None)
        injected = d["injected_co2_kg_stage"]
        cumulative += injected
        if active and ctrl is not None:
            volumes = ctrl.groups@ctrl.volumes
            if abs(volumes.sum()*cfg.rho_co2_kg_m3-injected) > 1e-6:
                raise RuntimeError("Injection ledger mismatch")
            for i,w in enumerate(ctrl.specs):
                if ctrl.max_bhp[i] > w.max_buildup_pa+1e-5:
                    raise RuntimeError("BHP limit exceeded")
                operations.append(dict(**meta, stage=stage, well=w.name,
                    delivered_kg=volumes[i]*cfg.rho_co2_kg_m3,
                    requested_kg=w.target_m3_s*30*DAY*cfg.rho_co2_kg_m3,
                    peak_bhp_buildup_MPa=ctrl.max_bhp[i]/1e6,
                    curtailed_days=ctrl.capped_s[i]/DAY, zero_days=ctrl.zero_s[i]/DAY,
                    interval_m=ctrl.length[ctrl.owner==i].sum(),
                    segment_volumes_m3=ctrl.volumes[ctrl.owner==i].tolist()))
        p = (state["p_pa"]-ref)/1e6
        sg = state["sg_mobile"]
        total = sg + state["sg_trapped"]
        mass_err = abs(d["total_co2_kg"]-cumulative)/max(1.,cumulative)
        storage = cumulative/(cfg.rho_co2_kg_m3*pv.sum()*cfg.total_compressibility_pa_inv)/1e6
        storage_err = abs(np.average(p, weights=pv)-storage)
        if (mass_err > 1e-7 or storage_err > 1e-5 or
                not all(np.isfinite(v).all() for v in state.values()) or
                min(sg.min(),state["sg_trapped"].min(),state["c_dissolved_kg_m3"].min()) < -1e-10
                or total.max() > 1-cfg.swc+1e-9 or (total > state["sg_max"]+1e-9).any()):
            raise RuntimeError(f"Physical checks failed at {name}, stage {stage}")
        rows.append(dict(**meta, stage=stage, days=30*stage, steps=d["steps"],
            injected_kg=injected, cumulative_kg=cumulative, peak_MPa=p.max(),
            active_step_peak_MPa=ctrl.peak_pa/1e6 if active and ctrl else None,
            peak_mobile=sg.max(), plume_pv_fraction=pv[sg>=.01].sum()/pv.sum(),
            mass_error=mass_err, storage_error_MPa=storage_err,
            mobile_kg=d["mobile_gas_kg"], trapped_kg=d["trapped_gas_kg"],
            dissolved_kg=d["dissolved_kg"], dissolved_fraction=d["dissolved_kg"]/max(1.,cumulative)))
    data = dict(name=name, stages=rows, operations=operations, runtime_s=time.monotonic()-start)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(path)
    return data


def run(spe_dir, out, reps=3, workers=2):
    start = time.monotonic()
    if not 1 <= reps <= 7:
        raise ValueError("Use 1 to 7 replicates")
    spe = load_spe10_components(str(spe_dir))
    (out/"cases").mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    for key in sorted(spe):
        digest.update(spe[key].tobytes())
    for module in (*SOURCE, "co2_xyz_wells.py", Path(__file__).name):
        digest.update(Path(__file__).with_name(module).read_bytes())
    manifest = out/"manifest.json"
    signature = json.dumps(dict(hash=digest.hexdigest(), reps=reps, modes=CASES,
                           wells={m:[vars(w) for w in layout(m)] for m in CASES
                                  if not m.startswith("fixed")}), indent=2)
    if manifest.exists() and manifest.read_text() != signature:
        raise ValueError("Resume requires identical configuration and code")
    manifest.write_text(signature)
    tasks = []
    for rep in range(reps):
        for cohort in COHORTS:
            rock, _ = geology(cohort, rep, spe)
            for kind, grids in CASES.items():
                tasks.extend((rock,cohort,rep,kind,n,out) for n in grids)
    all_rows, operations = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, result in enumerate(pool.map(case,tasks),1):
            all_rows.extend(result["stages"])
            operations.extend(result["operations"])
            if i%10==0:
                print(i,len(tasks),result["name"],round(time.monotonic()-start,1),flush=True)
    df = pd.DataFrame(all_rows)
    df.to_csv(out/"stages.csv", index=False)
    pd.DataFrame(operations).to_csv(out/"wells.csv", index=False)
    keys = ["cohort","rep","mode","stage"]
    metrics = ["peak_MPa","peak_mobile","cumulative_kg","dissolved_kg","dissolved_fraction",
               "mobile_kg","trapped_kg","plume_pv_fraction"]
    grids = {n:df[df.grid==n].set_index(keys)[metrics] for n in (4,8,12,16)}
    deltas = []
    for a,b in [(4,8),(8,12),(8,16)]:
        common = grids[a].index.intersection(grids[b].index)
        d = grids[a].loc[common]-grids[b].loc[common]
        deltas.append(d.assign(pair=f"{a}-{b}").reset_index())
    delta = pd.concat(deltas)
    delta.to_csv(out/"grid_deltas.csv",index=False)
    delta[delta.stage.isin([6,8])].groupby(["stage","mode","pair"])[metrics].agg(
        lambda v: v.abs().mean()).to_csv(out/"mean_absolute_changes.csv")
    if df.duplicated(["cohort","rep","grid","mode","stage"]).any():
        raise ValueError("Duplicate simulation records")
    status = dict(cases=len(tasks), rows=len(df), max_relative_mass_error=df.mass_error.max(),
                  max_storage_error_MPa=df.storage_error_MPa.max(), seconds=time.monotonic()-start)
    print(status)
    (out/"complete.json").write_text(json.dumps(status,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("spe_dir",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--reps",type=int,default=3)
    run(**vars(parser.parse_args()))
