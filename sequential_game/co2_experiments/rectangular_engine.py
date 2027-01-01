"""Shared simulation engine for 3D siting games and numerical sensitivity runs."""
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from itertools import product

import numpy as np

from co2_3d_study import COHORTS, DAY, LENGTH, RATE, SOURCE, geology, upscale
from co2_xyz_solver import CO2XYZConfig, CO2XYZSolver, initial_state, hydrostatic_pressure_field
from co2_xyz_wells import Injector, WellControl
from spe10_geologies import load_spe10_components

ACTIONS = ["out"] + ["-".join(x) for x in product(("inner","outer"),
           ("vertical","short","horizontal"), ("full","ramp"))]
# Local feet. Each operator has exclusive access to its own two pads.
SITES = ({"inner":(185,110),"outer":(85,65)},
         {"inner":(295,130),"outer":(395,175)})
CAP = 350000.
PIPE = 1.5*RATE
SCHEDULES = {"full":(1.,)*6, "ramp":(.5,.5,.75,.75,1.,1.)}
SUPPORT = (120.,60.,12.)


def well(player, action, width=0., benchmark=False):
    if action == "out":
        return None
    site, design, _ = action.split("-")
    x,y = SITES[player][site]
    if benchmark:
        x,y = (140,110) if player==0 else (340,110)
    if design == "horizontal":
        start,end = (x-50,y,35),(x+50,y,35)
    else:
        start,end = (x,y,36 if design=="short" else 30),(x,y,42)
    return Injector("AB"[player], start,end,RATE,CAP,
                    support_ft=tuple(v*width for v in SUPPORT) if width else ())


def dispatch(actions, stage, capacity):
    req = np.array([0. if a=="out" else RATE*SCHEDULES[a.split("-")[-1]][stage-1]
                    for a in actions])
    return req, req * min(1.,capacity/max(req.sum(),1e-30))


def simulate(rock, actions, *, capacity=PIPE, width=0., kinetics=1., benchmark=False,
             law="mobile", dt=1., diffusivity=0., snapshot=None,
             consistent_phase_fluxes=False, land_scanning=False, completion_spacing=None, shutin_dt=None):
    nz, ny, nx = rock[0].shape
    cfg = CO2XYZConfig(dx_ft=LENGTH[0]/nx,dy_ft=LENGTH[1]/ny,dz_ft=LENGTH[2]/nz,
                       max_dt_s=dt*DAY,dissolution_model=law,
                       dissolution_rate_s_inv=2e-7*kinetics, aqueous_diffusivity_m2_s=diffusivity,
                       consistent_phase_fluxes=consistent_phase_fluxes, land_scanning=land_scanning)
    solver = CO2XYZSolver(cfg)
    ref = hydrostatic_pressure_field((nz,ny,nx),cfg)
    state = initial_state(ref.shape)
    state["p_pa"] = ref.copy()
    wells = [well(i,a,width,benchmark) for i,a in enumerate(actions)]
    if completion_spacing is not None:
        wells = [replace(w,connection_spacing_ft=completion_spacing) if w is not None else None
                 for w in wells]
    ids = [i for i,w in enumerate(wells) if w is not None]
    pv = rock[-1]*solver.cell_volume
    mass = 0.
    rows = []
    controls = {}
    for stage in range(1,9):
        if stage == 7 and shutin_dt is not None:
            solver = CO2XYZSolver(replace(cfg, max_dt_s=shutin_dt*DAY))
        ctrl = None
        requested = planned = np.zeros(2)
        if stage <= 6 and ids:
            requested,planned = dispatch(actions,stage,capacity)
            key = tuple(planned)
            if key not in controls:
                specs = [replace(wells[i],target_m3_s=planned[i]) for i in ids]
                controls[key] = WellControl(specs,solver,rock,ref)
            ctrl = controls[key]
        factor = DAY*30*cfg.rho_co2_kg_m3
        delivered, bhp, days = np.zeros((3,2))
        if ids:
            state,d,_ = solver.advance(*rock,state,[],DAY*30,control=ctrl)
        else:
            d = dict(injected_co2_kg_stage=0.,**solver.component_masses(state,rock[-1]))
        if ctrl is not None:
            delivered[ids] = (ctrl.groups@ctrl.volumes)*cfg.rho_co2_kg_m3
            bhp[ids] = ctrl.max_bhp
            days[ids] = ctrl.capped_s/DAY
        if (abs(delivered.sum()-d["injected_co2_kg_stage"])>1e-6
                or (delivered>planned*factor+1e-6).any() or max(bhp)>CAP+1e-5
                or planned.sum()>capacity+1e-15):
            raise ValueError("Invalid delivery, BHP or pipeline ledger")
        mass += delivered.sum()
        p = (state["p_pa"]-ref)/1e6
        total = state["sg_mobile"]+state["sg_trapped"]
        error = abs(d["total_co2_kg"]-mass)/max(1.,mass)
        storage = abs(np.average(p,weights=pv)-mass/(
            cfg.rho_co2_kg_m3*pv.sum()*cfg.total_compressibility_pa_inv*1e6))
        if (error>1e-7 or storage>1e-5 or not all(np.isfinite(x).all() for x in state.values())
                or total.max()>1-cfg.swc+1e-9 or (total>state["sg_max"]+1e-9).any()
                or min(state[k].min() for k in ("sg_mobile","sg_trapped","c_dissolved_kg_m3")) < -1e-10):
            raise ValueError("Mass, pressure storage or state check failed")
        row = dict(stage=stage,peak_MPa=float(p.max()),mass_kg=mass,relative_error=error,
                   storage_error_MPa=storage,dissolved_kg=d["dissolved_kg"],
                   fraction=d["dissolved_kg"]/max(mass,1.),mobile_kg=d["mobile_gas_kg"],
                   trapped_kg=d["trapped_gas_kg"],peak_mobile=state["sg_mobile"].max())
        for i,tag in enumerate("AB"):
            row.update({tag+"_kg":delivered[i],tag+"_request":requested[i]*factor,
                        tag+"_dispatch":planned[i]*factor,tag+"_bhp_MPa":bhp[i]/1e6,
                        tag+"_curtailed_days":days[i]})
        rows.append(row)
        if snapshot is not None:
            snapshot(stage, state, p)
    return rows


def prepare(data,out,script,design):
    spe = load_spe10_components(str(data))
    out.mkdir(exist_ok=True,parents=True)
    digest = hashlib.sha256()
    for key in sorted(spe):
        digest.update(spe[key].tobytes())
    for f in (*SOURCE,"co2_xyz_wells.py",Path(__file__).name,Path(script).name):
        digest.update(Path(__file__).with_name(f).read_bytes())
    meta = json.dumps(dict(sha256=digest.hexdigest(),design=design),indent=2)
    path = out/"manifest.json"
    if path.exists() and path.read_text()!=meta:
        raise ValueError("Inputs or code changed. Use a new output directory.")
    path.write_text(meta)
    return spe


def cached(path,fn):
    if path.exists():
        return json.loads(path.read_text())
    result = fn()
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(result,allow_nan=False))
    temp.replace(path)
    return result
