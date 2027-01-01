"""Prescribed uniform footprint on nested Upper Ness grids."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from dataclasses import replace

from phase4_engine import DAY, LENGTH, PIPE, well
from phase4b_replay import accelerated, record, regrid
from phase4c_study import DIFFUSIVITY
from co2_3d_study import geology
from spe10_geologies import load_spe10_components
from co2_xyz_solver import CO2XYZConfig, CO2XYZSolver, hydrostatic_pressure_field, initial_state
from co2_xyz_wells import connections

PAIR=("inner-vertical-full","inner-short-ramp")
STAGES=(1,3,6,7,8)

def simulate(data,out,n):
    source=out/"prescribed_schedule.json"
    manifest=json.loads(source.read_text())
    schedule=np.asarray(manifest["stage_kg_per_well"],dtype=float)
    assert schedule.shape==(8,2) and np.isfinite(schedule).all()
    assert (schedule>=0).all() and (schedule[-2:]==0).all()
    filename=f"upper_ness-6-{n}-prescribed"
    path,arrays=out/(filename+".json"),out/(filename+".npz")
    parent,_=geology("upper_ness",6,load_spe10_components(str(data)))
    rock_id=hashlib.sha256(b"".join(a.tobytes() for a in parent)).hexdigest()
    design=dict(grid=n,parent_id=rock_id,schedule=manifest)
    assert rock_id==manifest["parent_id"],"Attached SPE10 geology differs from the saved baseline"
    if path.exists() and arrays.exists():
        if json.loads(path.read_text())["design"]!=design:
            raise ValueError("Checkpoint configuration differs. Choose a fresh output folder.")
        print("Reused",filename,flush=True)
        return

    rock=regrid(parent,n)
    cfg=CO2XYZConfig(dx_ft=LENGTH[0]/n,dy_ft=LENGTH[1]/n,dz_ft=LENGTH[2]/n,
                    max_dt_s=DAY,dissolution_rate_s_inv=2e-7,dissolution_model="mobile",
                    aqueous_diffusivity_m2_s=DIFFUSIVITY,consistent_phase_fluxes=True,land_scanning=True)
    solver=CO2XYZSolver(cfg)
    shape=(n,n,n)
    ref=hydrostatic_pressure_field(shape,cfg)
    state=initial_state(shape)
    state["p_pa"]=ref.copy()
    # Use the same fixed 12-ft axial segments and the same uniform transverse
    # support. Prescribe each segment's share in proportion to physical length.
    # The physical support is fixed and the overlap weights are grid dependent.
    scatter=np.zeros((2,np.prod(shape)))
    for i,action in enumerate(PAIR):
        spec=replace(well(i,action,width=1.),connection_spacing_ft=12.)
        segments=list(connections(spec,solver,rock[:3],ref))
        length=sum(s[4] for s in segments)
        for indices,weights,_,_,span in segments:
            np.add.at(scatter[i],indices,np.asarray(weights)*span/length)
    np.testing.assert_allclose(scatter.sum(axis=1),1.,rtol=0,atol=1e-12)
    snapshots={}
    rows=[]
    total=0.
    pv=rock[-1]*solver.cell_volume
    with accelerated():
        for s,mass in enumerate(schedule,1):
            rate=mass/(cfg.rho_co2_kg_m3*30*DAY)
            assert rate.sum()<=PIPE+1e-15
            q=(rate@scatter).reshape(shape)
            wells=[(*loc,q[loc]) for loc in zip(*np.nonzero(q>0))]
            actual=np.array([np.sum(w)*30*DAY*cfg.rho_co2_kg_m3 for w in rate[:,None]*scatter])
            np.testing.assert_allclose(actual,mass,atol=1e-6,rtol=0)
            state,d,_=solver.advance(*rock,state,wells,30*DAY)
            np.testing.assert_allclose(d["injected_co2_kg_stage"],actual.sum(),atol=1e-6,rtol=0)
            total+=actual.sum()
            p=(state["p_pa"]-ref)/1e6
            error=abs(d["total_co2_kg"]-total)/max(1.,total)
            storage=abs(np.average(p,weights=pv)-total/(
                cfg.rho_co2_kg_m3*pv.sum()*cfg.total_compressibility_pa_inv*1e6))
            assert error<1e-7 and storage<1e-5
            assert all(np.isfinite(x).all() for x in state.values())
            assert (state["sg_mobile"]+state["sg_trapped"]).max()<=1-cfg.swc+1e-9
            row=dict(stage=s,peak_MPa=float(p.max()),mass_kg=total,relative_error=error,
                     storage_error_MPa=storage,dissolved_kg=d["dissolved_kg"],
                     fraction=d["dissolved_kg"]/max(1.,total),peak_mobile=state["sg_mobile"].max())
            for i,tag in enumerate("AB"):
                row[tag+"_kg"]=actual[i]
                row[tag+"_request"]=mass[i]
                row[tag+"_dispatch"]=mass[i]
                row[tag+"_bhp_MPa"]=0. # Not evaluated. Removed from the saved scalar summary.
            rows.append(row)
            if s in STAGES:
                snapshots[f"{s}_pressure_mpa"]=p.copy()
                for k in ("sg_mobile","sg_trapped","c_dissolved_kg_m3"):
                    snapshots[f"{s}_{k}"]=state[k].copy()
            print(f"{n}³ stage {s}/8, A/B delivered kg {actual.round(2)}, peak buildup {p.max():.4f} MPa",flush=True)
    summary=record(rows)
    for tag in "AB":
        del summary[tag+"_bhp"]
        for row in rows:
            del row[tag+"_bhp_MPa"]
    temp=arrays.with_suffix(".tmp.npz")
    np.savez_compressed(temp,**snapshots)
    temp.replace(arrays)
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(dict(design=design,summary=summary,stages=rows),allow_nan=False))
    temp.replace(path)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("n",type=int)
    simulate(**vars(p.parse_args()))
