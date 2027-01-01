"""Nested vertical-only refinement through the day-90 stage."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import numpy as np

from phase4_engine import DAY,LENGTH,PIPE,well
from phase4b_replay import accelerated,regrid
from phase4c_study import DIFFUSIVITY
from co2_3d_study import geology
from spe10_geologies import load_spe10_components
from co2_xyz_solver import CO2XYZConfig,CO2XYZSolver,hydrostatic_pressure_field,initial_state
from co2_xyz_wells import connections

PAIR=("inner-vertical-full","inner-short-ramp")

def run(data,out,n):
    manifest=json.loads((out/"vertical_manifest.json").read_text())
    schedule=np.asarray(manifest["stage_kg_per_well"],float)
    assert schedule.shape==(8,2) and np.isfinite(schedule).all() and (schedule>=0).all()
    parent,_=geology("upper_ness",6,load_spe10_components(str(data)))
    parent_id=hashlib.sha256(b"".join(a.tobytes() for a in parent)).hexdigest()
    if parent_id!=manifest["parent_id"]:
        raise ValueError("Attached SPE10 files do not match the prescribed baseline")
    shape=(2*n,n,n)
    assert manifest["shape_zyx"]==list(shape)
    rock=[a.repeat(2,axis=0) for a in regrid(parent,n)]
    cfg=CO2XYZConfig(dx_ft=LENGTH[0]/n,dy_ft=LENGTH[1]/n,dz_ft=LENGTH[2]/(2*n),
                    max_dt_s=DAY,dissolution_rate_s_inv=2e-7,dissolution_model="mobile",
                    aqueous_diffusivity_m2_s=DIFFUSIVITY,consistent_phase_fluxes=True,land_scanning=True)
    solver=CO2XYZSolver(cfg)
    ref=hydrostatic_pressure_field(shape,cfg)
    scatter=np.zeros((2,int(np.prod(shape))))
    for i,action in enumerate(PAIR):
        specification=replace(well(i,action,width=1.),connection_spacing_ft=12.)
        segments=list(connections(specification,solver,rock[:3],ref))
        completion_length=sum(seg[4] for seg in segments)
        for indices,weights,_,_,length in segments:
            np.add.at(scatter[i],indices,np.asarray(weights)*length/completion_length)
    np.testing.assert_allclose(scatter.sum(1),1.,atol=1e-12,rtol=0)
    state=initial_state(shape)
    state["p_pa"]=ref.copy()
    total=0.
    assert (schedule[-2:]==0).all()
    if not (out/"vertical_stage_3.npz").is_file():
        raise ValueError("Verified day-90 checkpoint required")
    done=3
    for stage in range(3,9):
        filename=out/f"vertical_stage_{stage}.npz"
        if not filename.exists():
            break
        with np.load(filename,allow_pickle=False) as z:
            if json.loads(z["manifest"].item())!=(manifest["legacy_manifest"] if stage==3 else manifest):
                raise ValueError("Checkpoint belongs to a different schedule, grid or revision")
            state={k[6:]:z[k].copy() for k in z.files if k.startswith("state_")}
            summary=json.loads(z["summary"].item())
            total=summary["cumulative_mass_kg"]
            assert summary["day"]==30*stage
            np.testing.assert_allclose(total,schedule[:stage].sum(),atol=1e-6,rtol=0)
        done=stage
        print(f"Reused day {30*stage} checkpoint",flush=True)
    pv=rock[-1]*solver.cell_volume
    with accelerated():
        for i in range(done,8):
            stage=i+1
            print(f"Starting vertical stage {stage}/8",flush=True)
            target=schedule[i]
            rate=target/(cfg.rho_co2_kg_m3*30*DAY)
            assert rate.sum()<=PIPE+1e-15
            q=(rate@scatter).reshape(shape)
            sources=[(*idx,q[idx]) for idx in zip(*np.nonzero(q>0))]
            actual=(rate[:,None]*scatter).sum(1)*30*DAY*cfg.rho_co2_kg_m3
            np.testing.assert_allclose(actual,target,atol=1e-6,rtol=0)
            state,diag,_=solver.advance(*rock,state,sources,30*DAY)
            np.testing.assert_allclose(diag["injected_co2_kg_stage"],actual.sum(),atol=1e-6,rtol=0)
            total+=actual.sum()
            np.testing.assert_allclose(diag["total_co2_kg"],total,atol=1e-6,rtol=1e-7)
            pressure=(state["p_pa"]-ref)/1e6
            storage=total/(cfg.rho_co2_kg_m3*pv.sum()*cfg.total_compressibility_pa_inv*1e6)
            np.testing.assert_allclose(np.average(pressure,weights=pv),storage,atol=1e-5,rtol=0)
            summary=dict(day=30*stage,A_kg=float(actual[0]),B_kg=float(actual[1]),cumulative_mass_kg=float(total),
                         peak_buildup_mpa=float(pressure.max()),mass_residual_kg=float(diag["total_co2_kg"]-total))
            scratch=out/f"vertical_stage_{stage}.tmp.npz"
            np.savez_compressed(scratch,manifest=json.dumps(manifest),summary=json.dumps(summary),
                pressure_mpa=pressure,**{f"state_{k}":v for k,v in state.items()})
            scratch.replace(out/f"vertical_stage_{stage}.npz")
            print("Saved",summary,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("n",type=int)
    run(**vars(p.parse_args()))
