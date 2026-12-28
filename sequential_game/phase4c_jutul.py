"""Create matched controlled-well cases, run XYZ and compare JutulDarcy outputs."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from co2_xyz_solver import CO2XYZConfig, CO2XYZSolver, hydrostatic_pressure_field, initial_state
from co2_xyz_wells import Injector, WellControl, connections
from phase4b_replay import accelerated, geology, regrid
from spe10_geologies import load_spe10_components

N = 8
DAY = 86400.
BASE = 10e6
REPORT = DAY
STEPS = 45
CAPS = np.array([80000.,110000.])


def build(data,out):
    out.mkdir(exist_ok=True,parents=True)
    spe = load_spe10_components(str(data))
    cfg = CO2XYZConfig(dx_ft=60,dy_ft=30,dz_ft=6,gravity_m_s2=9.80665,
                       dissolution_rate_s_inv=0.,land_scanning=True,land_coefficient=1e15,
                       max_dt_s=DAY/8,consistent_phase_fluxes=True)
    solver = CO2XYZSolver(cfg)
    shape = (N,)*3
    ref = hydrostatic_pressure_field(shape,cfg,datum_pressure_pa=BASE)
    sites = ((2,2,6),(5,5,6))
    for name in ("homogeneous","upper_ness"):
        case = out/name
        case.mkdir(exist_ok=True)
        a = np.ones(shape)
        rock = [15*a,15*a,6*a,.22*a] if name=="homogeneous" else regrid(geology(name,2,spe)[0],N)
        rows, fields, wells = [], [], []
        transitions = [(2e-7,2e-7),(1.2e-6,8e-7),(9e-7,4e-7)]
        specs = []
        for tag,(x,y,z),cap in zip("AB",sites,CAPS):
            first = ((x+.5)*cfg.dx_ft,(y+.5)*cfg.dy_ft,z*cfg.dz_ft)
            last = (*first[:2],first[2]+cfg.dz_ft)
            spec = Injector(tag,first,last,1e-6,cap)
            parts = list(connections(spec,solver,rock[:3],ref))
            if len(parts)!=1 or len(parts[0][0])!=1:
                raise ValueError("Expected one identical perforation per simulator")
            wells.append([x+1,y+1,z+1,parts[0][2],ref[z,y,x]+cap])
            specs.append((first,last))
        np.savetxt(case/"wells_input.csv",wells,delimiter=",")
        np.savetxt(case/"rock.csv",np.column_stack([f.ravel() for f in rock]+[ref.ravel()]),delimiter=",")
        profile = np.repeat(transitions,[10,25,10],axis=0)
        np.savetxt(case/"requests.csv",profile,delimiter=",")
        state = initial_state(shape)
        state["p_pa"] = ref.copy()
        cache = {}
        mass = np.zeros(2)
        with accelerated():
            for i,q in enumerate(profile,1):
                key = tuple(q)
                if key not in cache:
                    injectors = [Injector(tag,*ends,rate,cap)
                                 for tag,ends,rate,cap in zip("AB",specs,q,CAPS)]
                    cache[key] = WellControl(injectors,solver,rock,ref)
                ctrl = cache[key]
                state,_,_ = solver.advance(*rock,state,[],REPORT,control=ctrl)
                volume = ctrl.groups@ctrl.volumes
                mass += volume*cfg.rho_co2_kg_m3
                rows.append([i,*ctrl.bhp+np.array([ref[z,y,x] for x,y,z in sites]),
                             *(ctrl.groups@ctrl.q),*mass])
                fields.append(np.column_stack([state["p_pa"].ravel(),state["sg_mobile"].ravel()]))
        np.savetxt(case/"xyz_wells.csv",rows,delimiter=",")
        np.savez_compressed(case/"xyz_fields.npz",data=fields)


def compare(out):
    rows = []
    for name in ("homogeneous","upper_ness"):
        case = out/name
        xyz = np.loadtxt(case/"xyz_wells.csv",delimiter=",")
        ext = np.loadtxt(case/"jutul_wells.csv",delimiter=",")
        cap = np.loadtxt(case/"wells_input.csv",delimiter=",")[:,4]
        request = np.loadtxt(case/"requests.csv",delimiter=",")
        fields = np.loadtxt(case/"jutul_fields.csv",delimiter=",").reshape(STEPS,N**3,2)
        with np.load(case/"xyz_fields.npz") as archive:
            original = archive["data"]
        assert (xyz[:,0]==ext[:,0]).all() and np.isfinite(fields).all()
        for result in (xyz, ext):
            active = result[:,3:5] > 1e-12
            if np.any(active & (result[:,1:3]-cap > 2)):
                raise ValueError(f"{name} flowing well exceeded its BHP cap")
            if np.any(result[:,3:5] > request + 2e-9):
                raise ValueError(f"{name} delivered well rate exceeded its request")

        def mode(pressure, rate, limit):
            if rate <= 1e-12:
                return "shut_in"
            return "bhp" if limit-pressure < 2 else "rate"
        for i in range(STEPS):
            a,b = original[i],fields[i]
            x,j = xyz[i],ext[i]
            ai,bi = a[:,1]>=.01,b[:,1]>=.01
            union = np.count_nonzero(ai | bi)
            row = dict(case=name,day=i+1,pressure_rmse_mpa=np.sqrt(np.mean((a[:,0]-b[:,0])**2))/1e6,
                       saturation_rmse=np.sqrt(np.mean((a[:,1]-b[:,1])**2)),
                       plume_iou=np.count_nonzero(ai & bi)/union if union else 1.)
            for k,tag in enumerate("AB"):
                mx = mode(x[1+k], x[3+k], cap[k])
                mj = mode(j[1+k], j[3+k], cap[k])
                active = "shut_in" not in (mx,mj)
                row.update({f"bhp_{tag}_difference_mpa":abs(x[1+k]-j[1+k])/1e6,
                            f"flowing_bhp_{tag}_difference_mpa":abs(x[1+k]-j[1+k])/1e6 if active else np.nan,
                            f"control_{tag}_xyz":mx,f"control_{tag}_jutul":mj,
                            f"rate_{tag}_difference_m3_s":abs(x[3+k]-j[3+k]),
                            f"mass_{tag}_xyz_kg":x[5+k],f"mass_{tag}_jutul_kg":j[5+k],
                            f"same_control_{tag}":mx==mj,
                            f"request_{tag}_m3_s":request[i,k]})
            rows.append(row)
    summaries = pd.DataFrame(rows)
    summaries.to_csv(out/"comparison.csv",index=False)
    checks = summaries.groupby("case")[["pressure_rmse_mpa","saturation_rmse"]].max()
    if (checks.pressure_rmse_mpa > .001).any() or (checks.saturation_rmse > .0001).any():
        raise ValueError("Matched case exceeded field-comparison tolerances")


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("mode",choices=("build","compare"))
    parser.add_argument("out",type=Path)
    parser.add_argument("--data",type=Path)
    args = parser.parse_args()
    if args.mode=="build":
        build(args.data,args.out)
    else:
        compare(args.out)
