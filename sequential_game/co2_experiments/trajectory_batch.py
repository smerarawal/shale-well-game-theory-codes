"""Generate or audit a matched fixed-grid batch. Run with dry_code first on PYTHONPATH."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
from plume_12ft_run import PAIR, accelerated, geology, load_spe10_components, DIFFUSIVITY
from rectangular_engine import simulate, well, CAP, LENGTH
from co2_xyz_solver import CO2XYZConfig
import co2_xyz_solver

ROOT = Path("trajectories")
ROCKS = [("friendly",11),("intermediate",11),("challenging",11),("tarbert",4),
         ("upper_ness",1),("tarbert",5)]
ACTIONS = [PAIR, ("outer-vertical-full","outer-short-ramp"),
           ("inner-vertical-ramp","inner-short-full"), ("outer-vertical-ramp","outer-short-full")]

def generate(worker):
    assert Path(co2_xyz_solver.__file__).resolve()==Path("dry_code/co2_xyz_solver.py").resolve()
    ROOT.mkdir(exist_ok=True)
    spe=load_spe10_components("input")
    for kind,rep in ROCKS[worker::3]:
        parent,meta=geology(kind,rep,spe)
        rock=[v.repeat(2,0).repeat(2,2) for v in parent]
        name=f"{kind}_{rep}"
        digest=hashlib.sha256(np.stack(parent).tobytes()).hexdigest()
        rock_path=ROOT/f"{name}_rock.npz"
        if rock_path.exists():
            with np.load(rock_path) as previous:
                assert np.array_equal(previous["fields"],rock)
        else:
            np.savez_compressed(rock_path,fields=np.stack(rock),provenance=json.dumps(meta),parent=digest)
        for j,actions in enumerate(ACTIONS):
            path=ROOT/f"{name}_{j}.npz"
            if path.exists():
                with np.load(path) as old:
                    assert str(old["parent"])==digest and tuple(old["actions"])==actions
                continue
            gas,pressure=[],[]
            def capture(stage,state,p):
                assert not state["sg_trapped"].any() and not state["c_dissolved_kg_m3"].any()
                gas.append(state["sg_mobile"].copy())
                pressure.append(p.copy())
            with accelerated():
                rows=simulate(rock,actions,width=1.,kinetics=0.,diffusivity=DIFFUSIVITY,
                              completion_spacing=12.,consistent_phase_fluxes=True,
                              land_scanning=True,snapshot=capture)
            tmp=path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp,gas=gas,pressure=pressure,actions=actions,parent=digest,records=json.dumps(rows))
            tmp.replace(path)
            print(path,flush=True)

def audit():
    cfg=CO2XYZConfig()
    volume=np.prod(LENGTH)*.3048**3/(48*24*48)
    records=[]; hashes=set();files=[]
    for kind,rep in ROCKS:
        name=f"{kind}_{rep}"
        rock_path=ROOT/f"{name}_rock.npz"
        files.append(rock_path)
        with np.load(rock_path) as a:
            rock=a["fields"];digest=str(a["parent"]);meta=json.loads(str(a["provenance"]))
        assert rock.shape==(4,48,24,48) and np.isfinite(rock).all()
        parent=rock[:,::2,:,::2].copy()
        assert hashlib.sha256(parent.tobytes()).hexdigest()==digest and digest not in hashes
        hashes.add(digest)
        for j,actions in enumerate(ACTIONS):
            f=ROOT/f"{name}_{j}.npz"
            files.append(f)
            with np.load(f) as a:
                assert str(a["parent"])==digest and tuple(a["actions"])==actions
                gas=a["gas"];pres=a["pressure"];rows=json.loads(str(a["records"]))
            assert gas.shape==pres.shape==(8,48,24,48) and len(rows)==8
            assert np.isfinite(pres).all() and np.isfinite(gas).all()
            assert gas.min()>=0 and gas.max()<=1-cfg.swc+1e-9
            mass=(gas*rock[-1]).sum((1,2,3))*cfg.rho_co2_kg_m3*volume
            cumulative=0.
            for i,row in enumerate(rows):
                assert row["stage"]==i+1 and row["trapped_kg"]==row["dissolved_kg"]==0
                cumulative+=row["A_kg"]+row["B_kg"]
                if i>=6:assert row["A_kg"]==row["B_kg"]==0
                assert max(row["A_bhp_MPa"],row["B_bhp_MPa"])<=CAP/1e6+1e-9
                assert abs(mass[i]-cumulative)<1e-6 and abs(row["mass_kg"]-cumulative)<1e-6
                assert abs(row["peak_MPa"]-pres[i].max())<1e-10
                records.append(dict(rock=name,parent=digest,source=json.dumps(meta),profile=j,
                    actionA=actions[0],actionB=actions[1],wellA=well(0,actions[0]).start_ft,
                    wellB=well(1,actions[1]).start_ft,day=30*(i+1),field_error_kg=abs(mass[i]-cumulative),**row))
    df=pd.DataFrame(records)
    assert len(df)==192 and df.groupby("parent").profile.nunique().eq(4).all()
    df.to_csv(ROOT/"manifest.csv",index=False)
    files.append(ROOT/"manifest.csv")
    with zipfile.ZipFile("CPU_trajectories.zip","w",zipfile.ZIP_STORED) as z:
        for p in files:z.write(p,p.name)
    with zipfile.ZipFile("CPU_trajectories.zip") as z:assert z.testzip() is None
    print(df.groupby("profile").agg(peak=("peak_MPa","max"),error=("field_error_kg","max")))
    print(df[df.day==180].pivot(index="rock",columns="profile",values="mass_kg"))
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("worker",choices=["0","1","2","audit"])
    args=parser.parse_args()
    if args.worker=="audit":audit()
    else:generate(int(args.worker))
