import sys, json
from pathlib import Path
import numpy as np
from rectangular_engine import simulate
from plume_12ft_run import PAIR,CASES,accelerated,geology,load_spe10_components,DIFFUSIVITY
import co2_xyz_solver
assert Path(co2_xyz_solver.__file__).resolve()==Path('dry_code/co2_xyz_solver.py').resolve()
root=Path('axes');root.mkdir(exist_ok=True)
spe=load_spe10_components('input')
jobs=[(k,r,m) for k,r in reversed(CASES) for m in ('x','y')]+[(k,r,'half') for k,r in [('upper_ness',4),('friendly',3)]]
for k,r,m in jobs[int(sys.argv[1])::3]:
 p=root/f'{k}_{r}_{m}.npz'
 if p.exists():continue
 rock,_=geology(k,r,spe)
 fields=[a.repeat(2,0).repeat(2 if m!='x' else 1,1).repeat(2 if m!='y' else 1,2) for a in rock]
 gas=[];pressure=[]
 def save(stage,state,p):
    assert not state['sg_trapped'].any() and not state['c_dissolved_kg_m3'].any()
    gas.append(state['sg_mobile'].copy());pressure.append(p.copy())
 with accelerated():
    data=simulate(fields,PAIR,width=1.,kinetics=0.,dt=.5 if m=='half' else 1.,diffusivity=DIFFUSIVITY,completion_spacing=12.,consistent_phase_fluxes=True,land_scanning=True,snapshot=save)
 assert len(data)==8 and all(x['dissolved_kg']==x['trapped_kg']==0 for x in data)
 np.savez_compressed(p,gas=gas,pressure=pressure,records=json.dumps(data));print(p)
