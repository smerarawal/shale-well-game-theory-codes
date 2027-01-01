"""Assemble raw saved solver fields into the action pilot (no training)."""
from pathlib import Path
import hashlib, json, zipfile
import numpy as np
from trajectory_batch import ACTIONS
from rectangular_engine import well,dispatch,PIPE,LENGTH
from co2_xyz_solver import CO2XYZConfig
from co2_3d_study import RATE
cfg=CO2XYZConfig()
out={}
cases=[]
rocks={}
def add(name,role,profile,x,y):
    assert x.shape==(4,48,24,48) and y.shape==(16,48,24,48)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    key=hashlib.sha256(x.astype('f').tobytes()).hexdigest()
    assert rocks.setdefault(key,name)==name
    out['rock_'+name]=x.astype('f')
    out[name+'_'+str(profile)]=y.astype('f')
    cases.append(dict(rock=name,role=role,profile=profile,hash=key))
with np.load('pilot_fields.npz') as pilot:
    for n in sorted(k for k in pilot.files if not k.endswith('_output')):
        add(n,'pilot',0,pilot[n],pilot[n+'_output'])
for sub,role in [('trajectories','transfer'),('training_extra','extra')]:
    for p in sorted(Path(sub).glob('*_rock.npz')):
        n=p.stem[:-5]
        with np.load(p) as a:
            x=a['fields'];parent=str(a['parent'])
        for j,act in enumerate(ACTIONS):
            with np.load(p.with_name(n+f'_{j}.npz')) as a:
                assert str(a['parent'])==parent and tuple(a['actions'])==act
                add(n,role,j,x,np.concatenate([a['gas'],a['pressure']]))
assert len(rocks)==21 and len(cases)==57
wells=[];rates=[]
for act in ACTIONS:
    wells.append([[well(i,x).start_ft,well(i,x).end_ft] for i,x in enumerate(act)])
    rates.append([dispatch(act,t,PIPE)[1].tolist() if t<=6 else [0,0] for t in range(1,9)])
out.update(cases=json.dumps(cases),wells=wells,rates=rates,full_rate=RATE,length=LENGTH,
    compressibility=cfg.total_compressibility_pa_inv,density=cfg.rho_co2_kg_m3,cell_ft=[10.,10.,1.],maxgas=1-cfg.swc)
np.savez_compressed('action_data.npz',**out)
with zipfile.ZipFile('Action_input.zip','w') as z:z.write('action_data.npz')
print(len(cases),len(rocks))
