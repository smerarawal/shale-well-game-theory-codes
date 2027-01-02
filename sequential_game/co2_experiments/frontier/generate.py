"""Run from the immiscible experiment workspace with dry_code first on PYTHONPATH."""
from pathlib import Path
import sys,json,os,hashlib,time
import numpy as np
sys.path.insert(0,str(Path.cwd()))
import co2_xyz_solver as sol
from co2_xyz_wells import WellControl,Injector
from plume_12ft_run import accelerated,geology,load_spe10_components,DIFFUSIVITY
from co2_3d_study import RATE,DAY
assert Path(sol.__file__).resolve()==Path('dry_code/co2_xyz_solver.py').resolve()
root=Path('frontier/fields');root.mkdir(exist_ok=True)
# Last block in each split stresses stratification or channel contrasts.
names=[('intermediate',r) for r in (17,18,19)]+[('challenging',r) for r in (17,18,19)]+[('challenging',r) for r in (20,21,22)]+[('intermediate',20),('tarbert',2),('tarbert',6)]
cfg=sol.CO2XYZConfig(dx_ft=10,dy_ft=10,dz_ft=1,max_dt_s=DAY,dissolution_rate_s_inv=0.,consistent_phase_fluxes=True,aqueous_diffusivity_m2_s=DIFFUSIVITY,land_scanning=True)
solver=sol.CO2XYZSolver(cfg)
shape=(48,24,48);ref=sol.hydrostatic_pressure_field(shape,cfg)
spe=load_spe10_components('input')
cap=350000.;dt=30*DAY
def job(m,j):
    kind,rep=names[m];role=['train','cal','test'][m%3]
    name=kind+'_'+str(rep)
    path=root/f'{name}_{j}.npz'
    if path.exists():return
    parent,meta=geology(kind,rep,spe)
    x=np.stack([a.repeat(2,0).repeat(2,2) for a in parent])
    if 6<=m<=9:
        # Exploratory barrier translated in x. The original is retained.
        x[0,:,:,31:35]*=.001
        x[2,28:32,:,6:]*=.002
        meta['extra_barriers']=True
    rng=np.random.default_rng(57000+m)
    new=np.array([[rng.uniform(70,200),rng.uniform(40,200)],[rng.uniform(280,410),rng.uniform(40,200)]])
    sites=new if j!=3 else np.array([[185,110],[295,130]])
    pv=x[3].sum()*solver.cell_volume
    # Closed-volume scale. Same near-limit requests at both layouts.
    total=min(1.5*RATE,pv*cfg.total_compressibility_pa_inv*cap/(9*dt)*[1.15,.68,.985,.985][j])
    split=np.array([.6,.6,.6,.5,.5,.5,.4,.4,.4])
    rates=np.zeros((12,2));rates[:9]=total*np.column_stack([split,1-split])
    assert rates.max()<=RATE and rates.sum(1).max()<=1.5*RATE+1e-15
    state=sol.initial_state(shape);state['p_pa']=ref.copy()
    gas=[];p=[];mass=[];bhp=[];peaks=[]
    with accelerated():
        for t,q in enumerate(rates):
            ctrl=None
            if q.sum():
                specs=[Injector('AB'[i],(a,b,[30,36][i]),(a,b,42),q[i],cap,support_ft=(120.,60.,12.),connection_spacing_ft=12.) for i,(a,b) in enumerate(sites)]
                ctrl=WellControl(specs,solver,x,ref)
            state,diag,_=solver.advance(*x,state,[],dt,control=ctrl)
            pressure=(state['p_pa']-ref)/1e6;g=state['sg_mobile']
            kg=(ctrl.groups@ctrl.volumes)*cfg.rho_co2_kg_m3 if ctrl else np.zeros(2)
            bh=ctrl.max_bhp if ctrl else np.zeros(2)
            assert bh.max()<=cap+1e-4 and (kg>=0).all() and (kg<=q*dt*cfg.rho_co2_kg_m3+1e-6).all()
            assert not state['sg_trapped'].any() and not state['c_dissolved_kg_m3'].any()
            mass.append(kg);bhp.append(bh.copy())
            assert abs(np.sum(mass)-diag['total_co2_kg'])<1e-5
            assert np.isfinite(pressure).all() and g.min()>=0 and g.max()<=1-cfg.swc+1e-7
            assert abs(np.average(pressure,weights=x[3])-np.sum(mass)/(cfg.rho_co2_kg_m3*pv*cfg.total_compressibility_pa_inv*1e6))<1e-6
            p.append(pressure.astype('f'));gas.append(g.astype('f'));peaks.append(pressure.max())
    tmp=path.with_suffix('.part.npz')
    np.savez_compressed(tmp,x=x.astype('f'),y=np.stack([gas,p]),rates=rates,sites=sites,kg=mass,bhp=bhp,peak=peaks,role=role,rock=name,profile=j,meta=json.dumps(meta))
    tmp.replace(path)
    print(name,j,role,'done',round(time.monotonic()-start),flush=True)
start=time.monotonic()
worker=int(sys.argv[1])
# Disjoint work queues.
for m,j in [(m,j) for j in [2,0,1,3] for m in range(12)][worker::6]:job(m,j)
