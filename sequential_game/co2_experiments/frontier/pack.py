"""Audit immiscible labels and build the only Kaggle input. Run in experiment workspace."""
from pathlib import Path
import zipfile,hashlib,json
import numpy as np,pandas as pd
from co2_xyz_wells import Injector,connections
import co2_xyz_solver as sol
root=Path('frontier')
cfg=sol.CO2XYZConfig(dx_ft=10,dy_ft=10,dz_ft=1,dissolution_rate_s_inv=0.)
solver=sol.CO2XYZSolver(cfg)
ref=sol.hydrostatic_pressure_field((48,24,48),cfg)
old=np.load('upgrade/upgrade_data.npz')
data={k:old[k] for k in ('full_rate','density','compressibility','length','cell_ft','maxgas')}
cases=[];wells=[];rates=[];mass=[];index=[];ledger=[]
def add(name,j,role,x,y,q,sites,kg,meta,actual):
    x=x.astype('f');y=y.astype('f')
    digest=hashlib.sha256(x.tobytes()).hexdigest()
    n=len(q)
    assert x.shape==(4,48,24,48) and y.shape==(2,n,48,24,48)
    assert np.isfinite(x).all() and np.isfinite(y).all() and x.min()>0
    assert y[0].min()>=0 and y[0].max()<=old['maxgas']+1e-6
    assert (kg>=0).all() and (kg<=q*old['density']*2592000+.001).all()
    np.testing.assert_allclose((y[0]*x[3]).sum((1,2,3),dtype=float)*solver.cell_volume*old['density'],kg.sum(1).cumsum(),rtol=1e-6,atol=.001)
    np.testing.assert_allclose(y[1].max((1,2,3)),actual,atol=1e-6)
    if 'rock_'+name in data:assert np.array_equal(x,data['rock_'+name])
    data['rock_'+name]=x;data[name+'_'+str(j)]=y
    sites=np.asarray(sites)
    wi=[]
    for i,(a,b) in enumerate(sites):
        spec=Injector('AB'[i],(a,b,[30,36][i]),(a,b,42),float(old['full_rate']),350000.,support_ft=(120.,60.,12.),connection_spacing_ft=12.)
        wi.append(sum(v[2] for v in connections(spec,solver,x,ref)))
    # Pressure proxy in MPa at full rate and initial brine mobility.
    drop=old['full_rate']*cfg.mu_brine_pa_s/(np.array(wi)*cfg.krw_endpoint*1e6)
    assert np.isfinite(drop).all() and min(drop)>0
    logk=np.log10(x[:3])
    cases.append(dict(rock=name,role=role,profile=j,hash=digest,steps=n,source=meta,contrast=float(logk.std()),anisotropy=float((logk[0]-logk[2]).mean()),Ax=sites[0,0],Ay=sites[0,1],Bx=sites[1,0],By=sites[1,1]))
    wells.append(sites);index.append(drop);rates.append(np.pad(q,((0,12-n),(0,0))));mass.append(np.pad(kg,((0,12-n),(0,0))))
    ledger.append(dict(rock=name,role=role,profile=j,peak_MPa=max(actual),feasible=max(actual)<=.35,kg=kg.sum(),days=30*n))
for i,r in enumerate(json.loads(str(old['cases']))):
    if r['role'] not in ['original','added','diagnostic']:continue
    k=r['rock'];j=r['profile'];y=old[k+'_'+str(j)].reshape(2,8,48,24,48)
    add(k,j,'legacy' if r['role']!='diagnostic' else 'diagnostic',old['rock_'+k],y,old['rates'][j],old['wells'][j,:,0,:2],old['wellkg'][i],r['source'],y[1].max((1,2,3)))
paths=sorted((root/'fields').glob('*_[0-3].npz'))
assert len(paths)==48
for path in paths:
    with np.load(path) as v:
        assert v['bhp'].max()<=350000.001
        add(str(v['rock']),int(v['profile']),str(v['role']),v['x'],v['y'],v['rates'],v['sites'],v['kg'],str(v['meta']),v['peak'])
df=pd.DataFrame(cases)
assert len(cases)==121 and df.hash.nunique()==37 and df.groupby('hash').role.nunique().max()==1
assert df.groupby('role').size().to_dict()==dict(legacy=49,diagnostic=24,train=16,cal=16,test=16)
for name,g in df[df.steps==12].groupby('rock'):
    ix=g.sort_values('profile').index
    assert list(df.loc[ix,'profile'])==list(range(4))
    assert np.array_equal(rates[ix[2]],rates[ix[3]]) and not np.array_equal(wells[ix[2]],wells[ix[3]])
    if g.role.iloc[0]=='test':
        for h in range(2):
            assert min(np.linalg.norm(wells[ix[2]][h]-wells[i][h]) for i in df.index[df.role!='test'])>0
df.to_csv(root/'maps.csv',index=False)
r=pd.DataFrame(ledger);r.to_csv(root/'solver.csv',index=False)
print(r[r.days==360].groupby(['role','rock']).feasible.sum(),flush=True)
p=root/'frontier_data.npz'
np.savez_compressed(p,**data,sites=wells,drop= index,rates=rates,wellkg=mass,cases=json.dumps(cases,default=lambda v:v.item()),peaks=r.peak_MPa.to_numpy())
with zipfile.ZipFile(root/'Frontier_input.zip','w') as z:z.write(p,p.name)
with zipfile.ZipFile(root/'Frontier_input.zip') as z:assert z.testzip() is None
print(len(cases),p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest())
