"""Run from the experiment workspace after generate.py workers 0, 1 and 2 finish."""
from pathlib import Path
import hashlib,json,zipfile,numpy as np
base=Path('upgrade')
old=np.load('parallel/cpu_suite.npz',allow_pickle=False)
data={k:old[k] for k in ['rates','wells','full_rate','density','compressibility','length','cell_ft','maxgas']}
cases=[]
mass=[]
volume=np.prod(data['cell_ft'])*.3048**3
def add(n,i,role,x,y,ledger,source):
    x=x.astype('f')
    assert x.shape==(4,48,24,48) and np.isfinite(x).all() and x.min()>0
    assert y.shape==(16,48,24,48) and np.isfinite(y).all() and y[:8].min()>=0 and y[:8].max()<=data['maxgas']+1e-6
    key=hashlib.sha256(x.tobytes()).hexdigest()
    data['rock_'+n]=x
    data[n+'_'+str(i)]=y.astype('f')
    assert len(ledger)==8 and all(r['trapped_kg']==r['dissolved_kg']==0 for r in ledger)
    kg=np.array([[r['A_kg'],r['B_kg']] for r in ledger])
    assert (kg>=0).all() and (kg<=data['rates'][i]*data['density']*2592000+.001).all()
    np.testing.assert_allclose((y[:8]*x[3]).sum((1,2,3),dtype=float)*volume*data['density'],kg.sum(1).cumsum(),rtol=1e-6,atol=.001)
    np.testing.assert_allclose(y[8:].max((1,2,3)),[r['peak_MPa'] for r in ledger],atol=1e-6)
    assert max(max(r['A_bhp_MPa'],r['B_bhp_MPa']) for r in ledger)<=.350001
    mass.append(kg)
    cases.append(dict(rock=n,profile=i,role=role,hash=key,source=source))
for r in json.loads(str(old['cases'])):
    n,i=r['rock'],r['profile']
    k=n+'_'+str(i)
    add(n,i,'diagnostic' if r['role']=='transfer' else 'original',old['rock_'+n],old[k],json.loads(str(old['ledger_'+k])),'CPU_suite')
for rep,role,extra in [(14,'added','tarbert_0'),(15,'cal','tarbert_1'),(16,'test','upper_ness_0')]:
    for n in [f'{g}_{rep}' for g in ['friendly','intermediate','challenging']]+[extra]:
        rock=np.load(base/'fields'/f'{n}_rock.npz')
        for i in range(4):
            v=np.load(base/'fields'/f'{n}_{i}.npz')
            assert str(v['parent'])==str(rock['parent'])
            expected=('inner' if i%2==0 else 'outer')
            assert tuple(v['actions'])==(expected+'-vertical-'+('full' if i<2 else 'ramp'),expected+'-short-'+('ramp' if i<2 else 'full'))
            add(n,i,role,rock['fields'],np.concatenate([v['gas'],v['pressure']]),json.loads(str(v['records'])),str(rock['provenance']))
assert len(set(r['hash'] for r in cases))==33 and len(cases)==105
path=base/'upgrade_data.npz'
np.savez_compressed(path,**data,cases=json.dumps(cases),wellkg=mass)
with zipfile.ZipFile(base/'Upgrade_input.zip','w') as z:z.write(path,path.name)
with zipfile.ZipFile(base/'Upgrade_input.zip') as z:assert z.testzip() is None
print('OK',len(cases),path.stat().st_size,flush=True)
