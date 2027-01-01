from pathlib import Path
import numpy as np,json,zipfile
root=Path('input');root.mkdir(exist_ok=True)
d=dict(np.load('../action_data.npz'))
for r in json.loads(str(d['cases'])):
    k=r['rock'];i=r['profile']
    p={'pilot':'axes/'+k+'_x.npz','transfer':'trajectories/'+k+'_'+str(i)+'.npz','extra':'training_extra/'+k+'_'+str(i)+'.npz'}[r['role']]
    with np.load('../'+p) as data:
        assert np.array_equal(data['gas'].astype('f'),d[k+'_'+str(i)][:8])
        assert np.array_equal(data['pressure'].astype('f'),d[k+'_'+str(i)][8:])
        d['ledger_'+k+'_'+str(i)]=data['records']
for name in ['homogeneous','upper_ness']:
    p=Path('../../p4c_external/jutul')/name
    d[name+'_xyz']=np.load(p/'xyz_fields.npz')['data']
    for n in ['jutul_fields','jutul_wells','xyz_wells','requests','wells_input']:
        d[name+'_'+n]=np.loadtxt(p/(n+'.csv'),delimiter=',')
np.savez_compressed('cpu_suite.npz',**d)
with zipfile.ZipFile(root/'CPU_suite_input.zip','w') as z:z.write('cpu_suite.npz')
print(len(d))
