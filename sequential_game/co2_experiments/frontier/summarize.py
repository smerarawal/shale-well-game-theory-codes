from pathlib import Path
import pandas as pd,numpy as np,zipfile,json
from itertools import permutations
r=pd.read_csv('solver.csv')
r=r[r.days==360]
records=[];decisions=[]
for (role,name),g in r.groupby(['role','rock']):
    g=g.sort_values('profile').set_index('profile')
    a=[]
    for j in range(4):
        with np.load(f'fields/{name}_{j}.npz') as v:
            a.append(v['peak'])
            assert np.isclose(v['kg'].sum(),g.loc[j,'kg'])
    a=np.array(a)
    records.append(dict(rock=name,role=role,feasible=int(g.feasible.sum()),peak_0_excess_Pa=(a[0].max()-.35)*1e6,near_new_peak_MPa=a[2].max(),near_known_peak_MPa=a[3].max(),new_minus_known_kg=g.loc[2,'kg']-g.loc[3,'kg'],post_injection_first=int(((a[:,:9].max(1)<=.35)&(a[:,9:].max(1)>.35)).sum())))
    if role!='test':continue
    for cap in [.349,.35,.351]:
        best=g[g.peak_MPa<=cap].kg.max()
        for order in permutations(range(4)):
            for count,j in enumerate(order,1):
                if g.loc[j,'peak_MPa']<=cap:break
            decisions.append(dict(rock=name,cap=cap,order='-'.join(map(str,order)),calls=count,regret_kg=best-g.loc[j,'kg']))
pd.DataFrame(records).to_csv('site_audit.csv',index=False)
pd.DataFrame(decisions).groupby(['cap','order'])[['calls','regret_kg']].sum().to_csv('orders.csv')
t=pd.read_csv('report_test/replay.csv')
t=t[~t.policy.isin(['peak','global_guard','local_guard','upper'])].drop(columns='model')
t.to_csv('baselines.csv',index=False)
with zipfile.ZipFile('Frontier_CPU.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in ['solver.csv','maps.csv','orders.csv','baselines.csv','site_audit.csv']:z.write(f)
    for f in Path('fields').glob('*.npz'):z.write(f)
print(pd.DataFrame(records).query("role=='test'").to_string(index=False))
