from pathlib import Path
import pandas as pd,numpy as np
from itertools import product
out=Path('wrap')
h=pd.read_csv('output/E/payoffs.csv')
g=pd.read_csv('output/E/game.csv')
rows=[]
for (k,fee,damage),z in h.groupby(['rock','fee','damage']):
    z=z.sort_values(['i','j'])
    a=z.payA.values.reshape(4,4);b=z.payB.values.reshape(4,4)
    real=a+b
    for rule in ['voluntary','half_rebate','full_rebate','bonus','mandate','private']:
        rebate={'half_rebate':fee*.5,'full_rebate':fee,'bonus':fee+.01}.get(rule,0)
        acts={'mandate':[1,3],'private':[0,2]}.get(rule,range(4))
        A=a+rebate*(np.arange(4)%2)[:,None];B=b+rebate*(np.arange(4)%2)[None,:]
        eq=[]
        for i,j in product(acts,repeat=2):
            if max(A[list(acts),j].max()-A[i,j],B[i,list(acts)].max()-B[i,j])<=1e-9:eq.append((i,j))
        if rule=='voluntary':assert set(eq)==set(zip(z[z.nash].i,z[z.nash].j))
        bilateral=[(i,j) for i,j in eq if i%2 and j%2]
        rows.append(dict(rock=k,fee=fee,damage=damage,rule=rule,nash=len(eq),any_shared=bool(bilateral),all_shared=len(eq)>0 and len(eq)==len(bilateral),one_way=sum(i%2+j%2==1 for i,j in eq),best_welfare=max([real[i,j] for i,j in eq],default=np.nan),worst_welfare=min([real[i,j] for i,j in eq],default=np.nan),best_possible=real.max(),transfer=rebate))
r=pd.DataFrame(rows);r.to_csv(out/'economics.csv',index=False)
t=r[r.fee>0].groupby('rule').agg(games=('rock','size'),any_shared=('any_shared','sum'),all_shared=('all_shared','sum'),one_way=('one_way','sum'),equilibria=('nash','sum'))
print(t);t.to_csv(out/'econ_summary.csv')
b=r.pivot(index=['rock','fee','damage'],columns='rule',values='best_welfare')
print('Mandate vs private (best equilibrium)',(b.mandate>b.private+1e-9).sum(),(b.mandate<b.private-1e-9).sum())
v=pd.read_csv('full/D/stages.csv')
s=pd.read_csv('full/D/fault_screen.csv')
a=v.groupby(['rock','mode']).agg(kg=('injected_kg','sum'),water=('brine_m3','sum'),peak=('peak_MPa','max'))
a['cross']=s.groupby(['rock','mode']).first_cross_day.apply(lambda d:(d>0).sum())
rows=[]
for k in a.index.get_level_values(0).unique():
    for baseline,action in [('simultaneous','brine50'),('simultaneous','brine100'),('brine50','brine100')]:
        u=a.loc[(k,baseline)];w=a.loc[(k,action)]
        rows.append(dict(rock=k,baseline=baseline,action=action,kg_added=w.kg-u.kg,water_added=w.water-u.water,avoidable_fraction=(u.cross-w.cross)/19,peak_reduction=u.peak-w.peak))
z=pd.DataFrame(rows)
z['kg_per_m3']=z.kg_added/z.water_added;z['exposure_per_m3']=z.avoidable_fraction/z.water_added
z.to_csv(out/'brine.csv',index=False)
t=z.groupby(['baseline','action']).sum(numeric_only=True)[['kg_added','water_added','avoidable_fraction']]
print(t.assign(kg_per_m3=t.kg_added/t.water_added,exposure_per_m3=t.avoidable_fraction/t.water_added).to_string())
