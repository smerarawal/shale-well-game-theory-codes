from pathlib import Path
import pandas as pd,numpy as np
root=Path('wrap')
g=pd.read_csv('output/E/game.csv').set_index(['rock','i','j'])
s=pd.read_csv('output/E/stress.csv')
lim=s[s.initially_stable].filter(like='critical').values
rows=[]
for path in sorted(root.glob('pair_*.csv')):
    x=pd.read_csv(path).sort_values('day')
    k=x.rock.iloc[0];i=int(x.i.iloc[0]);j=int(x.j.iloc[0])
    assert len(x)==8
    target=g.loc[(k,i+1,j+1)];priv=g.loc[(k,i,j)]
    p=x[['f0','f1','f2','f3']].values
    hits=int((p[:,None,:]>=lim).any((0,2)).sum())
    rows.append(dict(rock=k,i=i,j=j,original_private_kg=priv.A+priv.B,shared_kg=target.A+target.B,matched_kg=x.A.sum()+x.B.sum(),original_private_peak=priv.peak,shared_peak=target.peak,matched_peak=x.peak.max(),original_private_cross=priv.crossings,shared_cross=target.crossings,matched_cross=hits))
a=pd.DataFrame(rows)
assert len(a)==24 and not a.duplicated(['rock','i','j']).any()
a['difference_kg']=a.matched_kg-a.shared_kg
a['shared_minus_matched']=a.shared_peak-a.matched_peak
a.to_csv(root/'equal_mass.csv',index=False)
print(a.groupby('rock').mean().round(6).to_string())
print(a.mean(numeric_only=True));print(a.difference_kg.abs().max(),(a.shared_minus_matched< -1e-6).sum(),(a.shared_minus_matched>1e-6).sum())
