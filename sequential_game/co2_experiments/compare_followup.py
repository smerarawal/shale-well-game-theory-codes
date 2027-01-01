"""Summarize matched exploratory runs, retaining empty masks as missing."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from phase4b_analysis import compare
from phase4b_replay import record

out=Path('followup')
out.mkdir(exist_ok=True)
for folder,n in [('manage',16),('investment',16),('information',8)]:
    files=sorted(Path(folder).glob('*.csv'))
    assert len(files)==n
    d=pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
    d.to_csv(out/(folder+'.csv'),index=False)
    if folder=='information':
        assert len(d)==8*19*4
        print(d.groupby('info').agg({'baseline':'sum','cross':'sum','late':'sum','unneeded':'sum','brine':'mean'}))
        continue
    assert len(d)==16*19*11
    if folder=='investment':
        assert np.allclose(d.kgA,d.quota*.055*86400*180) and np.allclose(d.kgA,d.kgB)
    t=d.groupby('rule').agg(crossings=('cross','sum'),avoided=('avoided','sum'),new=('new','sum'),kgA=('kgA','mean'),kgB=('kgB','mean'),withdrawn_m3=('brine_m3','mean'),peak_MPa=('maxpressure','mean'))
    t.to_csv(out/(folder+'_summary.csv'))
    if folder=='investment':
        # Equal shares of crossing penalty and pumping bill, investor pays own gauge.
        # Gross incremental benefit = damage coefficient * system loss per crossing
        # minus volume coefficient * system cost per cubic metre.
        game=[]
        for mode in ('','100'):
            for player,other in [('A','B'),('B','A')]:
                for present in (False,True):
                    before=t.loc[other+mode if present else 'steady']
                    after=t.loc[('AB' if present else player)+mode]
                    game.append(dict(ratio=1 if mode else .5,player=player,other_invests=present,damage_coefficient=(before.crossings-after.crossings)/608,volume_coefficient=(after.withdrawn_m3-before.withdrawn_m3)/2))
        pd.DataFrame(game).to_csv(out/'break_even.csv',index=False)
rows=[];checks=[]
for f in sorted(Path('axes').glob('*.npz')):
    name,axis=f.stem.rsplit('_',1)
    a=np.load(f);b=np.load('dry/'+name+'_48.npz')
    def summary(data):return record(json.loads(str(data['records'])))
    checks.append(dict(case=name,axis=axis,**compare(summary(a),summary(b))))
    for i in range(8):
        def expand(x):
            for j in range(3):
                if x.shape[j]==24:x=x.repeat(2,j)
            return x
        g,h=expand(a['gas'][i]),b['gas'][i]
        u,v=g>=.01,h>=.01
        rows.append(dict(case=name,axis=axis,day=(i+1)*30,iou=(u&v).sum()/(u|v).sum() if (u|v).any() else np.nan,pressure_rmse_MPa=np.mean((expand(a['pressure'][i])-b['pressure'][i])**2)**.5,mobile_rmse=np.mean((g-h)**2)**.5))
t=pd.DataFrame(rows)
t.to_csv(out/'axes.csv',index=False)
pd.DataFrame(checks).to_csv(out/'scalar.csv',index=False)
print(t.pivot(index=['case','axis'],columns='day',values='iou').round(3).to_string())
print(pd.DataFrame(checks).query('passes==False'))
