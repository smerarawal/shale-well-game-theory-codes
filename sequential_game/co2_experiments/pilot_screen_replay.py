import pandas as pd,numpy as np,zipfile,sys
from pathlib import Path
z=zipfile.ZipFile(sys.argv[1])
p=pd.read_csv(z.open("predictions.csv"))
d=p[p.model=="joint_ensemble"].copy()
a=np.load("pilot_fields.npz")
cap=.35+1e-10
assert len(d)==72
d["peak"]=[a[r.rock+"_output"][7+r.day//30].max() for r in d.itertuples()]
assert all((a[r.rock+"_output"][r.day//30-1]>=.01).sum()==r.true_cells for r in d.itertuples())
d["pred"]=d.peak+d.peak_error_mpa
d['above']=d.peak>cap
d['raw_clear']=d.pred<=cap
d['false_safe']=d.above & d.raw_clear
d['false_reject']=(~d.above)&(~d.raw_clear)
d['distance_Pa']=(d.peak-.35)*1e6
# Descriptive leave-one-rock-out margins only. Folds reuse training data.
for rock in d.rock.unique():
    rest=d[d.rock!=rock]
    sel=d.rock==rock
    d.loc[sel,'hi']=max(0,-rest.peak_error_mpa.min())
    d.loc[sel,'lo']=max(0,rest.peak_error_mpa.max())
d['ambiguous']=(d.pred-d.lo<=cap)&(d.pred+d.hi>cap)
d['miss_after_margin']=d.above&(d.pred+d.hi<=cap)
print(d[['above','false_safe','false_reject','ambiguous','miss_after_margin']].sum())
print(d.groupby('rock')[['peak','pred','above','false_safe','ambiguous']].agg({'peak':'max','pred':'max','above':'sum','false_safe':'sum','ambiguous':'sum'}))
print(d[d.false_safe][['rock','day','peak','pred','peak_sd_mpa']])
if '--save' in sys.argv:d.to_csv('pilot_screen_replay.csv',index=False)
