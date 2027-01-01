from pathlib import Path
import time,zipfile
import numpy as np,pandas as pd,matplotlib.pyplot as plt
from phase4b_analysis import compare
from phase4b_replay import record
from phase4c_analysis import FIELD_LIMITS
out=Path('immiscible');out.mkdir(exist_ok=True)
rows=[];scalars=[]
for p in sorted(Path('dry').glob('*.csv')):
 d=pd.read_csv(p)
 assert len(d)==24 and (d.trapped_kg==0).all() and (d.dissolved_kg==0).all()
 old=pd.read_csv(Path('off')/p.name)
 def rec(k):return record(d[d.grid==k].to_dict('records'))
 fine=np.load(p.with_name(p.stem+'_48.npz'))
 for g in ['24','vertical']:
    r=rec(g);s=rec('48')
    scalars.append(dict(case=p.stem,grid=g,**compare(r,s),max_mass_error=max(r['error'],s['error'])))
    a=np.load(p.with_name(p.stem+'_'+g+'.npz'))
    for i in range(8):
        def expand(v):
            for axis in range(3):
                if v.shape[axis]==24:v=v.repeat(2,axis)
            return v
        def rmse(k):return np.sqrt(np.mean((expand(a[k][i])-fine[k][i])**2))
        u=a['gas'][i];v=fine['gas'][i]
        b=48//len(u)
        avg=v.reshape(len(u),b,24,2,24,2).mean(axis=(1,3,5))
        def iou(x,y,t):
            masks=(x>=t,y>=t)
            union=np.logical_or(*masks).sum()
            return np.logical_and(*masks).sum()/union if union else np.nan
        x=expand(u)
        ov=iou(x,v,.01)
        assert np.isclose(ov,d[d.grid==g].iloc[i].iou,equal_nan=True)
        rows.append(dict(case=p.stem,grid=g,day=30*(i+1),iou=ov,prior=old[old.grid==g].iloc[i].iou,half_pct=iou(x,v,.005),two_pct=iou(x,v,.02),common=iou(u,avg,.01),coarse_expanded_cells=(x>=.01).sum(),fine_cells=(v>=.01).sum(),pressure_rmse_mpa=rmse('pressure'),mobile_rmse=rmse('gas'),peak_coarse=u.max(),peak_fine=v.max()))
assert len(rows)==144
t=pd.DataFrame(rows);z=pd.DataFrame(scalars)
t.to_csv(out/'grid_by_day.csv',index=False);z.to_csv(out/'scalar.csv',index=False)
v=t[t.grid=='vertical']
print(z[z.grid=='vertical'].to_string(index=False))
print(v[['pressure_rmse_mpa','mobile_rmse']].max())
print(v[v.case=='friendly_3'].tail(3).to_string())
print(v.groupby('day').iou.agg(['count',lambda x:(x>=.90).sum()]))
fig,ax=plt.subplots(figsize=(11,5),layout='constrained')
data=v.pivot(index='case',columns='day',values='iou')
ax.imshow(data.values,aspect='auto',vmin=0,vmax=1,cmap='viridis')
for (i,j),q in np.ndenumerate(data.values):
 ax.text(j,i,'—' if np.isnan(q) else f'{q:.3f}'+(' *' if q<.9 else ''),ha='center',va='center',color='white' if q<.5 else 'black')
ax.set(xticks=range(8),xticklabels=data.columns,yticks=range(9),yticklabels=data.index,title='Mobile plume overlap   •   24 × 24 × 48 against 48³',xlabel='Day   |   * Below 0.90     — Both masks empty at the 1% cutoff')
fig.savefig(out/'Overlap.png',dpi=170)
assert len(list(Path('paced').glob('*.csv')))==192, 'Run pace.py first'
time.sleep(1)
def load(k):return pd.concat([pd.read_csv(p) for p in sorted(Path(k).glob('*.csv'))],ignore_index=True)
a,b=load('feedback'),load('paced')
a["alarm"]=a["alarm"].astype(float);b["alarm"]=b["alarm"].astype(float)
pd.testing.assert_frame_equal(a[a['mode']=='fixed'].reset_index(drop=True),b[b['mode']=='fixed'].reset_index(drop=True))
d=pd.concat([a,b[b['mode']!='fixed']],ignore_index=True)
keys=['network','earth','layout','quota','interval','outage','seed','texture_seed']
assert d.groupby(keys)['mode'].nunique().eq(8).all() and len(d)==1536
assert (d.cross==d.ref-d.avoided+d.new).all()
d.to_csv(out/'feedback.csv',index=False)
def table(cols):
 t=d.groupby(cols+['mode']).agg(cases=('seed','size'),cross=('cross','sum'),reference=('ref','sum'),avoided=('avoided','sum'),new=('new','sum'),timely=('timely','sum'),false=('false','sum'),miss=('miss','sum'),post_cross=('post_cross','sum'),late_kg=('latekg','mean'),late_MPa=('late','mean'),early_MPa=('early','mean'),mean_worst_margin=('worst','mean'))
 t.to_csv(out/('summary_'+'_'.join(cols)+'.csv'));return t
print(table([]).to_string());table(['network','interval','outage']);table(['quota','earth'])
(out/'Readme.md').write_text("""# Immiscible research baseline
Both transfer terms were explicitly disabled. Trapped gas was held at its initial zero value. All controls and numerical cutoffs are inherited exploratory assumptions. Results cannot establish field safety. No mineral trapping. No dissolution or trapping model calibration implied.

Nine parents, each at three resolutions. 180 days of injection and 60 days shut in. Primary overlap is intersection over union of mobile gas saturation ≥1% on the fine grid. Blank means both masks empty. The half and two percent masks and fine saturation averaged to the comparison grid are diagnostics only. Prior = dissolution off with trapping on. Scalar pass uses the existing phase4b comparison in the embedded code. Field thresholds from phase4c_analysis are distinct. Pressure RMSE is for buildup in MPa. Synthetic parents are local realizations.

Feedback uses 192 matched 2D contexts for each policy. Networks crossed with layouts, two quota levels, two texture and noise seed pairs, two geology families, daily or weekly sampling and with or without an added outage. Random missing readings persist even without a scheduled outage. 19 synthetic stress assumptions share each trace. Counts are scenario evaluations, not independent events. The 2D solver uses prescribed rates without 3D well controls. No quake magnitudes or frequencies are inferred.
Fixed finishes by day 166. Steady spreads the target over 180 days and has no alarms. Private/shared use the previous 0.08 MPa threshold with a 25% reduction for three days on each trigger. Forecast policies fit linear gauge-to-patch forecasts on separate development cases and warn when any stable stress case could cross. One-well selection uses x-z proximity to the most threatened patch. No causal attribution. Quota variants prevent catch-up above the original uncurtailed pace. Timely and false counts use fixed crossings and alarms before day 180. Oracle columns are diagnostic scores if exact stress were given, not closed-loop control. Late mass covers days 167–180. Post-cross counts first crossings after injection.

Reproduction from the original workspace: run in runs/mentor_review, with dry_code then vertical/vertical_240d_code on PYTHONPATH and SPE10 files under input. Run dry_run.py without arguments to prepare the solver, then with each worker argument 0, 1, 2. Run feedback.py and pace.py with the original joint notebook two directories above, then dry_audit.py. Keep the previous off CSVs for comparison. The ZIP omits raw SPE10, large snapshots and Python environment.""")
with zipfile.ZipFile('Immiscible_results.zip','w',zipfile.ZIP_DEFLATED) as dest:
 for pat in ['immiscible/*','dry/*.csv','off/*.csv','dry_run.py','dry_code/*.py','feedback.py','pace.py','dry_audit.py','grid_off.py','rectangular_engine.py','vertical/vertical_240d_code/*.py','feedback/*.npy','feedback/deadline_embedded_solver/*.py']:
    for path in Path('.').glob(pat):dest.write(path)
 dest.write('../../CO2_JOINT_ALARM_FEEDBACK_KAGGLE.ipynb','CO2_JOINT_ALARM_FEEDBACK_KAGGLE.ipynb')
with zipfile.ZipFile('Immiscible_results.zip') as archive:assert archive.testzip() is None
print('Verified')
