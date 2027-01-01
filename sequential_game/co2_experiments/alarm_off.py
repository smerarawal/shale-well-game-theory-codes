import os,json
from pathlib import Path
os.environ['CO2_STUDY_WORK']=str(Path('alarm_off').resolve())
Path('alarm_off').mkdir(exist_ok=True)
c=json.load(open('../../CO2_JOINT_ALARM_FEEDBACK_KAGGLE.ipynb'))['cells']
for i in range(1,7):
 s=''.join(c[i]['source']).split('development=[]')[0].replace('CO2XZConfig(dx_ft','CO2XZConfig(dissolution_rate_s_inv=0.,dx_ft').replace('return dict(case=case,target','return dict(obs=observed,case=case,target')
 exec(s)
def score(runs,l):
 misses=fp=pos=neg=0
 for b in runs:
    alerts=np.flatnonzero((b['obs']>=l).any(axis=1))
    d=alerts[0] if len(alerts) else np.inf
    f=b['first']
    pos+=(f>=0).sum();neg+=(f<0).sum()
    misses+=((f>=0)&(d>=f)).sum();fp+=(f<0).sum()*(d<DEADLINE)
 return dict(level=l,miss=misses,false=fp,positive=pos,negative=neg,balanced_loss=(misses/pos+fp/neg)/2)
old=dict(id='old',rule='absolute',level=.08,slope=0.,cut=.75,hold=3)
dev=[policy_trace(case,old,'fixed') for case in context('dev')]
levels=np.unique(np.concatenate([np.nanmax(b['obs'],axis=1) for b in dev]))
scores=pd.DataFrame([score(dev,l) for l in levels if l>0]).sort_values(['balanced_loss','level'])
scores.to_csv(OUT/'dev_thresholds.csv',index=False)
choice=dict(old,id='balanced',level=float(scores.iloc[0].level))
print(choice)
profiles=[]
for case in context('test'):
 for cfg in (old,choice):
    base=policy_trace(case,cfg,'fixed')
    for mode in ['fixed','private','shared_both']:
        r=base if mode=='fixed' else policy_trace(case,cfg,mode)
        profiles.append(evaluate(r,base,'repeat',cfg['id']+'_'+mode,mode,cfg)[0])
 pd.DataFrame(profiles).to_csv(OUT/'profiles.csv',index=False)
summary=settings_table(pd.DataFrame(profiles),['configuration'])
summary.to_csv(OUT/'summary.csv',index=False)
print(summary.to_string())
