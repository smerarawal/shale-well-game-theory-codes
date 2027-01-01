from pathlib import Path
import os,json,sys
root=Path('feedback');root.mkdir(exist_ok=True)
os.environ['CO2_STUDY_WORK']=str(root.resolve())
cells=json.load(open('../../CO2_JOINT_ALARM_FEEDBACK_KAGGLE.ipynb'))['cells']
for i in range(1,7):
 src=''.join(cells[i]['source']).split('development=[]')[0]
 if i==3:
    old='sg_trap_new = np.maximum(sg_trap, target_trapped)'
    assert src.count(old)==1
    src=src.replace(old,'sg_trap_new = sg_trap.copy()')
 if i==5:
    src=src.replace('CO2XZConfig(dx_ft','CO2XZConfig(dissolution_rate_s_inv=0.,dx_ft').replace('texture = gaussian_filter','if geology_name in ("barrier","channel"): rng=np.random.default_rng(texture_seed)\n        texture = gaussian_filter').replace('maximum_residual = max','assert not state["sg_trapped"].any() and not state["c_dissolved_kg_m3"].any()\n        maximum_residual = max')
 exec(src)
assert len(STRESS_IDS)==19
margins=MARGIN0[STRESS_IDS]/MU[STRESS_IDS,None]
old=dict(id='old',rule='absolute',level=.08,slope=0.,cut=.75,hold=3)
def features(x):
 return np.column_stack([np.ones(len(x)),pd.DataFrame(x).ffill().fillna(0.)])
def fit(net):
 global section_factory
 dev=[]
 for case in context('dev'):
    if case['network']!='near_wells':continue
    for interval in (1,7):
        c=dict(case,network=net,interval=interval)
        b=observe(c,old,'fixed')
        d=np.flatnonzero(np.isfinite(b['obs']).any(axis=1)&(DAYS<DEADLINE))
        t=b['trace'][:,0]
        y=np.array([b['trace'][(t>=k)&(t<=k+interval),1:5].max(axis=0) for k in d])
        dev.append((features(b['obs'])[d],y))
 X,Y=map(np.vstack,zip(*dev))
 return np.linalg.lstsq(X,Y,rcond=None)[0]
exec(''.join(cells[6]['source']).split('development=[]')[0].replace('def policy_trace','def observe').replace('return dict(case=case,target','return dict(obs=observed,case=case,target'))
def run(c,mode,W):
 net=c['network'];g,owners,_=NET[net];interval=c['interval']
 advance=section_factory(c['layout'],net,c['earth'])
 noise,present=observations(c['seed'],len(g),interval,c['outage'])
 last=np.zeros(len(g));held=np.zeros(2,int);cuts=np.zeros(2,int)
 target=MAX_RATE*DAY*DEADLINE*c['quota'];remaining=np.full(2,target)
 trace=[(0.,0.,0.,0.,0.)];p=np.zeros(4+len(g));alerts=[];flows=[];oracle=np.full(len(margins),np.inf)
 for d in DAYS:
    if d:
        p,sub=advance(q,d-1);trace.extend([v[:5] for v in sub])
    if d>=DEADLINE:q=np.zeros(2);continue
    valid=present[d];last[valid]=(p[4:]+noise[d])[valid]
    flag=valid&(last>=old['level'])
    pick=np.zeros(2,bool)
    pred=np.r_[1.,last]@W
    risk=pred[None,:]>=margins
    if valid.any():oracle[risk.any(axis=1)]=np.minimum(oracle[risk.any(axis=1)],d)
    if mode=='private':
        pick=np.array([flag[(owners==j)|(owners==-1)].any() for j in range(2)])
    elif mode=='shared':pick[:]=flag.any()
    elif mode in ('forecast_one','forecast_both') and valid.any() and risk.any():
        if mode=='forecast_both':pick[:]=True
        else:
            patch=np.unravel_index(np.argmax(pred[None,:]-margins),risk.shape)[1]
            # Geometric proximity in the modeled x-z plane, not a causal well contribution.
            distance=np.linalg.norm((LAYOUTS[c['layout']]-PATCHES[patch])[:,[0,2]],axis=1)
            pick[distance.argmin()]=True
    if (mode=='fixed' and flag.any()) or pick.any():alerts.append(d)
    held[pick]=d+old['hold']
    balance=np.maximum(remaining,0)/DAY
    paced=np.minimum(MAX_RATE,balance/(DEADLINE-d-14)) if d<DEADLINE-14 else MAX_RATE
    q=np.minimum(balance,paced*np.where(d<held,old['cut'],1.))
    cuts+=(d<held)&(balance>0);remaining-=q*DAY;flows.append(q.copy())
 a=np.array(trace);f,m=first_crossing(a[:,0],a[:,1:]);f=f[STRESS_IDS]
 assert np.allclose(np.sum(flows,axis=0)*DAY,target-remaining)
 return dict(first=f,t=alerts[0] if alerts else np.inf,oracle=oracle,margin=m[STRESS_IDS],target=target,kg=target-remaining,cuts=cuts,early=a[a[:,0]<=166,1:].max(),late=a[(a[:,0]>166)&(a[:,0]<=180),1:].max(),post=a[a[:,0]>180,1:].max(),latekg=np.sum(flows[166:])*DAY)
for net in NET:
 W=fit(net);np.save(root/(net+'.npy'),W)
 for idx,(earth,layout,quota,interval,outage,seed) in enumerate(product(('barrier','channel'),LAYOUTS,(.05,.125),(1,7),(False,True),range(2))):
    path=root/f'{net}_{idx}.csv'
    if path.exists():continue
    texture_seed=210+seed
    c=dict(network=net,earth=earth,layout=layout,quota=quota,interval=interval,outage=outage,seed=816+seed,texture_seed=texture_seed)
    rows=[]
    for mode in ['fixed','private','shared','forecast_both','forecast_one']:
        r=run(c,mode,W)
        if mode=='fixed':base=r
        f=base['first'];hit=f>=0;actual=r['first']>=0
        rows.append(dict(**c,mode=mode,target=r['target'],A=r['kg'][0],B=r['kg'][1],miss=int((r['target']-r['kg']>TOL).any()),cutsA=r['cuts'][0],cutsB=r['cuts'][1],ref=hit.sum(),cross=actual.sum(),avoided=(hit&~actual).sum(),new=(~hit&actual).sum(),timely=(hit&(r['t']<f)).sum(),false=((~hit)&np.isfinite(r['t'])).sum(),oracle_timely=(hit&(r['oracle']<f)).sum(),oracle_false=((~hit)&np.isfinite(r['oracle'])).sum(),post_cross=(r['first']>180).sum(),early=r['early'],late=r['late'],post=r['post'],latekg=r['latekg'],worst=r['margin'].min(),alarm=r['t']))
    pd.DataFrame(rows).to_csv(path,index=False)
    print(path)
