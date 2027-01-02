"""From parallel/ with full/{C,D} extracted. Exploratory replay, no field parameters."""
from pathlib import Path
from itertools import combinations
import numpy as np,pandas as pd
from scipy.ndimage import map_coordinates
out=Path('wrap')
stress=pd.read_csv('full/D/stress.csv')
lim=stress[stress.initially_stable].filter(like='critical').values
xyz=pd.read_csv('full/D/fault_xyz_ft.csv').values
assert lim.shape==(19,4)
def first(mask):
    return np.where(mask.any(1),mask.argmax(1)+1,999)
def sample(p,pts):
    return np.stack([map_coordinates(a,(pts/[10,10,1]-.5)[:,::-1].T,order=1,mode='nearest') for a in p])
rows=[];place=[];signals=[];probs=[];detect=[]
def metrics(w,e):
    return dict(npos=int((e<999).sum()*64),nneg=int((e==999).sum()*64),timely=int(((w<e)&(e<999)).sum()),false=int(((w<999)&(e==999)).sum()),late=int(((w>=e)&(e<999)).sum()))
for batch in ['D','C']:
    stages=pd.read_csv('full/'+batch+'/stages.csv')
    reference=pd.read_csv('full/'+batch+'/fault_screen.csv')
    for (rock,mode),s in stages.groupby(['rock','mode']):
        if batch=='C' and rock not in ['upper_ness_6','intermediate_11']:continue
        s=s.sort_values('day');T=len(s)
        base=dict(batch=batch,rock=rock,mode=mode)
        a=np.load(f'full/{batch}/{batch}_stage_{rock}_{mode}.npz')
        p=a['pressure'];gas=a['gas']
        w=s.iloc[0]
        wells=np.array([[w.Ax,w.Ay,36],[w.Bx,w.By,39]])
        pts=np.vstack([wells,xyz,[[120,60,30],[120,180,30],[360,60,30],[360,180,30]]])
        true=sample(p,pts)
        np.testing.assert_allclose(true[:,:6],s[['pA','pB','fault0','fault1','fault2','fault3']],atol=2e-6)
        faults=s[['fault0','fault1','fault2','fault3']].values
        event=first((faults[None]>=lim[:,None,:]).any(2))
        saved=reference[(reference.rock==rock)&(reference['mode']==mode)].sort_values('stress').first_cross_day.values
        np.testing.assert_array_equal(np.where(event<999,event*30,-1),saved)
        rng=np.random.default_rng(312)
        eps=rng.normal(0,.04,(64,T,10));ok=rng.random(eps.shape)>=.05
        # Idealized physical observables, diagnostic only. No conversion to instrument units.
        fiber=p[:,:,11,24]
        for t in range(T):
            signals.append(dict(**base,day=30*(t+1),peak=p[t].max(),line_peak_MPa=fiber[t].max(),line_span_MPa=np.ptp(fiber[t]),line_monthly_change_MPa=np.abs(fiber[t]-(fiber[t-1] if t else 0)).max(),max_column_mean_MPa=p[t].mean(0).max(),plume_columns=int((gas[t]>=.01).any(0).sum()),max_gas_column_ft=gas[t].sum(0).max(),fault_sg=sample(gas[t:t+1],xyz).max(),well_sg=sample(gas[t:t+1],wells).max(),crossed=int((event<=t+1).sum())))
        # Conditional detection sensitivity if every crossing emitted one observable event.
        for efficiency in [.5,.75,1]:
            detect.append(dict(**base,conditional_detection=efficiency,crossings=int((event<999).sum()),expected_detected=efficiency*(event<999).sum(),early=0))
        for fail in ['normal','outage','drift_up','drift_down','delay','sparse','combined']:
            obs=true+eps;present=ok.copy()
            if fail in ('outage','combined'):present[:,2:4]=False
            if fail=='sparse':present[:,::2]=False
            if fail in ('drift_up','drift_down','combined'):obs=obs+(.04 if fail=='drift_up' else -.04)*np.linspace(0,1,T)[None,:,None]
            if fail in ('delay','combined'):
                obs=np.roll(obs,1,axis=1);present=np.roll(present,1,axis=1);present[:,0]=False
            v=np.where(present,obs,-np.inf)
            def record(label,mask):
                alarm=first(mask)
                if alarm.ndim==1:alarm=alarm[:,None]
                rows.append(dict(**base,failure=fail,rule=label,**metrics(alarm,event)))
            record('fixed6',(v[:,:,:6]>=.08).any(2))
            g=v[:,:,2:6]
            delta=np.diff(obs[:,:,2:6],axis=1,prepend=obs[:,:1,2:6])
            valid=present[:,:,2:6]&np.roll(present[:,:,2:6],1,axis=1)
            proj=g+np.where(valid,delta.clip(0),0)
            record('slope_only',((delta>=.04)&valid).any(2))
            for name,arr,margin in [('matched',g,.08),('forecast',proj,.04),('no_buffer',g,0)]:
                hit=(arr[:,:,None,:]>=lim-margin).any(3)
                record(name,hit)
                if name=='matched':
                    record('persistence',hit&np.concatenate([np.zeros_like(hit[:,:1]),hit[:,:-1]],axis=1))
                    # Mixture of correct model and uniform alternative stable stresses.
                    for trust in [0,.25,.5,.75,1]:
                        pr=trust*hit+(1-trust)*(hit.sum(2,keepdims=True)-hit)/18
                        probs.append(dict(**base,failure=fail,trust=trust,**metrics(first(pr>=.5),event),brier=float(((pr.max(1)-(event<999))**2).mean())))
            if fail=='normal':
                for i,j in combinations(range(10),2):
                    pair=pts[[i,j]]
                    near=np.linalg.norm(xyz[:,None,:]-pair[None,:,:],axis=2).argmin(1)
                    sensed=v[:,:,[i,j]][:,:,near]
                    a1=first((sensed[:,:,None,:]>=lim-.08).any(3))
                    place.append(dict(**base,i=i,j=j,**metrics(a1,event)))
        # Stress-index mismatch with common noise. These weights describe hypothetical prior accuracy.
        normal=np.where(ok,true+eps,-np.inf)[:,:,2:6]
        alarms=first((normal[:,:,None,:]>=lim-.08).any(3))
        for trust in [0,.25,.5,.75,1]:
            weights=np.eye(19)*trust+(1-np.eye(19))*(1-trust)/18
            actual=event[:,None]
            m=alarms[:,None,:]
            rows.append(dict(**base,failure='stress_mix',rule=f'correct_{trust}',npos=int((event<999).sum()*64),nneg=int((event==999).sum()*64),timely=float((((m<actual)&(actual<999))*weights).sum()),false=float((((m<999)&(actual==999))*weights).sum()),late=float((((m>=actual)&(actual<999))*weights).sum())))
def summary(df,by):
    a=df.groupby(by)[['npos','nneg','timely','false']].sum().reset_index()
    a['sensitivity']=a.timely/a.npos;a['false_rate']=a['false']/a.nneg;a['score']=a.sensitivity-a.false_rate
    return a
for name,arr in [('alarms',rows),('pairs',place),('instruments',signals),('prior',probs),('event_detection',detect)]:
    pd.DataFrame(arr).to_csv(out/(name+'.csv'),index=False)
u=summary(pd.DataFrame(rows),['batch','failure','rule']);u.to_csv(out/'alarms_summary.csv',index=False)
pd1=pd.DataFrame(place);d=pd1[pd1.batch=='D']
results=[]
for k in list(d.rock.unique())+['external']:
    learn=d[d.rock!=k];test=d[d.rock==k] if k!='external' else pd1[pd1.batch=='C']
    rank=summary(learn,['i','j']).sort_values(['score','sensitivity','i','j'],ascending=[False,False,True,True])
    top=rank.iloc[0]
    for method,i,j in [('optimized',int(top.i),int(top.j)),('wells',0,1),('fault_pair',2,4)]:
        z=test[(test.i==i)&(test.j==j)]
        results.append(summary(z,['i','j']).assign(fold=k,method=method))
v=pd.concat(results);v.to_csv(out/'placement_folds.csv',index=False)
summary(v.assign(external=v.fold=='external'),['external','method']).to_csv(out/'placement_summary.csv',index=False)
a=pd.DataFrame(probs);b=summary(a,['batch','failure','trust']);b['brier']=a.groupby(['batch','failure','trust']).brier.mean().values;b.to_csv(out/'prior_summary.csv',index=False)
print(u.query('batch=="D" and failure in ["normal","stress_mix"]').round(4).to_string(index=False))
