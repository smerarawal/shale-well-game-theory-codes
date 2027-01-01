exec(open('alarm_off.py').read().split('dev=[policy_trace')[0])
# Learn gauge to next scheduled reading fault-pressure map on development trajectories.
def sample(b):
    obs=b['obs'];t=b['trace'][:,0]
    X=pd.DataFrame(obs).ffill().fillna(0.).values
    use=np.flatnonzero(np.isfinite(obs).any(axis=1)&(DAYS<DEADLINE))
    Y=np.array([b['trace'][(t>=d)&(t<=d+b['case']['interval']),1:5].max(axis=0) for d in use])
    return use,np.column_stack([np.ones(len(use)),X[use]]),Y
profiles=[]
import inspect
factory=''.join(c[5]['source']).replace('CO2XZConfig(dx_ft','CO2XZConfig(dissolution_rate_s_inv=0.,dx_ft').replace('texture = gaussian_filter','if geology_name in ("barrier","channel"): rng=np.random.default_rng(texture_seed)\n        texture = gaussian_filter')
exec(factory)
def fresh():
    global texture_seed
    for seed in range(4):
        texture_seed=206+seed
        for case in context('test'):
            yield dict(case,seed=812+seed,texture=texture_seed)

for network in ['near_wells','backup']:
 dev=[sample(policy_trace(c,old,'fixed')) for c in context('dev') if c['network']==network]
 W=np.linalg.lstsq(np.vstack([x for d,x,y in dev]),np.vstack([y for d,x,y in dev]),rcond=None)[0]
 for case in fresh():
    if case['network']!=network:continue
    b=policy_trace(case,old,'fixed')
    d,X,Y=sample(b)
    margins=MARGIN0[STRESS_IDS]/MU[STRESS_IDS,None]
    alarms=(X@W>=margins[:,None,:]).any(axis=2)
    for name,a in [('original',np.broadcast_to((b['obs'][d]>=old['level']).any(axis=1),alarms.shape)),('known_stress',alarms),('any_stress',np.broadcast_to(alarms.any(axis=0),alarms.shape)),('median_margin',np.broadcast_to((X@W>=np.median(margins,axis=0)).any(axis=1),alarms.shape))]:
        times=np.where(a,d,np.inf).min(axis=1)
        f=b['first']
        profiles.append(dict(**case,rule=name,timely=((f>=0)&(times<f)).sum(),false=((f<0)&np.isfinite(times)).sum(),cross=(f>=0).sum(),noncross=(f<0).sum()))
p=pd.DataFrame(profiles)
p.to_csv('fresh.csv',index=False)
print(p.groupby('rule')[['timely','false','cross','noncross']].sum())
