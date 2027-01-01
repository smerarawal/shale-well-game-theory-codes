from pathlib import Path
exec(Path('manage.py').read_text().split('sink=0.')[0].replace("Path('manage')","Path('information')"))
W=np.load('feedback/near_wells.npy')
net='near_wells'
for earth,layout,quota in product(('barrier','channel'),LAYOUTS,(.05,.125)):
    path=root/f'{earth}_{layout}_{quota}.csv'
    if path.exists():continue
    texture_seed=214
    rows=[]
    noise,present=observations(820,2,1,False)
    groups=[('unknown',np.arange(19))]+[('friction',np.where(MU[STRESS_IDS]==v)[0]) for v in np.unique(MU[STRESS_IDS])]+[('known',np.array([i])) for i in range(19)]
    for label,indices in [('steady',np.arange(19))]+groups:
        trace=[(0.,0.,0.,0.,0.)];p=np.zeros(6);last=np.zeros(2);sink=0.;lit=-1;volume=0.
        advance=section_factory(layout,net,earth)
        for d in DAYS:
            if d:
                p,sub=advance(q,d-1);trace.extend([v[:5] for v in sub])
            if d>=DEADLINE:q=np.zeros(2);sink=0.;continue
            valid=present[d];last[valid]=(p[4:]+noise[d])[valid]
            # Extrapolate observed buildup to deadline using the elapsed-time average slope.
            if label!='steady' and d>0 and valid.any() and lit<0:
                pred=np.r_[1.,last]@W
                if ((pred*DEADLINE/(d+1))>=margins[indices]).any():lit=d
            sink=float(lit>=0)
            q=np.full(2,quota*MAX_RATE)
            volume+=sink*q.sum()*DAY/CO2XZConfig().rho_co2_kg_m3
        a=np.array(trace);f=first_crossing(a[:,0],a[:,1:])[0][STRESS_IDS]
        if label=='steady':base=f.copy()
        for j in indices:
            rows.append(dict(earth=earth,layout=layout,quota=quota,info=label,stress=STRESS_IDS[j],alarm=lit,brine=volume,baseline=int(base[j]>=0),cross=int(f[j]>=0),unneeded=int(lit>=0 and base[j]<0),late=int(base[j]>=0 and (lit<0 or lit>=base[j]))))
    pd.DataFrame(rows).to_csv(path,index=False);print(path)
