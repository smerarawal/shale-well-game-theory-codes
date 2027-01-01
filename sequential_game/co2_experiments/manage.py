from pathlib import Path
import sys
s=Path('feedback.py').read_text().split("for net in NET:")[0].replace("root=Path('feedback')","root=Path('manage')")
s=s.replace('local_unused','').replace(" exec(src)",''' if i==3:
    assert src.count('qgas[z, x] += rate')==1
    src=src.replace('qgas[z, x] += rate','qgas[z, x] += rate\\\\n        qwell[-1,nx_sink] -= self.sink * qgas.sum()'.replace('nx_sink','shape[1]//2'))
 if i==5:
    src=src.replace("state,diag,trace = solver.advance","solver.sink=sink; pstart=state['p_pa'].copy()\\n        state,diag,trace = solver.advance").replace('return sample(state),',"""if sink:
            assert all(field['sg_mobile'][-1,nx//2]<1e-10 for field in trace)
        stored=np.sum((state['p_pa']-pstart)*phi)*solver.cell_volume*cfg.total_compressibility_pa_inv
        assert abs(stored-(1-sink)*sum(rates)*DAY/cfg.rho_co2_kg_m3)<1e-6
        return sample(state),""")
 exec(src)''')
exec(s)
sink=0.
for seed in range(2):
 texture_seed=212+seed
 for earth,layout,quota in product(('barrier','channel'),LAYOUTS,(.05,.125)):
    case=dict(earth=earth,layout=layout,quota=quota,seed=818+seed,texture=texture_seed)
    path=root/f'{earth}_{layout}_{quota}_{seed}.csv'
    if path.exists():continue
    rows=[]
    for rule in ('steady','half','three_quarters','extract25','extract50','extract100','private','shared','public','perfect','shared_extract'):
        sink={'extract25':.25,'extract50':.5,'extract100':1.,'shared_extract':.5}.get(rule,0.)
        net='near_wells'
        advance=section_factory(layout,net,earth)
        gauges,owners,_=NET[net]
        noise,present=observations(818+seed,len(gauges),1,False)
        held=np.zeros(2);mass=np.zeros(2);traces=[(0.,0.,0.,0.,0.)]
        p=np.zeros(6);obs=np.zeros(2);alarms=[]
        W=np.load('feedback/near_wells.npy')
        for d in DAYS:
            if d:
                p,sub=advance(q,d-1);traces.extend([v[:5] for v in sub])
            q=np.zeros(2)
            if d>=180:continue
            valid=present[d];obs[valid]=(p[4:]+noise[d])[valid]
            flags=valid&(obs>=old['level'])
            if rule in ('shared','shared_extract'):flags[:]=flags.any()
            if rule=='public':flags[:]=valid.any() and ((np.r_[1.,obs]@W)>=margins).any()
            if rule=='perfect':flags[:]=(p[:4]>=margins).any()
            if rule not in ('private','shared','shared_extract','public','perfect'):flags[:]=False
            if flags.any():alarms.append(d)
            held[flags]=d+old['hold']
            q=MAX_RATE*quota*np.where(d<held,old['cut'],1.)*{'half':.5,'three_quarters':.75}.get(rule,1.)
            mass+=q*DAY
        a=np.array(traces);f,m=first_crossing(a[:,0],a[:,1:]);f=f[STRESS_IDS]
        if rule=='steady':base=f.copy()
        for j,idx in enumerate(STRESS_IDS):
            rows.append(dict(**case,rule=rule,stress=idx,kgA=mass[0],kgB=mass[1],brine_m3=sink*mass.sum()/CO2XZConfig().rho_co2_kg_m3,cross=int(f[j]>=0),avoided=int(f[j]<0<=base[j]),new=int(base[j]<0<=f[j]),day=f[j],minimum=m[idx],maxpressure=a[:,1:].max(),first_alarm=min(alarms,default=-1)))
    pd.DataFrame(rows).to_csv(path,index=False);print(path)
