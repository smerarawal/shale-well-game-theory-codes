"""Run from parallel/ using the existing E source, inputs and E_results."""
from pathlib import Path
import sys,os,json
os.environ['CO2_LOCAL_CHECK']='1'
worker=int(sys.argv[1])
src='\n'.join(''.join(c['source']) for c in json.loads(Path('CO2_E.ipynb').read_text())['cells'] if c['cell_type']=='code').split('def predictions():')[0]
exec(src.replace('NAME="E"',f'NAME="match{worker}"'))
games=pd.read_csv('output/E/game.csv').set_index(['rock','i','j'])
stages=pd.read_csv('output/E/stages.csv')
def run(k,i,j):
    target=games.loc[(k,i+1,j+1)]
    quota=target.A+target.B
    priv=stages.query('rock==@k and i==@i and j==@j and profile==-1').sort_values('day')
    assert len(priv)==8 and priv.A.sum()+priv.B.sum()>=quota-1e-5
    path=Path('wrap')/f'pair_{k}_{i}_{j}.csv'
    if path.exists():return
    if abs(priv.A.sum()+priv.B.sum()-quota)<1e-5:
        priv.to_csv(path,index=False);return
    field=f['rock_'+k].astype(float)
    sites=np.array([f['wells'][i//2,0,0,:2],f['wells'][j//2,1,0,:2]])
    state=initial_state(shape);state['p_pa']=ref.copy()
    total=0.;rows=[]
    for t,row in enumerate(priv.itertuples()):
        req=f['rates'][0,t].copy()
        req[[row.cutA,row.cutB]]*=.5
        if req.sum()>0:req*=min(1,max(0.,quota-total)/(rho*month*req.sum()))
        if quota-total<1e-7:req[:]=0
        ctrl,ids=controller(field,sites,req,'simultaneous')
        state,_,_=solver.advance(*field,state,[],month,control=ctrl)
        q=np.zeros(2)
        if ctrl is not None:
            q[ids]=ctrl.groups@ctrl.volumes*rho
            assert (ctrl.max_bhp<=ctrl.caps+1e-4).all()
        total+=q.sum()
        p=(state['p_pa']-ref)/1e6
        assert np.isfinite(p).all() and not state['sg_trapped'].any() and not state['c_dissolved_kg_m3'].any()
        assert abs(solver.component_masses(state,field[-1])['total_co2_kg']-total)<1e-5
        rows.append(dict(rock=k,i=i,j=j,day=row.day,A=q[0],B=q[1],peak=p.max(),**{f'f{h}':v for h,v in enumerate(sample(p[None],patch)[0])}))
    pd.DataFrame(rows).to_csv(path,index=False)
    print(path,total-quota,flush=True)
with threadpool_limits(1):
    for k,i,j in list(product(sorted(games.index.get_level_values(0).unique()),[0,2],[0,2]))[worker::4]:run(k,i,j)
