from rectangular_engine import simulate
from plume_12ft_run import PAIR,CASES,accelerated,geology,load_spe10_components,DIFFUSIVITY,Path,np,json
import pandas as pd
root=Path('off');root.mkdir(exist_ok=True)
spe=load_spe10_components('input')
for kind,r in [CASES[4],CASES[5],*CASES[:4],*CASES[6:]]:
 parent,_=geology(kind,r,spe)
 masks={};rows=[]
 for grid,factors in [('24',(1,1,1)),('vertical',(2,1,1)),('48',(2,2,2))]:
    path=root/f'{kind}_{r}_{grid}.npz'
    def expand(a,f):
        for i,n in enumerate(f):a=a.repeat(n,axis=i)
        return a
    if not path.exists():
        gas=[]
        def capture(stage,state,p):gas.append(state['sg_mobile']+state['sg_trapped'])
        with accelerated():
            data=simulate([expand(a,factors) for a in parent],PAIR,width=1.,kinetics=0.,diffusivity=DIFFUSIVITY,completion_spacing=12.,consistent_phase_fluxes=True,land_scanning=True,snapshot=capture)
        assert all(x['dissolved_kg']==0 for x in data)
        np.savez_compressed(path,gas=gas,records=json.dumps(data))
    a=np.load(path)
    masks[grid]=[expand(v>=.01,[2//i for i in factors]) for v in a['gas']]
    rows.extend(dict(grid=grid,**x) for x in json.loads(str(a['records'])))
    print(path)
 for x in rows:
    i=x['stage']-1
    u,v=masks[x['grid']][i],masks['48'][i]
    x['iou']=np.sum(u&v)/np.sum(u|v) if np.any(u|v) else np.nan
 pd.DataFrame(rows).to_csv(root/f'{kind}_{r}.csv',index=False)
