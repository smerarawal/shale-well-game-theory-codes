from pathlib import Path
import hashlib, io, json, zipfile
import numpy as np
import pandas as pd
import phase4_engine as engine
from plume_12ft_run import PAIR, CASES, accelerated, geology, load_spe10_components, DIFFUSIVITY
out=Path(__file__).resolve().parent
source=Path(engine.__file__).read_text()
for old,new in [('n = rock[0].shape[0]','nz, ny, nx = rock[0].shape'),('LENGTH[0]/n','LENGTH[0]/nx'),('LENGTH[1]/n','LENGTH[1]/ny'),('LENGTH[2]/n','LENGTH[2]/nz'),('((n,)*3,cfg)','((nz,ny,nx),cfg)')]:
    assert source.count(old)==1
    source=source.replace(old,new)
(out/'rectangular_engine.py').write_text(source)
from rectangular_engine import simulate
spe=load_spe10_components(str(out/'input'))
archive=zipfile.ZipFile(out/'input/co2_12ft_plume_results.zip')
records=pd.read_csv(out/'controlled.csv').to_dict('records') if (out/'controlled.csv').exists() else []
for kind,rep in [CASES[4]]+[case for case in CASES if case!=CASES[4]]:
    if sum(r['cohort']==kind and r['rep']==rep for r in records)==8: continue
    records=[r for r in records if (r['cohort'],r['rep'])!=(kind,rep)]
    parent,_=geology(kind,rep,spe)
    key=f'co2_12ft_plume/{kind}-{rep}-48-daily'
    meta=json.loads(archive.read(key+'.json'))
    if hashlib.sha256(b''.join(a.tobytes() for a in parent)).hexdigest()!=meta['design']['parent_id']:
        print('Excluded due to rock hash mismatch',kind,rep)
        continue
    ref=np.load(io.BytesIO(archive.read(key+'.npz')))
    rock=[a.repeat(2,axis=0) for a in parent]
    masks={}
    def capture(stage,state,p):
        if stage in [1,3,6,7,8]:
            a=(state['sg_mobile']+state['sg_trapped']>=.01).repeat(2,axis=1).repeat(2,axis=2)
            b=ref[f'{stage}_sg_mobile']+ref[f'{stage}_sg_trapped']>=.01
            masks[stage]=np.sum(a&b)/np.sum(a|b) if np.any(a|b) else np.nan
    with accelerated():
        rows=simulate(rock,PAIR,width=1.,snapshot=capture,diffusivity=DIFFUSIVITY,completion_spacing=12.,consistent_phase_fluxes=True,land_scanning=True)
    for r,f in zip(rows,meta['stages'],strict=True):
        records.append(dict(cohort=kind,rep=rep,iou=masks.get(r['stage']),**r,**{'ref_'+k:f[k] for k in ['peak_MPa','mass_kg','B_kg','A_kg','B_curtailed_days','trapped_kg','dissolved_kg']}))
    pd.DataFrame(records).to_csv(out/'controlled.csv',index=False)
    print(kind,rep,masks,rows[5]['mass_kg'])
