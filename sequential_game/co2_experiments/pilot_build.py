import json,os,zipfile
from pathlib import Path
import numpy as np
from plume_12ft_run import load_spe10_components,geology
spe=load_spe10_components('input')
data={}
for f in sorted(Path('axes').glob('*_x.npz')):
 name=f.stem[:-2];k,r=name.rsplit('_',1)
 a=np.load(f)
 data[name]=np.stack([v.repeat(2,0).repeat(2,2) for v in geology(k,int(r),spe)[0]]).astype('f')
 data[name+'_output']=np.concatenate([a['gas'],a['pressure']]).astype('f')
assert len(data)==18
np.savez_compressed('pilot_fields.npz',**data)
with zipfile.ZipFile('Pilot_GPU_input.zip','w') as z:z.write('pilot_fields.npz')
src="""import torch,io,zipfile,os,numpy as np,pandas as pd
from pathlib import Path
from torch import nn
smoke=os.getenv('LOCAL_SMOKE')=='1'
device='cpu' if smoke else 'cuda'
if not smoke:assert torch.cuda.is_available(),'Select a GPU accelerator'
base=Path('.') if smoke else Path('/kaggle/input')
paths=list(base.rglob('pilot_fields.npz'))
if paths:source=paths[0]
else:
    files=[p for p in base.rglob('*.zip') if zipfile.is_zipfile(p) and 'pilot_fields.npz' in zipfile.ZipFile(p).namelist()]
    assert files,'Attach Pilot_GPU_input.zip or extracted pilot_fields.npz'
    source=io.BytesIO(zipfile.ZipFile(files[0]).read('pilot_fields.npz'))
d=np.load(source)
folds=[['upper_ness_2','challenging_3','tarbert_3'],['upper_ness_3','upper_ness_4','friendly_3'],['upper_ness_5','upper_ness_6','intermediate_3']]
names=sum(folds,[])
X=torch.tensor(np.stack([d[n] for n in names]),device=device)
Y=torch.tensor(np.stack([d[n+'_output'] for n in names]),device=device)
assert X.shape==(9,4,48,24,48) and Y.shape==(9,16,48,24,48)
X[:,:3]=X[:,:3].log10()
coords=torch.stack(torch.meshgrid(*[torch.linspace(-1,1,l,device=device) for l in X.shape[2:]],indexing='ij'))
assert torch.isfinite(X).all() and torch.isfinite(Y).all()
print(device,names)
def score(p,y):
 a,b=p>=.01,y>=.01
 return ((a&b).sum()/(a|b).sum()).item() if (a|b).any() else np.nan
records=[]
for seed in ([0] if smoke else [0,1,2]):
 for fold,held in enumerate(folds):
    torch.manual_seed(seed)
    train=[i for i,n in enumerate(names) if n not in held]
    test=[i for i,n in enumerate(names) if n in held]
    avg=Y[train].mean(0)
    tx=X[train]
    axes=(0,2,3,4)
    z=(X-tx.mean(axes,keepdim=True))/tx.std(axes,keepdim=True).clamp_min(1e-6)
    z=torch.cat([z,coords[None].expand(9,-1,-1,-1,-1)],1)
    # A learned residual on the training-only mean trajectory.
    scale=(Y[train]-avg).square().mean(axes,keepdim=True).sqrt().clamp_min(1e-6)
    net=nn.Sequential(nn.Conv3d(7,16,3,padding=1),nn.SiLU(),nn.Conv3d(16,16,3,padding=2,dilation=2),nn.SiLU(),nn.Conv3d(16,16,3,padding=1)).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    for epoch in range(1 if smoke else 60):
        for ix in torch.randperm(6).split(2):
            ids=[train[i] for i in ix.tolist()]
            loss=(net(z[ids])-(Y[ids]-avg)/scale).square().mean()
            assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();opt.step()
            if smoke:break
    with torch.no_grad():
        raw=avg+net(z[test])*scale
        assert torch.isfinite(raw).all()
        for j,i in enumerate(test):
            for stage in range(8):
                for label,v in [('mean',avg),('cnn',raw[j])]:
                    g=v[stage];p=v[stage+8];actual=Y[i,stage]
                    est=g.clamp(0,1)
                    records.append(dict(seed=seed,fold=fold,rock=names[i],day=30*(stage+1),method=label,pressure_rmse_mpa=(p-Y[i,stage+8]).square().mean().sqrt().item(),peak_error_mpa=(p.max()-Y[i,stage+8].max()).item(),gas_rmse=(est-actual).square().mean().sqrt().item(),raw_bounds_violations=((g<0)|(g>1)).sum().item(),iou=score(est,actual),true_plume_cells=(actual>=.01).sum().item(),predicted_plume_cells=(est>=.01).sum().item()))
    print(seed,fold,len(records),flush=True)
    if smoke:break
    pd.DataFrame(records).to_csv('pilot_predictions.csv',index=False)
df=pd.DataFrame(records)
print(df.groupby('method')[['pressure_rmse_mpa','gas_rmse','iou']].mean())
if not smoke:
    assert len(df)==432
    df.groupby(['rock','method'])[['pressure_rmse_mpa','gas_rmse','iou']].mean().to_csv('pilot_summary.csv')
    with zipfile.ZipFile('Pilot_GPU_results.zip','w') as z:
        for f in ['pilot_predictions.csv','pilot_summary.csv']:z.write(f)
"""
nb=json.load(open('CO2_Plume_GPU.ipynb'))
nb['cells'][0]['source']=['# Fixed-schedule 3D prediction pilot\nAttach Pilot_GPU_input.zip. Run on one T4. The nine simulated geologies use the same well design and requested schedule. Three folds hold out three whole rocks each. Three seeds compare a CNN with the mean trajectory of the six training rocks. No simulated test field enters the inputs. This is exploratory, with no action generalisation or safety claim. Gas scoring clips to [0,1] and records raw violations. Empty pairs have undefined overlap.']
nb['cells'][1]['source']=src.splitlines(True)
Path('CO2_3D_Pilot_GPU.ipynb').write_text(json.dumps(nb,indent=1))
os.environ['LOCAL_SMOKE']='1'
exec(src)
