import numpy as np,json,zipfile,os
from pathlib import Path
from plume_12ft_run import geology,load_spe10_components
spe=load_spe10_components('input')
data={}
for p in sorted(Path('dry').glob('*.csv')):
 name=p.stem;k,r=name.rsplit('_',1)
 a,_=geology(k,int(r),spe)
 v=np.load('dry/'+name+'_vertical.npz')
 data[name]=np.concatenate([v['gas'],v['pressure'],np.stack([f.repeat(2,0) for f in a])]).astype('f')
 data[name+'_fine']=np.load('dry/'+name+'_48.npz')['gas'].astype('f')
np.savez_compressed('plume_pairs.npz',**data)
with zipfile.ZipFile('Plume_GPU_input.zip','w') as z:z.write('plume_pairs.npz')
body="""import os,torch,numpy as np,pandas as pd,zipfile,io
from torch import nn
from pathlib import Path
smoke=os.environ.get('LOCAL_SMOKE')=='1'
dev='cpu' if smoke else 'cuda'
if not smoke: assert torch.cuda.is_available(),'Enable T4 GPU'
root=Path('.') if smoke else Path('/kaggle/input')
files=list(root.rglob('plume_pairs.npz'))
if files: raw=files[0]
else:
    candidates=[p for p in root.rglob('*.zip') if zipfile.is_zipfile(p) and 'plume_pairs.npz' in zipfile.ZipFile(p).namelist()]
    assert candidates,'Attach Plume_GPU_input.zip or extracted plume_pairs.npz'
    raw=io.BytesIO(zipfile.ZipFile(candidates[0]).read('plume_pairs.npz'))
d=np.load(raw)
folds=[['tarbert_3','upper_ness_2','challenging_3'],['friendly_3','upper_ness_3','upper_ness_4'],['intermediate_3','upper_ness_5','upper_ness_6']]
samples={}
for name in sum(folds,[]):
    a=torch.tensor(d[name],device=dev)
    g=a[:8,None]
    static=torch.cat([a[16:19].clamp_min(1e-6).log10()/6,a[19:20]])
    x=torch.cat([torch.log1p(100*g),a[8:16,None],static[None].expand(8,-1,-1,-1,-1)],1)
    y=torch.tensor(d[name+'_fine'],device=dev)
    samples[name]=x,g,y
print(dev,len(samples),'geologies')
def predict(net,x,g):
    logits=net(x)
    parts=logits.softmax(1)*4*g
    return parts.reshape(-1,2,2,48,24,24).permute(0,3,4,1,5,2).reshape(-1,48,48,48)
def overlap(a,b):
    union=((a>=.01)|(b>=.01)).sum().item()
    return ((a>=.01)&(b>=.01)).sum().item()/union if union else np.nan
result=[]
for seed in ([0] if smoke else [0,1,2]):
 for fold,test in enumerate(folds):
    torch.manual_seed(seed)
    train=[n for n in samples if n not in test]
    x,g,y=[torch.cat([samples[n][j] for n in train]) for j in range(3)]
    model=nn.Sequential(nn.Conv3d(6,16,3,padding=1),nn.SiLU(),nn.Conv3d(16,16,3,padding=1),nn.SiLU(),nn.Conv3d(16,4,1)).to(dev)
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    for epoch in range(1 if smoke else 30):
        for idx in torch.randperm(len(x),device=dev).split(4):
            pred=predict(model,x[idx],g[idx])
            loss=(torch.log1p(pred*100)-torch.log1p(y[idx]*100)).square().mean()
            assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();opt.step()
            if smoke:break
    with torch.no_grad():
        for name in test:
            X,G,Y=samples[name]
            P=predict(model,X,G)
            B=G[:,0].repeat_interleave(2,2).repeat_interleave(2,3)
            assert torch.allclose(P.reshape(8,48,24,2,24,2).mean((3,5)),G[:,0],atol=1e-6)
            for j in range(8):
                result.append(dict(seed=seed,fold=fold,rock=name,day=30*(j+1),baseline=overlap(B[j],Y[j]),corrected=overlap(P[j],Y[j]),base_rmse=(B[j]-Y[j]).square().mean().sqrt().item(),rmse=(P[j]-Y[j]).square().mean().sqrt().item(),peak=P[j].max().item(),above_one=int((P[j]>1).sum())))
    print(seed,fold,len(result),flush=True)
    if smoke:break
    pd.DataFrame(result).to_csv('plume_gpu.csv',index=False)
print(pd.DataFrame(result).groupby('rock')[['baseline','corrected','base_rmse','rmse']].mean())
if not smoke:
    assert len(result)==216
    with zipfile.ZipFile('Plume_GPU_results.zip','w') as z:z.write('plume_gpu.csv')
"""
nb=dict(nbformat=4,nbformat_minor=4,metadata={'kernelspec':dict(name='python3',display_name='Python 3',language='python')},cells=[dict(cell_type='markdown',metadata={},source=['# Fine plume reconstruction\nAttach Plume_GPU_input.zip. Use one T4. Three geology folds and three seeds. Experimental hyperparameters. Each 24 × 24 × 48 simulated cell is split into four children with the same mean saturation. Inspect peak values and bounds. This is an offline diagnostic with simulated coarse input, not an independent simulator or forward surrogate.']),dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=body.splitlines(True))])
Path('CO2_Plume_GPU.ipynb').write_text(json.dumps(nb))
os.environ['LOCAL_SMOKE']='1'
exec(body)
