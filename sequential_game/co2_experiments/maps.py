from pathlib import Path
import numpy as np,pandas as pd,matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
from plume_12ft_run import load_spe10_components,geology,CASES
from co2_3d_study import KEYS
import hashlib
spe=load_spe10_components('input')
rocks={}
for name in ['homogeneous','layered','channelized']:
 f=np.load(name+'.npz');rocks[name]=([f[k] for k in KEYS],'Synthetic pilot • seed '+str(241001+len(rocks)))
for n,r in CASES:
 a,meta=geology(n,r,spe)
 rocks[n+' '+str(r)]=(a,('SPE10 • zero-based start (z, y, x) = '+str(meta['start_zyx'])) if 'start_zyx' in meta else 'Exploratory synthetic • seed '+str(meta['seed']))
norm=LogNorm(10.**np.floor(np.log10(min([a.min() for a in list(spe.values())[:3]]+[k.min() for a,_ in rocks.values() for k in a[:3]]))),10.**np.ceil(np.log10(max([a.max() for a in list(spe.values())[:3]]+[k.max() for a,_ in rocks.values() for k in a[:3]]))))
print(norm.vmin,norm.vmax)
plt.rcParams.update({'font.size':9})
pdf=PdfPages('Geology.pdf')
def save(fig,n):
 pdf.savefig(fig,dpi=175);fig.savefig(n+'.png',dpi=130);plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(12,8),layout='constrained')
for ax,z,label in zip(axs,[23,66,None],['Tarbert • layer 24','Upper Ness • layer 67','Vertical section • x = 610 ft']):
 plan=z!=None
 v=spe['kx_mD'][z] if plan else spe['kx_mD'][:,:,30].T
 im=ax.imshow(v,norm=norm,cmap='viridis',origin='lower',extent=(0,1200 if plan else 170,0,2200),aspect='equal' if plan else 'auto',interpolation='nearest')
 ax.set(title=label,xlabel='x (ft)' if plan else 'Depth below top (ft)',ylabel='y (ft)')
 for name,r in CASES[:6]:
    t=name=='tarbert'
    if plan and (z==23)!=t:continue
    x=360 if plan else (10 if t else 96);y=40+320*r
    ax.add_patch(Rectangle((x,y),480 if plan else 48,240,fc='none',ec='white',lw=1.5))
    ax.text(x+5,y+25,('T' if t else 'U')+str(r),color='white',bbox=dict(fc='black',alpha=.72,pad=1))
 if not plan:ax.axvline(70,color='white',ls='--')
fig.colorbar(im,ax=axs,label='Kx (mD) • logarithmic')
fig.suptitle('SPE10 Model 2   |   Simulation windows on the full permeability field\nLocal coordinates • white boxes show model cuts • depth axis expanded in right panel')
save(fig,'Locator')
stats=[]
for name,(a,meta) in rocks.items():
 nz,ny,nx=a[0].shape;pilot=nx==16
 X,Y,Z=(320,320,24) if pilot else (480,240,48)
 j,l=(ny//2,ny//4) if pilot else (11,13)
 h=5 if pilot else 18
 fig,axs=plt.subplots(3,3,figsize=(13,9),layout='constrained')
 for i,k in enumerate(a[:3]):
    assert np.isfinite(k).all() and k.min()>0
    stats.append([name,meta,KEYS[i],*np.percentile(k,[0,5,50,95,100]),hashlib.sha256(k.tobytes()).hexdigest()])
    for col,v in enumerate([k[h],k[:,j],k[:,l]]):
        ax=axs[i,col];plan=col==0
        im=ax.imshow(v,extent=(0,X,0,Y) if plan else (0,X,Z,0),origin='lower' if plan else 'upper',norm=norm,cmap='viridis',interpolation='nearest',aspect='auto')
        ax.set(xlabel='Local x (ft)',ylabel='K'+'xyz'[i]+('   •   y (ft)' if plan else '   •   Depth (ft)'))
        if i==0:ax.set_title([f'Plan • depth {(h+.5)*Z/nz:g} ft',f'Section • y = {(j+.5)*Y/ny:g} ft',f'Section • y = {(l+.5)*Y/ny:g} ft'][col])
        if plan:
            for y in [j,l]:ax.axhline((y+.5)*Y/ny,ls=':',color='white',lw=.9)
        if not pilot:
            for b,(x,y) in enumerate([(185,110),(295,130)]):
                if not plan and col!=b+1:continue
                if plan:ax.scatter(x,y,fc='white',ec='black',s=35)
                else:ax.plot([x,x],[36 if b else 30,42],color='white',lw=3)
                ax.text(x+9,(y+7 if plan else 36),'AB'[b],color='white',bbox=dict(fc='black',alpha=.75,pad=1))
 fig.colorbar(im,ax=axs,label='Permeability (mD) • common logarithmic scale')
 fig.suptitle(name.replace('_',' ').title()+'   |   '+meta+f'\n{nx} × {ny} × {nz} cells • axes independently scaled • dotted lines locate sections')
 save(fig,'Map_'+name.replace(' ','_'))
pdf.close()
pd.DataFrame(stats,columns=['case','source','field','min','p05','median','p95','max','sha256']).to_csv('RockStats.csv',index=False)
