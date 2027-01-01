from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
import zipfile
root=Path('followup')
t=pd.read_csv(root/'axes.csv')
fig,axs=plt.subplots(2,1,figsize=(11,9),layout='constrained')
for ax,m,title in zip(axs,['x','y'],['48 × 24 × 48','24 × 48 × 48']):
    d=t[t.axis==m].pivot(index='case',columns='day',values='iou')
    ax.imshow(d.values,vmin=0,vmax=1,cmap='viridis',aspect='auto')
    for (i,j),v in np.ndenumerate(d.values):
        ax.text(j,i,'—' if np.isnan(v) else f'{v:.3f}'+(' *' if v<.9 else ''),ha='center',va='center',color='white' if v<.5 else 'black')
    ax.set(title=title,xticks=range(8),xticklabels=d.columns,yticks=range(9),yticklabels=d.index,xlabel='Day')
fig.suptitle('Plume overlap against the daily 48³ reference   •   * below 0.90   •   — both masks empty')
fig.savefig(root/'Grid.png',dpi=170)
fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
for table,keys,labels,style in [('manage',['steady','extract25','extract50','extract100'],['None','25%','50%','100%'],'o'),('investment',['A100','B100','AB100'],['Gauge A','Gauge B','Both'],'s')]:
    d=pd.read_csv(root/(table+'_summary.csv'),index_col=0).loc[keys]
    ax.scatter(d.withdrawn_m3,d.crossings,label='Continuous withdrawal' if style=='o' else 'Alert-triggered withdrawal at 100%',marker=style,s=60)
    for label,x,y in zip(labels,d.withdrawn_m3,d.crossings):
        ax.annotate(label,(x,y),xytext=(4,7 if label!='Both' else -15),textcoords='offset points')
ax.set(xlabel='Mean brine withdrawal per scenario (m³)',ylabel='Threshold crossings out of 304',ylim=(-5,85),xlim=(-10,255),title='Pressure management at equal injected mass')
ax.legend()
fig.savefig(root/'Withdrawal.png',dpi=170)
with zipfile.ZipFile('CPU_followup.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in root.iterdir():
        if p.is_file():z.write(p,p.name)
    z.write('README.md','README.md')
with zipfile.ZipFile('CPU_followup.zip') as z:assert z.testzip() is None
