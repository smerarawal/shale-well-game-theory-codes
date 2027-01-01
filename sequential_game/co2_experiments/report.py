from pathlib import Path
import os,zipfile
import numpy as np,pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
os.chdir(Path(__file__).parent)
names=['homogeneous','layered','channelized']
fig,axs=plt.subplots(3,3,figsize=(10,8),layout='constrained')
for j,n in enumerate(names):
    f=np.load(n+'.npz')
    x,z=f['kx_mD'],f['kz_mD']
    for i,v in enumerate([x[5],x[:,8,:],z[:,8,:]]):
        a=axs[i,j]
        im=a.imshow(v,norm=LogNorm(1,1500),origin='upper' if i else 'lower',aspect='auto',interpolation='nearest')
        a.set_xticks([0,5,10,15])
        if not i:a.set_title(n.title(),weight='bold')
        if not j:a.set_ylabel(['Kx   •   y index, z = 5','Kx   •   z index, y = 8','Kz   •   z index, y = 8'][i])
        if i==2:a.set_xlabel('x index')
fig.colorbar(im,ax=axs,label='Permeability (mD, logarithmic)',ticks=[1,10,100,1000])
fig.savefig('Overview.png',dpi=180)
fig,axs=plt.subplots(3,4,figsize=(11,8),layout='constrained')
for i,a in enumerate(axs.flat):
    im=a.imshow(x[i],norm=LogNorm(1,1500),origin='lower',interpolation='nearest')
    a.set_title(f'z = {i}'+('   baffle' if i==6 else ''))
    a.set_xticks([0,5,10,15]);a.set_yticks([0,5,10,15])
fig.colorbar(im,ax=axs,label='Kx (mD, logarithmic)')
fig.suptitle('Channelized rock by depth   •   x and y cell indices')
fig.savefig('Channels.png',dpi=170)
m=pd.read_csv('controlled.csv')
u=m.query("cohort=='upper_ness' and rep==6").copy()
u['rate']=2e-7
u=pd.concat([u,pd.read_csv('upper_sensitivity.csv')],ignore_index=True)
u['day']=30*u.stage
for k in ['mobile','dissolved','trapped']:u[k+'_pct']=100*u[k+'_kg']/u.mass_kg
assert np.allclose(u[['mobile_pct','dissolved_pct','trapped_pct']].sum(axis=1),100)
u[['day','rate','mass_kg','mobile_pct','dissolved_pct','trapped_pct']].to_csv('UpperNess6.csv',index=False)
fig,axs=plt.subplots(1,3,figsize=(12,4),sharey=True,layout='constrained')
for a,(r,g),name in zip(axs,u.groupby('rate',sort=False),['Original rate','Dissolution off','100× slower']):
    a.stackplot(g.day.to_numpy(),*[g[k+'_pct'].to_numpy() for k in ['mobile','trapped','dissolved']],labels=['Mobile gas','Residual gas','Dissolved'],colors=['#edb451','#923f61','#20818b'])
    a.set(title=name,ylim=(0,100),xticks=[30,90,150,180,240],xlabel='Day',xlim=(30,240))
    a.axvline(180,ls='--',color='black')
axs[0].set_ylabel('Share of injected mass (%)')
axs[1].legend(loc='lower left')
fig.suptitle('Upper Ness 6   •   controlled wells   •   injection stops on day 180')
fig.savefig('Partition.png',dpi=180)
v=pd.read_csv('inventory.csv').query('day==180').copy()
v['pct']=100*v.dissolved_kg/v.total_co2_kg
v.pivot(index='rock',columns='model',values='pct').to_csv('Synthetic180.csv')
Path('Readme.txt').write_text("""Synthetic fields use (z,y,x) indices and millidarcies. The atlas includes the three pilot fields and three upscaled synthetic examples. Overview uses its own common scale. The channel map shows each depth separately.
Synthetic180 reports percent dissolved. Original = capacity law. Mobile = mobile inventory law. Scanning adds Land scanning. Slow uses scanning and 2e-9/s instead of 2e-7/s. Off disables dissolution with scanning. These are sensitivity tests, not fitted rates.
UpperNess6.csv uses mobile transfer with scanning throughout. Rates are in inverse seconds. Partition.png connects monthly samples. Controlled grid overlap is only available for stages 1,3,6,7,8. Only six matched SPE10 fields were included. Replicate 3 of each synthetic family failed parent fingerprint matching and was excluded.
The vertical ZIP is the prescribed-rate run, separate from the controlled run. Joint alarm results reuse stress cases within each hydraulic profile. Crossings are modeled threshold events.
Scripts are analysis records requiring the original project inputs and environment. Use vertical/vertical_240d_code on PYTHONPATH. No raw SPE10 inputs included.""")
