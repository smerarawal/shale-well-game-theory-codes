from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LogNorm
from run_co2_xyz_pilot import _synthetic_geology,_default_wells
from co2_3d_study import geology,upscale,KEYS,sources
from co2_xyz_solver import CO2XYZConfig,CO2XYZSolver,initial_state,hydrostatic_pressure_field
from phase4b_replay import accelerated
out=Path(__file__).resolve().parent
pdf=PdfPages(out/'Permeability.pdf')
rows=[]
for idx,name in enumerate(['homogeneous','layered','channelized','friendly','intermediate','challenging']):
    pilot=idx<3
    if pilot:
        seed=241001+idx
        original=np.load(f'runs/verification/final_{name}.npz')
        raw=_synthetic_geology(name,original['phi'].shape,seed)
        np.testing.assert_allclose(raw['phi'],original['phi'])
        rock=[raw[k] for k in KEYS]
        cfg=CO2XYZConfig()
        wells=_default_wells(rock[0].shape,4e-7)
        caption=f'Pilot   •   Seed {seed}   •   16 × 16 × 12 cells'
    else:
        parent,info=geology(name,0,None)
        saved=np.load(f'runs/3d_full/{name}_0/rock_12.npz')
        rock=upscale(parent,12)
        for k,v in zip(KEYS,rock): np.testing.assert_allclose(v,saved[k])
        cfg=CO2XYZConfig(dx_ft=40,dy_ft=20,dz_ft=4)
        wells=list(sources(12))
        caption=f'Five-cohort study   •   Replicate 0   •   Seed {info["seed"]}   •   12 × 12 × 12 cells'
    np.savez_compressed(out/f'{name}.npz',**dict(zip(KEYS,rock)))
    nz,ny,nx=rock[0].shape
    z=nz//2-1
    y=ny//2
    fig,axes=plt.subplots(3,3,figsize=(12,9))
    fig.subplots_adjust(top=.84,bottom=.09,right=.86,left=.1,wspace=.24,hspace=.42)
    fig.text(.06,.95,name.title()+' permeability',fontsize=22,weight='bold')
    fig.text(.06,.905,caption,fontsize=12)
    for i,a in enumerate(rock[:3]):
        for j,field in enumerate([a[z],a[:,y],a[:, :,nx//2]]):
            ax=axes[i,j]
            im=ax.imshow(field,origin='lower' if j==0 else 'upper',cmap='viridis',norm=LogNorm(.001,10000),aspect='auto',interpolation='nearest')
            ax.set_xlabel('X cell' if j<2 else 'Y cell')
            ax.set_ylabel(['Y cell','Depth cell','Depth cell'][j])
            if i==0: ax.set_title([f'Plan at z = {z}',f'Vertical at y = {y}',f'Vertical at x = {nx//2}'][j],fontsize=13)
        fig.text(.02,.735-i*.279,['Kx','Ky','Kz'][i],fontsize=15,weight='bold')
    fig.colorbar(im,cax=fig.add_axes([.90,.18,.016,.57]),label='Permeability (mD, logarithmic)')
    fig.text(.06,.018,'Full volume ranges (mD)    '+'     '.join(f'{k}  {a.min():.3g}–{a.max():.3g}' for k,a in zip(['Kx','Ky','Kz'],rock[:3]))+'     •   Zero-based cells',fontsize=10)
    pdf.savefig(fig)
    fig.savefig(out/f'{name}.png',dpi=135)
    plt.close(fig)
    for label,law,rate,scan in [('original','capacity',2e-7,False),('mobile','mobile',2e-7,False),('scanning','mobile',2e-7,True),('slow','mobile',2e-9,True),('off','mobile',0,True)]:
        from dataclasses import replace
        solver=CO2XYZSolver(replace(cfg,dissolution_model=law,dissolution_rate_s_inv=rate,land_scanning=scan))
        state=initial_state(rock[0].shape)
        state['p_pa']=hydrostatic_pressure_field(rock[0].shape,cfg)
        with accelerated():
            for stage in range(1,9):
                state,d,_=solver.advance(*rock,state,wells if stage<=6 else [],30*86400.)
                m=solver.component_masses(state,rock[-1])
                assert abs(m['total_co2_kg']-min(stage,6)*1347.84)<.001
                if pilot and label=='original' and stage==6:
                    for k in ['sg_mobile','sg_trapped','c_dissolved_kg_m3']:np.testing.assert_allclose(state[k],original[k],atol=1e-6)
                rows.append(dict(rock=name,model=label,day=stage*30,**m,peak_MPa=d['max_overpressure_MPa'] if 'max_overpressure_MPa' in d else (state['p_pa']-hydrostatic_pressure_field(rock[0].shape,cfg)).max()/1e6))
        pd.DataFrame(rows).to_csv(out/'inventory.csv',index=False)
    print(name)
pdf.close()
