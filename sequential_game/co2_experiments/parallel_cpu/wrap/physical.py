import numpy as np,pandas as pd
from scipy.constants import G
from pathlib import Path
f=np.load('cpu_suite.npz')
z,y,x=np.indices((48,24,48),dtype=float)
x=(x+.5)*10;y=(y+.5)*10;z+=.5
rows=[]
for path in sorted(Path('full/D').glob('D_stage*.npz')):
    v=np.load(path)
    import json
    r=json.loads(str(v['rows']))[0]
    phi=f['rock_'+r['rock']][-1].astype(float)
    gas=v['gas'].astype(float)
    # Gravity of phase substitution alone, relative to initial brine. Point-cell approximation.
    dm=(650.-1030.)*gas*phi*100*.3048**3
    for label,ax,ay in [('A',r['Ax'],r['Ay']),('B',r['Bx'],r['By']),('mid',240,120)]:
        ix=int(ax//10);iy=int(ay//10)
        col=gas[:,:,iy,ix]
        s=col.max(1)
        kernel={}
        for height in [48,480]:
            dz=(z+height)*.3048
            k=G*dz/(((x-ax)**2+(y-ay)**2)*.3048**2+dz**2)**1.5
            kernel[height]=(dm*k).sum((1,2,3))*1e8
        for t in range(12):
            rows.append(dict(rock=r['rock'],mode=r['mode'],station=label,day=(t+1)*30,max_sg=s[t],line_sg_ft=col[t].sum(),gravity48_microGal=kernel[48][t],gravity480_microGal=kernel[480][t],**{f'RI_peak_n{n}':(1-s[t])**(-n) for n in [1,2,3]}))
d=pd.DataFrame(rows);d.to_csv('wrap/physical.csv',index=False)
print(d[d.day==180].groupby('station').agg(max_sg=('max_sg','median'),plume_hits=('max_sg',lambda a:(a>=.01).sum()),gravity48=('gravity48_microGal','median'),gravity480=('gravity480_microGal','median'),RI=('RI_peak_n2','median')))
