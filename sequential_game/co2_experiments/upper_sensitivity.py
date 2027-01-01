from pathlib import Path
import pandas as pd
from rectangular_engine import simulate
from plume_12ft_run import PAIR, accelerated, geology, load_spe10_components, DIFFUSIVITY
out=Path(__file__).resolve().parent
parent,_=geology('upper_ness',6,load_spe10_components(str(out/'input')))
rock=[a.repeat(2,axis=0) for a in parent]
records=[]
for factor in [0,.01]:
    with accelerated():
        rows=simulate(rock,PAIR,width=1.,kinetics=factor,diffusivity=DIFFUSIVITY,completion_spacing=12.,consistent_phase_fluxes=True,land_scanning=True)
    records.extend(dict(rate=2e-7*factor,**r) for r in rows)
    pd.DataFrame(records).to_csv(out/'upper_sensitivity.csv',index=False)
    print(factor,rows[5])
