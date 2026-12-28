"""Follow-up sensitivity to physical completion segment length on Upper Ness."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

from phase4_engine import prepare
from phase4b_analysis import compare
from phase4b_replay import geology,regrid
from phase4c_analysis import STAGES,field_metrics
from phase4c_completion import profile
from phase4c_nested_plume import plume_overlap,restrict
from phase4c_study import FAILURES


def run(data,out):
    key = ("upper_ness",2)
    spacings = (6.,12.)
    source = Path(__file__).with_name("phase4c_completion.py").read_bytes()
    spe = prepare(data,out,__file__,dict(spacings_ft=spacings,dependencies=hashlib.sha256(source).hexdigest()))
    parent = geology(*key,spe)[0]
    arrays = {n:regrid(parent,n) for n in (24,48)}
    tasks = [(*key,FAILURES[key],n,s,arrays[n],out) for s in spacings for n in (24,48)]
    outputs = {}
    with ProcessPoolExecutor(2) as pool:
        for c,r,n,s,meta,fields in pool.map(profile,tasks):
            outputs[n,s] = (meta,fields)
            print(c,r,n,s,flush=True)
    rows = []
    for s in spacings:
        (a_meta,a_fields),(b_meta,b_fields) = [outputs[n,s] for n in (24,48)]
        scalar = compare(json.loads(a_meta.read_text()),json.loads(b_meta.read_text()))
        with np.load(a_fields) as a,np.load(b_fields) as b:
            for stage in STAGES:
                lo,hi = (x[f"{stage}_sg_mobile"]+x[f"{stage}_sg_trapped"] for x in (a,b))
                rows.append(dict(spacing_ft=s,stage=stage,**field_metrics(a,b,stage),
                                 native_iou=plume_overlap(lo,restrict(hi),.01),
                                 **{f"scalar_{k}":v for k,v in scalar.items()}))
    pd.DataFrame(rows).to_csv(out/"spacing_sweep.csv",index=False)


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("data",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    run(args.data,args.out)
