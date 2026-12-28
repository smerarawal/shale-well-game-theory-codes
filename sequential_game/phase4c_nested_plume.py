"""Native-grid plume diagnosis using refined, geologically nested fields."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd

from phase4_engine import prepare
from phase4b_analysis import compare
from phase4b_replay import geology,regrid
from phase4c_analysis import STAGES,field_metrics
from phase4c_plume import run_case
from phase4c_study import FAILURES


def restrict(a):
    if a.ndim!=3 or any(size%2 for size in a.shape):
        raise ValueError("Expected a nested three-dimensional field")
    z,y,x = a.shape
    return a.reshape(z//2,2,y//2,2,x//2,2).mean(axis=(1,3,5))


def plume_overlap(a,b,threshold):
    occupied_a, occupied_b = a>=threshold,b>=threshold
    union = np.count_nonzero(occupied_a | occupied_b)
    return np.count_nonzero(occupied_a & occupied_b)/union if union else 1.


def run(data,out):
    folder = out/"nested"
    spe = prepare(data,folder,__file__,dict(variant="corrected",grid=48,native=24))
    tasks = [(folder,c,r,p,48,"corrected",regrid(geology(c,r,spe)[0],48))
             for (c,r),p in FAILURES.items()]
    rows = []
    with ProcessPoolExecutor(1) as pool:
        for c,r,p,n,mode,ref,fields in pool.map(run_case,tasks):
            native = out / fields.name.replace("-48-","-24-")
            records = compare(json.loads(native.with_suffix(".json").read_text()),
                              json.loads(ref.read_text()))
            with np.load(native) as lo,np.load(fields) as hi:
                for stage in STAGES:
                    a = lo[f"{stage}_sg_mobile"]+lo[f"{stage}_sg_trapped"]
                    b = hi[f"{stage}_sg_mobile"]+hi[f"{stage}_sg_trapped"]
                    # Each native rock cell has eight children with the same porosity
                    # and cell volume. Averaging conserves gas pore volume.
                    b_on_native = restrict(b)
                    row = dict(cohort=c,rep=r,stage=stage,
                               **field_metrics(lo,hi,stage),
                               **{f"scalar_{k}":v for k,v in records.items()})
                    for threshold in (.005,.01,.02):
                        row[f"native_iou_{threshold:g}"] = plume_overlap(a,b_on_native,threshold)
                    rows.append(row)
    pd.DataFrame(rows).to_csv(out/"nested_convergence.csv",index=False)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("data",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    run(args.data,args.out)
