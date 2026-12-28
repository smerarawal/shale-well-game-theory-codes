"""Finer reference for the two profiles that failed Phase 4B."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from phase4_engine import prepare
from phase4b_analysis import compare
from phase4b_replay import geology, regrid
from phase4c_analysis import STAGES, field_metrics
from phase4c_study import DIFFUSIVITY, FAILURES, case_path, run_group
import json
import hashlib


def run(data, out):
    targeted = out / "targeted"
    sources = [Path(__file__).with_name(name) for name in ("phase4b_replay.py","phase4c_study.py")]
    digest = hashlib.sha256(b"".join(p.read_bytes() for p in sources)).hexdigest()
    spe = prepare(data,targeted,__file__,dict(diffusivity=DIFFUSIVITY, dependencies=digest))
    tasks = [(targeted,c,r,32,1.,1.,DIFFUSIVITY,[p],[p],regrid(geology(c,r,spe)[0],32))
             for (c,r),p in FAILURES.items()]
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(run_group,tasks))
    records = []
    for (c,r),p in FAILURES.items():
        fine = case_path(targeted,c,r,32,1.,1.,DIFFUSIVITY,p)
        for n in (16,24):
            low = case_path(out/"profiles",c,r,n,1.,1.,DIFFUSIVITY,p)
            scalar = compare(json.loads(low.read_text()),json.loads(fine.read_text()))
            with np.load(low.with_suffix(".npz")) as lo, np.load(fine.with_suffix(".npz")) as hi:
                for stage in STAGES:
                    spatial = field_metrics(lo,hi,stage)
                    records.append(dict(cohort=c,rep=r,lo=n,hi=32,stage=stage,
                                        **{f"scalar_{k}":v for k,v in scalar.items()},
                                        **{f"spatial_{k}":v for k,v in spatial.items()}))
    pd.DataFrame(records).to_csv(out/"targeted_32.csv",index=False)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("data",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    run(args.data,args.out)
