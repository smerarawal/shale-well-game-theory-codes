"""Paired three-dimensional screening of plume transport changes."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from phase4_engine import ACTIONS, prepare, simulate
from phase4b_analysis import compare
from phase4b_replay import accelerated, geology, record, regrid, recommendations
from phase4c_analysis import STAGES, field_metrics
from phase4c_study import DIFFUSIVITY, FAILURES

VARIANTS = dict(upwind=(True,False), scanning=(False,True), corrected=(True,True))


def run_case(task):
    out,c,r,pair,n,variant,rock = task
    path = out/f"{c}-{r}-{ACTIONS.index(pair[0])}-{ACTIONS.index(pair[1])}-{n}-{variant}"
    meta, fields = path.with_suffix(".json"), path.with_suffix(".npz")
    if meta.exists() and fields.exists():
        return c,r,pair,n,variant,meta,fields
    arrays = {}
    def capture(stage,state,pressure):
        if stage in STAGES:
            arrays[f"{stage}_pressure_mpa"] = pressure
            for k in ("sg_mobile","sg_trapped","c_dissolved_kg_m3"):
                arrays[f"{stage}_{k}"] = state[k].copy()
    flux, land = VARIANTS[variant]
    with accelerated():
        rows = simulate(rock,pair,width=1.,diffusivity=DIFFUSIVITY,snapshot=capture,
                        consistent_phase_fluxes=flux,land_scanning=land)
    temp = fields.with_suffix(".tmp.npz")
    np.savez_compressed(temp,**arrays)
    temp.replace(fields)
    temp = meta.with_suffix(".tmp")
    temp.write_text(json.dumps(record(rows),allow_nan=False))
    temp.replace(meta)
    return c,r,pair,n,variant,meta,fields


def run(data, prior, out, workers):
    source = prior/"games.csv"
    picks = recommendations(pd.read_csv(source))
    spe = prepare(data,out,__file__,dict(games=hashlib.sha256(source.read_bytes()).hexdigest()))
    chosen = {(c,0): sorted(picks[c,0])[0] for c in sorted({c for c,r in picks})}
    chosen.update(FAILURES)
    jobs = []
    for (c,r),pair in sorted(chosen.items()):
        parent = geology(c,r,spe)[0]
        n_set = (16,24,32) if (c,r) in FAILURES else (16,24)
        for n in n_set:
            rock = regrid(parent,n)
            for variant in (VARIANTS if (c,r) in FAILURES and n!=32 else ("corrected",)):
                jobs.append((out,c,r,pair,n,variant,rock))
    outputs = {}
    with ProcessPoolExecutor(workers) as pool:
        for i,result in enumerate(pool.map(run_case,jobs),1):
            c,r,p,n,v,meta,fields = result
            outputs[c,r,v,n] = (meta,fields)
            print(i,len(jobs),c,r,v,n,flush=True)
    rows = []
    for (c,r),pair in sorted(chosen.items()):
        for v in VARIANTS:
            for a,b in ((16,24),(24,32)):
                if (c,r,v,b) not in outputs:
                    continue
                left,lf = outputs[c,r,v,a]
                right,rf = outputs[c,r,v,b]
                scalar = compare(json.loads(left.read_text()),json.loads(right.read_text()))
                with np.load(lf) as lo,np.load(rf) as hi:
                    for stage in STAGES:
                        row = field_metrics(lo,hi,stage)
                        rows.append(dict(cohort=c,rep=r,pair="|".join(pair),lo=a,hi=b,mode=v,
                                         stage=stage,**row,
                                         **{f"scalar_{k}":x for k,x in scalar.items()}))
    pd.DataFrame(rows).to_csv(out/"convergence.csv",index=False)


if __name__ == "__main__":
    parser = ArgumentParser()
    for name in ("data","prior","out"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--workers",type=int,default=5)
    run(**vars(parser.parse_args()))
