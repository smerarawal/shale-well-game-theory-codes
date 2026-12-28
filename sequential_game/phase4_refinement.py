"""Paired contact-width, timestep and kinetic sensitivity on frozen rocks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

from phase4_engine import prepare, cached, simulate, COHORTS, RATE, geology, upscale

# label: (support width multiplier, dissolution rate multiplier, max timestep days)
VARIANTS = {"cell":(0,1,1),"half_width":(.5,1,1),"box":(1,1,1),
            "slower":(1,.5,1),"faster":(1,2,1),"off":(1,0,1),
            "half_day":(1,1,.5)}


def evaluate(job):
    out, base, cohort, label, n = job
    width,k,dt = VARIANTS[label]
    rock = [np.kron(v,np.ones((n//4,)*3)) for v in base]
    rows = cached(out/f"{cohort}_{label}_{n}.json",lambda:simulate(
        rock,("inner-vertical-full","inner-horizontal-full"),capacity=2*RATE,
        width=width,kinetics=k,dt=dt,benchmark=True))
    if [r["stage"] for r in rows]!=list(range(1,9)):
        raise ValueError("Invalid case")
    return [dict(cohort=cohort,variant=label,grid=n,**r) for r in rows]


def run(data,out,workers):
    start = monotonic()
    spe = prepare(data,out,__file__,VARIANTS)
    jobs = []
    for cohort in COHORTS:
        base = upscale(geology(cohort,0,spe)[0],4)
        for label in VARIANTS:
            for n in (4,8,16):
                jobs.append((out,base,cohort,label,n))
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for i,records in enumerate(pool.map(evaluate,jobs),1):
            rows.extend(records)
            if i%5==0:
                print(i,len(jobs),round(monotonic()-start,1),flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out/"physics.csv",index=False)
    metrics = ["mass_kg","peak_MPa","fraction","peak_mobile","dissolved_kg","trapped_kg"]
    g = {n:df[df.grid==n].set_index(["cohort","variant","stage"])[metrics] for n in (4,8,16)}
    diff = pd.concat([(g[a]-g[b]).assign(pair=f"{a}-{b}").reset_index()
                      for a,b in [(4,8),(8,16)]])
    diff.to_csv(out/"differences.csv",index=False)
    diff[diff.stage.isin([6,8])].groupby(["stage","variant","pair"])[metrics].agg(
        lambda x:x.abs().mean()).to_csv(out/"sensitivity.csv")
    print("Physics complete",len(jobs),monotonic()-start)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("--workers",type=int,default=2)
    run(**vars(ap.parse_args()))
