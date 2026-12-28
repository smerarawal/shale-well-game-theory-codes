"""Enumerate all two-player 3D placement and schedule combinations."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import pandas as pd

from phase4_engine import ACTIONS, COHORTS, cached, geology, prepare, simulate, upscale

# Extra menus on the first rock in each cohort isolate physical assumptions.
SCENARIOS = {"base":(8,0.,"mobile"), "coarse":(4,0.,"mobile"),
             "box":(8,1.,"mobile"),"legacy":(8,0.,"capacity")}


def batch(job):
    out,cohort,rep,label,rock,i = job
    n,width,law = SCENARIOS[label]
    folder = out/f"{cohort}_{rep}_{label}"
    folder.mkdir(exist_ok=True)
    a = ACTIONS[i]
    for j,b in enumerate(ACTIONS):
        path = folder/f"{i:02}_{j:02}.json"
        def compute():
            return dict(A=a,B=b,rows=simulate(rock,(a,b),width=width,law=law))
        record = cached(path,compute)
        if (record["A"]!=a or record["B"]!=b or
                [r["stage"] for r in record["rows"]]!=list(range(1,9))):
            raise ValueError(f"Invalid checkpoint {path}")
    return folder.name


def collect(out,design):
    result = []
    for label,cohort,rep in design:
        root = out/f"{cohort}_{rep}_{label}"
        for i,a in enumerate(ACTIONS):
            for j,b in enumerate(ACTIONS):
                record = json.loads((root/f"{i:02}_{j:02}.json").read_text())
                r = record["rows"]
                row = dict(scenario=label,cohort=cohort,rep=rep,A=a,B=b,
                           peak=max(s["peak_MPa"] for s in r),
                           mass=r[5]["mass_kg"],dissolved=r[5]["dissolved_kg"],
                           dissolved_close=r[7]["dissolved_kg"],
                           mass_error=max(s["relative_error"] for s in r),
                           storage_error=max(s["storage_error_MPa"] for s in r))
                for tag in "AB":
                    for field in ("kg","request","dispatch","curtailed_days"):
                        k = tag+"_"+field
                        row[k] = sum(s[k] for s in r)
                    row[tag+"_bhp"] = max(s[tag+"_bhp_MPa"] for s in r)
                result.append(row)
    frame = pd.DataFrame(result)
    if len(frame)!=len(design)*len(ACTIONS)**2 or frame.isna().any().any():
        raise ValueError("Incomplete profile table")
    frame.to_csv(out/"profiles.csv",index=False)


def run(data,out,workers,quick=False):
    start = monotonic()
    design = [(s,c,r) for s in SCENARIOS for r in range(3 if s in ("base","coarse") else 1)
              for c in COHORTS if not quick or (r==0 and s=="base")]
    spe = prepare(data,out,__file__,design)
    jobs = []
    for label,cohort,rep in design:
        rock = upscale(geology(cohort,rep,spe)[0],SCENARIOS[label][0])
        jobs.extend((out,cohort,rep,label,rock,i) for i in range(len(ACTIONS)))
    with ProcessPoolExecutor(workers) as pool:
        for i,name in enumerate(pool.map(batch,jobs),1):
            if i%13==0 or i==1:
                print(i*13,len(jobs)*13,name,round(monotonic()-start,1),flush=True)
    collect(out,design)
    print("Complete",len(design),"games",monotonic()-start)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("--workers",type=int,default=3)
    ap.add_argument("--quick",action="store_true")
    run(**vars(ap.parse_args()))
