"""Phase 4B numerical engine. Reuses Phase 4 without changing its defaults."""
import argparse
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic
import json

import numpy as np
import pandas as pd

import phase4_engine as core
import co2_xyz_solver as xyz
import co2_xyz_wells as wells
from phase4_engine import ACTIONS, COHORTS, cached, geology, prepare, RATE, PIPE
from phase4_analysis import payoff, separation, TOL


def regrid(parent,n):
    """Volume overlap in native index units, harmonic along the flow axis."""
    size = parent[0].shape[0]
    e = np.linspace(0,size,n+1)
    i = np.arange(size)[None,:]
    weight = np.maximum(0,np.minimum(e[1:,None],i+1)-np.maximum(e[:-1,None],i))*n/size

    def average(a,d):
        return np.moveaxis(np.tensordot(weight,a,axes=(1,d)),0,d)

    result = []
    for field,axis in zip(parent,(2,1,0,None)):
        a = field if axis is None else 1/average(1/field,axis)
        for d in range(3):
            if d!=axis:
                a = average(a,d)
        result.append(a)
    if not np.isclose(result[3].mean(),parent[3].mean(),rtol=1e-12):
        raise ValueError("Pore volume changed")
    return result


class Cholesky:
    """Reuse only symbolic analysis of the symmetric pressure stencil."""
    def __init__(self):
        self.key = None

    def __call__(self, a, b):
        from cvxopt import matrix,spmatrix,cholmod
        a = a.tocsc()
        a.sort_indices()
        key = (a.shape, a.indptr.tobytes(),a.indices.tobytes())
        if key!=self.key:
            col = np.repeat(np.arange(a.shape[1]),np.diff(a.indptr))
            self.lower = a.indices>=col
            self.s = spmatrix(matrix(a.data[self.lower]),matrix(a.indices[self.lower].astype(int)),
                              matrix(col[self.lower]),size=a.shape)
            self.f = cholmod.symbolic(self.s)
            self.key = key
        else:
            self.s.V = matrix(a.data[self.lower])
        cholmod.numeric(self.s,self.f)
        rhs = matrix(np.asfortranarray(b))
        cholmod.solve(self.f,rhs)
        x = np.asarray(rhs).reshape(b.shape)
        if not np.isfinite(x).all():
            raise FloatingPointError("Nonfinite pressure response")
        return x


@contextmanager
def accelerated():
    # Scope both linear solves to a single process and restore even on exceptions.
    original = xyz.spsolve,wells.spsolve
    xyz.spsolve = wells.spsolve = Cholesky()
    try:
        yield
    finally:
        xyz.spsolve,wells.spsolve = original


def recommendations(games):
    g = games[(games.scenario=="base")&(games.economics=="central")&
              games.rule.isin(["open","screen"])]
    result = {}
    for r in g.itertuples():
        for role in ("nash","planner"):
            for pair in json.loads(getattr(r,role+"_profiles")):
                a,b = pair.split("|")
                result.setdefault((r.cohort,r.rep),set()).add((a,b))
    if set(result)!={(c,i) for c in COHORTS for i in range(3)}:
        raise ValueError("Expected all 15 Phase 4 base maps")
    return result


def record(rows):
    out = dict(peak=max(r["peak_MPa"] for r in rows),mass=rows[5]["mass_kg"],
               dissolved=rows[5]["dissolved_kg"],fraction=rows[5]["fraction"],
               mobile=rows[5]["peak_mobile"],close=rows[-1]["dissolved_kg"],
               error=max(r["relative_error"] for r in rows),
               storage=max(r["storage_error_MPa"] for r in rows))
    for tag in "AB":
        for key in ("kg","request","dispatch"):
            out[tag+"_"+key] = sum(r[tag+"_"+key] for r in rows)
        out[tag+"_bhp"] = max(r[tag+"_bhp_MPa"] for r in rows)
    return out


def path_for(out,c,r,n,a,b):
    return out/f"{c}_{r}_{n}_{ACTIONS.index(a):02}_{ACTIONS.index(b):02}.json"


def simulate(task):
    out,c,r,n,rock,a,b = task
    path = path_for(out,c,r,n,a,b)

    def compute():
        with accelerated():
            rows = core.simulate(rock,(a,b))
        return dict(cohort=c,rep=r,grid=n,A=a,B=b,**record(rows))
    data = cached(path,compute)
    if (data["cohort"],data["rep"],data["grid"],data["A"],data["B"])!=(c,r,n,a,b):
        raise ValueError("Wrong profile checkpoint")
    return data


def upper(a,b):
    # Exact dispatch ceiling, including pipeline rationing, before well losses.
    req,q = np.sum([core.dispatch((a,b),s,PIPE) for s in range(1,7)],axis=0)*30*core.DAY*650
    return np.array([payoff(x,q[i],req[i],"central") for i,x in enumerate((a,b))])


def utility(data):
    return np.array([payoff(data[p],data[p+"_kg"],data[p+"_request"],"central") for p in "AB"])


def execute(pool,tasks,label,start):
    print(label,len(tasks),flush=True)
    for j,_ in enumerate(pool.map(simulate,tasks),1):
        if j%10==0 or j==len(tasks):
            print(label,j,len(tasks),round(monotonic()-start,1),flush=True)


def run(data,prior,out,workers):
    start = monotonic()
    picks = recommendations(pd.read_csv(prior/"games.csv"))
    spe = prepare(data,out,__file__,{f"{c}_{r}":sorted(v) for (c,r),v in picks.items()})
    rocks = {(c,r,n):regrid(geology(c,r,spe)[0],n) for c,r in picks for n in (12,16)}
    ceiling = {(a,b):upper(a,b) for a in ACTIONS for b in ACTIONS}
    with ProcessPoolExecutor(workers) as pool:
        tasks = [(out,c,r,n,rock,a,b) for (c,r,n),rock in rocks.items()
                 for a,b in sorted(picks[c,r])]
        execute(pool,tasks,"replay",start)
        needed = []
        for (c,r,n),rock in rocks.items():
            profiles = {p:json.loads(path_for(out,c,r,n,*p).read_text()) for p in picks[c,r]}
            for pair,bound in ceiling.items():
                if pair in profiles:
                    continue
                # Both players, including exits. Only prune strictly dominated gains.
                if any((pair[1-i]==p[1-i] and bound[i]>=utility(rec)[i]-1e-7)
                       for p,rec in profiles.items() for i in (0,1)):
                    needed.append((out,c,r,n,rock,*pair))
        execute(pool,needed,"deviations",start)
        # Certify the unconstrained coordinator against every profile whose ceiling
        # can beat the best already simulated. Also check screened planner contenders.
        extra = []
        for (c,r,n),rock in rocks.items():
            known = [json.loads(p.read_text()) for p in out.glob(f"{c}_{r}_{n}_*.json")]
            best = max([0.]+[utility(d).sum() for d in known if d["peak"]<=.35+1e-10])
            for pair,bound in ceiling.items():
                if bound.sum()>=best-1e-7 and not path_for(out,c,r,n,*pair).exists():
                    extra.append((out,c,r,n,rock,*pair))
        execute(pool,extra,"planner",start)
    print("Completed",monotonic()-start,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    for arg in ("data","prior","out"):
        parser.add_argument(arg,type=Path)
    parser.add_argument("--workers",type=int,default=4)
    run(**vars(parser.parse_args()))
