"""Complete every local deviation, expand the menu, test alternative well physics."""
import argparse
from pathlib import Path
from time import monotonic
from concurrent.futures import ProcessPoolExecutor
import hashlib

import pandas as pd
import phase4_engine as engine
from phase4b_replay import (accelerated, ACTIONS, recommendations, simulate, record, regrid,
                           geology, path_for, prepare, cached, execute)
from co2_xyz_wells import Injector

NEW = [f"third-{k}-{s}" for k in ("deep","cross") for s in ("full","ramp")]
MENU = ACTIONS+NEW
PADS = ((145,166),(335,74))
VARIANTS = {"cell":0.,"half":.5,"box":1.}
original = engine.well


def expanded_well(player,action,width=0.,benchmark=False):
    if action not in NEW:
        return original(player,action,width,benchmark)
    x,y = PADS[player]
    if "-cross-" in action:
        a,b = (x,y-50,35),(x,y+50,35)
    else:
        a,b = (x,y,34),(x,y,46)
    return Injector("AB"[player],a,b,engine.RATE,engine.CAP)


def expansion(task):
    out,c,r,rock,i = task
    a = MENU[i]
    engine.well = expanded_well
    try:
        with accelerated():
            for j,b in enumerate(MENU):
                if a not in NEW and b not in NEW:
                    continue
                def make():
                    return dict(cohort=c,rep=r,A=a,B=b,
                                **record(engine.simulate(rock,(a,b))))
                cached(out/f"{c}_{r}_{i:02}_{j:02}.json",make)
    finally:
        engine.well = original


def variant(task):
    out,c,r,n,rock,a,b,width = task
    path = out/f"{c}_{r}_{n}_{ACTIONS.index(a)}_{ACTIONS.index(b)}_{width}.json"
    def make():
        with accelerated():
            return dict(cohort=c,rep=r,grid=n,A=a,B=b,width=width,
                        **record(engine.simulate(rock,(a,b),width=width)))
    cached(path,make)


def run(data,prior,out,workers):
    start = monotonic()
    picks = recommendations(pd.read_csv(prior/"games.csv"))
    spe = prepare(data,out/"extra",__file__,dict(menu=MENU,pads=PADS,
                  replay=hashlib.sha256(Path(__file__).with_name("phase4b_replay.py").read_bytes()).hexdigest(),
                  games=hashlib.sha256((prior/"games.csv").read_bytes()).hexdigest()))
    rocks = {(c,r,n):regrid(geology(c,r,spe)[0],n) for c,r in picks for n in (8,12,16)}
    replay = out/"replay"
    if not (replay/"manifest.json").exists():
        raise ValueError("Run phase4b_replay first")
    with ProcessPoolExecutor(workers) as pool:
        (out/"supports").mkdir(exist_ok=True)
        tasks = [(out/"supports",c,r,n,rock,a,b,width) for (c,r,n),rock in rocks.items()
                 for a,b in sorted(picks[c,r]) for width in (.5,1.)]
        for i,_ in enumerate(pool.map(variant,tasks),1):
            if i%20==0: print("Footprint",i,len(tasks),monotonic()-start,flush=True)
        tasks = [(out/"extra",c,r,rocks[c,r,8],i) for c,r in picks for i in range(len(MENU))]
        for i,_ in enumerate(pool.map(expansion,tasks),1):
            if i%10==0: print("Expansion",i,len(tasks),monotonic()-start,flush=True)
        tasks = [(replay,c,r,n,rock,a,b) for (c,r,n),rock in rocks.items() if n!=8
                 for a in ACTIONS for b in ACTIONS
                 if any(a==x or b==y for x,y in picks[c,r])
                 and not path_for(replay,c,r,n,a,b).exists()]
        execute(pool,tasks,"remaining deviations",start)
    print("All additional runs complete",monotonic()-start,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    for arg in ("data","prior","out"):
        parser.add_argument(arg,type=Path)
    parser.add_argument("--workers",type=int,default=4)
    run(**vars(parser.parse_args()))
