"""Test the well stencil on nested grids with fixed physical axial segmentation."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd

from phase4_engine import ACTIONS, prepare, simulate
from phase4b_analysis import compare
from phase4b_replay import accelerated, geology, record, regrid
from phase4c_analysis import STAGES, field_metrics
from phase4c_study import DIFFUSIVITY, FAILURES
from phase4c_nested_plume import plume_overlap, restrict


def profile(task):
    c,r,pair,n,spacing,rock,out = task
    path = out/f"{c}-{r}-{n}-{spacing:g}ft"
    meta, fields = path.with_suffix(".json"),path.with_suffix(".npz")
    if meta.exists() and fields.exists():
        return c,r,n,spacing,meta,fields
    arrays = {}
    def snapshot(s,state,p):
        if s in STAGES:
            arrays[f"{s}_pressure_mpa"] = p
            for key in ("sg_mobile","sg_trapped","c_dissolved_kg_m3"):
                arrays[f"{s}_{key}"] = state[key].copy()
    with accelerated():
        rows = simulate(rock,pair,width=1.,diffusivity=DIFFUSIVITY,
                        consistent_phase_fluxes=True,land_scanning=True,
                        completion_spacing=spacing,snapshot=snapshot)
    temporary = fields.with_suffix(".tmp.npz")
    np.savez_compressed(temporary,**arrays)
    temporary.replace(fields)
    temporary = meta.with_suffix(".tmp")
    temporary.write_text(json.dumps(record(rows),allow_nan=False))
    temporary.replace(meta)
    return c,r,n,spacing,meta,fields


def run(data,baseline,out):
    spacing = 4.
    spe = prepare(data,out,__file__,dict(spacing_ft=spacing,grid=[24,48],diffusivity=DIFFUSIVITY))
    tasks = [(c,r,p,n,spacing,regrid(geology(c,r,spe)[0],n),out)
             for n in (24,48) for (c,r),p in reversed(list(FAILURES.items()))]
    results = {}
    with ProcessPoolExecutor(2) as pool:
        for c,r,n,_,m,f in pool.map(profile,tasks):
            results[c,r,n] = m,f
            print(c,r,n,"complete",flush=True)
    comparisons = []
    for (c,r),pair in FAILURES.items():
        old = f"{c}-{r}-{ACTIONS.index(pair[0])}-{ACTIONS.index(pair[1])}"
        for variant in ("cell_axial","fixed_axial"):
            if variant=="fixed_axial":
                (lm,lf),(hm,hf) = [results[c,r,n] for n in (24,48)]
            else:
                lf = baseline/f"{old}-24-corrected.npz"
                hf = baseline/"nested"/f"{old}-48-corrected.npz"
                lm,hm = lf.with_suffix(".json"),hf.with_suffix(".json")
            scalar = compare(json.loads(lm.read_text()),json.loads(hm.read_text()))
            with np.load(lf) as a,np.load(hf) as b:
                for s in STAGES:
                    coarse,fine = (p[f"{s}_sg_mobile"]+p[f"{s}_sg_trapped"] for p in (a,b))
                    comparisons.append(dict(cohort=c,rep=r,variant=variant,stage=s,
                                            **field_metrics(a,b,s),
                                            native_iou=plume_overlap(coarse,restrict(fine),.01),
                                            **{f"scalar_{k}":v for k,v in scalar.items()}))
    pd.DataFrame(comparisons).to_csv(out/"completion_convergence.csv",index=False)


if __name__=="__main__":
    parser = ArgumentParser()
    for arg in ("data","baseline","out"):
        parser.add_argument(arg,type=Path)
    run(**vars(parser.parse_args()))
