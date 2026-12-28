from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path
import json

import numpy as np
import pandas as pd

from phase4_engine import prepare
from phase4b_analysis import compare
from phase4b_replay import geology, regrid
from phase4c_analysis import STAGES, field_metrics
from phase4c_study import DIFFUSIVITY, FAILURES, case_path, run_group


def investigate(out, data):
    folder = out/"footprint_scan"
    widths = (.25,.75,1.25)
    dependencies = ["phase4b_replay.py","phase4c_study.py"]
    digest = hashlib.sha256(b"".join(Path(__file__).with_name(p).read_bytes() for p in dependencies))
    spe = prepare(data,folder,__file__,dict(widths=widths,diffusivity=DIFFUSIVITY,
                                          dependencies=digest.hexdigest()))
    tasks = []
    for (c,r),p in FAILURES.items():
        parent = geology(c,r,spe)[0]
        for n in (16,24):
            rock = regrid(parent,n)
            tasks.extend((folder,c,r,n,width,1.,DIFFUSIVITY,[p],[p],rock) for width in widths)
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(run_group,tasks))
    records = []
    for (c,r),p in FAILURES.items():
        for width in widths:
            a,b = (case_path(folder,c,r,n,width,1.,DIFFUSIVITY,p) for n in (16,24))
            scalar = compare(json.loads(a.read_text()),json.loads(b.read_text()))
            with np.load(a.with_suffix(".npz")) as lo, np.load(b.with_suffix(".npz")) as hi:
                spatial = [field_metrics(lo,hi,s) for s in STAGES]
                peaks = [list(map(int,np.unravel_index(
                         np.argmax(f["6_sg_mobile"]), f["6_sg_mobile"].shape))) for f in (lo,hi)]
            records.append(dict(cohort=c,rep=r,width=width,min_iou=min(x["plume_iou"] for x in spatial),
                                pass_spatial=all(x["passes"] for x in spatial),
                                zyx_peak_cells=json.dumps(peaks),**scalar))
    pd.DataFrame(records).to_csv(out/"footprint_scan.csv",index=False)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("data",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    investigate(args.out,args.data)
