"""Keep the Phase 4C gate and diagnose late-stage differences at fixed grid."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from phase4b_analysis import compare
from phase4c_analysis import field_metrics
from phase4c_nested_plume import plume_overlap, restrict
from plume_12ft_run import STAGES, write_json


def summarize(out, jobs, grids, source_id):
    planned = {(c,r,n,m) for c,r,n,m in jobs}
    records, fields, temporal = {}, [], []
    for c,r,n,m in sorted(planned):
        tag = out/f"{c}-{r}-{n}-{m}"
        meta, array = tag.with_suffix(".json"),tag.with_suffix(".npz")
        if meta.exists() and array.exists():
            row = json.loads(meta.read_text())
            if row["design"]["source_id"] != source_id:
                raise ValueError(f"Unexpected checkpoint revision at {tag}")
            records[c,r,n,m] = (row,array)
    for c,r,m in sorted({(c,r,m) for c,r,_,m in planned}):
        keys = [(c,r,n,m) for n in grids]
        if not all(k in records for k in keys):
            continue
        (lo,lp),(hi,hp) = [records[k] for k in keys]
        if lo["design"]["parent_id"] != hi["design"]["parent_id"]:
            raise ValueError("Nested grids are from different geologies")
        scalar = compare(lo["summary"],hi["summary"])
        for stage in STAGES:
            with np.load(lp) as a,np.load(hp) as b:
                row = field_metrics(a,b,stage)
                low,high = (v[f"{stage}_sg_mobile"]+v[f"{stage}_sg_trapped"] for v in (a,b))
            fields.append(dict(cohort=c,rep=r,mode=m,stage=stage,days=stage*30,
                               native_iou=plume_overlap(low,restrict(high),.01),**row,
                               **{f"scalar_{k}":v for k,v in scalar.items()}))
    for (c,r,n,m),(b,bp) in records.items():
        daily = (c,r,n,"daily")
        if m=="daily" or daily not in records:
            continue
        a,ap = records[daily]
        with np.load(ap) as left,np.load(bp) as right:
            for stage in STAGES:
                temporal.append(dict(cohort=c,rep=r,grid=n,mode=m,stage=stage,
                                     **field_metrics(left,right,stage)))
    table = pd.DataFrame(fields)
    table.to_csv(out/"nested_metrics.csv",index=False)
    pd.DataFrame(temporal).to_csv(out/"same_grid_timestep.csv",index=False)
    labels = []
    if not table.empty:
        for (c,r,m),g in table.groupby(["cohort","rep","mode"]):
            # Stage seven is extra visibility between the original recorded stages.
            original = g[g.stage.isin((1,3,6,8))]
            labels.append(dict(cohort=c,rep=r,mode=m,
                               original_gate=bool(original.passes.all() and original.scalar_passes.all()),
                               passes_stage_7=bool(g[g.stage==7].passes.all()),
                               worst_late_iou=float(g[g.stage>=6].plume_iou.min())))
    pd.DataFrame(labels).to_csv(out/"profile_summary.csv",index=False)
    complete = len(records)==len(planned)
    write_json(out/"run_status.json",dict(completed_profiles=len(records),planned_profiles=len(planned),
                                        complete=complete,bulk_training_approved=False,
                                        screening_only=grids != [24,48]))
    return table,pd.DataFrame(labels)
