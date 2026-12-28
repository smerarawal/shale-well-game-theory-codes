"""Phase 4C comparisons, exhaustive restricted games and label eligibility."""
import argparse
import json
from itertools import product
from math import lcm
from pathlib import Path

import numpy as np
import pandas as pd

from phase4_analysis import solve, separation
from phase4b_analysis import compare
from phase4b_replay import utility, recommendations
from phase4c_study import ACTIONS, DIFFUSIVITY, FAILURES, case_path

MENU = list(product(ACTIONS, repeat=2))
CAP = .35 + 1e-10
STAGES = (1, 3, 6, 8)
FIELD_LIMITS = dict(pressure_rmse_mpa=.01, mobile_rmse=.02,
                    trapped_rmse=.02, dissolved_rmse_kg_m3=1.5, plume_iou=.9)


def common(field, n):
    repeat = n // len(field)
    for axis in range(3):
        field = field.repeat(repeat, axis=axis)
    return field


def field_metrics(lo, hi, stage):
    def arrays(key):
        a, b = lo[f"{stage}_{key}"], hi[f"{stage}_{key}"]
        n = lcm(len(a), len(b))
        return common(a, n), common(b, n)
    def rmse(key):
        a, b = arrays(key)
        return float(np.sqrt(np.mean((a - b)**2)))
    a, b = arrays("sg_mobile")
    c, d = arrays("sg_trapped")
    pa, pb = a + c >= .01, b + d >= .01
    union = np.count_nonzero(pa | pb)
    values = dict(pressure_rmse_mpa=rmse("pressure_mpa"), mobile_rmse=rmse("sg_mobile"),
                  trapped_rmse=rmse("sg_trapped"), dissolved_rmse_kg_m3=rmse("c_dissolved_kg_m3"),
                  plume_iou=np.count_nonzero(pa & pb) / union if union else 1.)
    values["passes"] = (values["plume_iou"] >= FIELD_LIMITS["plume_iou"] and
                        all(values[key] <= FIELD_LIMITS[key] for key in FIELD_LIMITS if key != "plume_iou"))
    return values


def game_rows(cohort, rep, tables, original):
    shape = len(ACTIONS), len(ACTIONS)
    for n, table in tables.items():
        ua, ub = np.array([utility(table[p]) for p in MENU]).T.reshape(2, *shape)
        peak = np.array([table[p]["peak"] for p in MENU]).reshape(shape)
        spacing = np.array([separation(*p) for p in MENU]).reshape(shape)
        for rule, cap in (("open", np.inf), ("screen", CAP)):
            allowed = (spacing >= 20) & (peak <= cap)
            nash, planner, gain = solve(ua, ub, allowed)
            old = original[original.rule == rule].iloc[0]
            prior_nash, prior_planner = [set(json.loads(old[role+"_profiles"]))
                                        for role in ("nash","planner")]
            ne = {"|".join(p) for p, yes in zip(MENU, nash.ravel()) if yes}
            pl = {"|".join(p) for p, yes in zip(MENU, planner.ravel()) if yes}
            profiles = []
            for index, p in enumerate(MENU):
                i, j = divmod(index, len(ACTIONS))
                profiles.append(dict(cohort=cohort, rep=rep, n=n, rule=rule, pair="|".join(p),
                                     allowed=allowed[i,j], peak=peak[i,j], nash=nash[i,j],
                                     planner=planner[i,j], max_gain=gain[i,j],
                                     payoff_a=ua[i,j], payoff_b=ub[i,j]))
            yield dict(cohort=cohort, rep=rep, n=n, rule=rule, nash=len(ne), planner=len(pl),
                       nash_ids=json.dumps(sorted(ne)), planner_ids=json.dumps(sorted(pl)),
                       original_nash=len(prior_nash), retained_nash=len(ne & prior_nash),
                       original_planner=len(prior_planner), retained_planner=len(pl & prior_planner),
                       welfare=(ua+ub)[planner].max()), profiles


def run(prior, out):
    original = pd.read_csv(prior / "games.csv").query("scenario == 'base' and economics == 'central'")
    picks = recommendations(original)
    folder = out / "profiles"
    def read(c,r,n,p,width=1.,dt=1.,diffusion=DIFFUSIVITY):
        path = case_path(folder,c,r,n,width,dt,diffusion,p)
        profile = json.loads(path.read_text())
        if (profile["A"],profile["B"]) != p:
            raise ValueError(f"Profile mismatch at {path}")
        return profile, path.with_suffix(".npz")

    scalars, fields, games, deviations, diagnosis = [], [], [], [], []
    for (c, r), selected in sorted(picks.items()):
        tables = {n: {p: read(c,r,n,p)[0] for p in MENU} for n in (12,16)}
        for game, rows in game_rows(c,r,tables,original[(original.cohort==c)&(original.rep==r)]):
            games.append(game)
            deviations.extend(rows)
        for p in sorted(selected):
            profiles = {n: read(c,r,n,p) for n in (12,16,24)}
            for a,b in ((12,16),(12,24),(16,24)):
                info = dict(cohort=c, rep=r, pair="|".join(p), lo=a, hi=b)
                scalar = compare(profiles[a][0], profiles[b][0])
                with np.load(profiles[a][1]) as lo, np.load(profiles[b][1]) as hi:
                    field_rows = [dict(**info,stage=s,**field_metrics(lo,hi,s)) for s in STAGES]
                fields.extend(field_rows)
                scalars.append(dict(**info,**scalar,eligible=scalar["passes"] and
                                    all(row["passes"] for row in field_rows)))
        if (c,r) in FAILURES:
            p = FAILURES[c,r]
            for width, dt, diffusion in product((.5,1.),(.5,1.),(0.,DIFFUSIVITY)):
                for a,b in ((12,16),(16,24)):
                    lo,_ = read(c,r,a,p,width,dt,diffusion)
                    hi,_ = read(c,r,b,p,width,dt,diffusion)
                    diagnosis.append(dict(cohort=c,rep=r,pair="|".join(p),lo=a,hi=b,width=width,
                                          dt=dt,diffusion=diffusion,**compare(lo,hi)))

    for name, records in dict(scalar=scalars,spatial=fields,games=games,
                              game_profiles=deviations,failure_diagnosis=diagnosis).items():
        pd.DataFrame(records).to_csv(out / f"{name}.csv", index=False)
    for name, records in (("scalar",scalars),("spatial",fields)):
        data = pd.DataFrame(records)
        print(name, data.groupby(["lo","hi"]).passes.agg(["sum","size"]).to_string())
    summaries = pd.DataFrame(games)
    lo = summaries[summaries.n == 12].set_index(["cohort","rep","rule"])
    hi = summaries[summaries.n == 16].set_index(["cohort","rep","rule"])
    decisions = pd.DataFrame(dict(same_nash_set=lo.nash_ids.eq(hi.nash_ids),
                                  same_planner_set=lo.planner_ids.eq(hi.planner_ids),
                                  welfare_change=hi.welfare-lo.welfare))
    decisions.to_csv(out/"game_grid_agreement.csv")
    data = pd.DataFrame(scalars)
    print("Combined", data.groupby(["lo","hi"]).eligible.agg(["sum","size"]).to_string())
    eligibility = {f"{a} vs 24": int(data[(data.lo==a)&(data.hi==24)].eligible.sum()) for a in (12,16)}
    decision = dict(diffusivity_m2_s=DIFFUSIVITY, width_ft=[120,60,12], max_dt_days=1,
                    n_profiles=len(data[data.hi==24])//2, spatial_thresholds=FIELD_LIMITS,
                    scalar_thresholds=dict(screen_mpa=.35, peak_pressure_difference_mpa=.01,
                                           relative_delivery_difference_pct=2,
                                           dissolved_share_difference_pp=5,
                                           peak_mobile_difference=.02),
                    profile_pass_counts=eligibility, general_training_approved=False,
                    reference_grid=24, units={"pressure":"MPa buildup","concentration":"kg/m³ brine"},
                    snapshot_stages=STAGES)
    (out / "label_config.json").write_text(json.dumps(decision, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prior",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    run(args.prior,args.out)
