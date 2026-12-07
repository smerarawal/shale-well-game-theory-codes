"""Matched pressure-binding institutional comparison on fixed stress layouts."""
from csv import DictReader
from functools import lru_cache
from io import BytesIO,StringIO
from pathlib import Path
from zipfile import ZipFile
import json
import time

import numpy as np

from deep_dynamic import summarize_path,with_charge
from deep_static import TOL,write_csv
from dynamic import audit,solve
from reservoir import reservoir_reference
from run import dump


def load_stress(archive,ids):
    with ZipFile(archive) as z:
        names={Path(n).name:n for n in z.namelist() if not n.endswith("/")}
        def read(name):
            return z.read(names[name])
        spec=json.loads(read("scenario.json"))
        geologies=[]
        for cohort in ("challenging","upper_ness"):
            menus=DictReader(StringIO(read(f"action_menu_test_{cohort}.csv").decode("utf-8-sig")))
            first={}
            for row in menus:
                if row["policy"]=="surrogate_topk" and int(row["stage"])==1:
                    first.setdefault(int(row["geology"]),row)
            with np.load(BytesIO(read(f"solver_paths_test_{cohort}.npz")),allow_pickle=False) as pack:
                for gid in ids:
                    if gid not in first:
                        continue
                    hits=np.flatnonzero(pack["geology_seed"]==gid)
                    if not len(hits):
                        raise ValueError(f"Missing solver geometry for {gid}")
                    j=hits[0]
                    row=first[gid]
                    geo={k:np.array(pack[k][j],copy=True) for k in ("kx_mD","kz_mD","phi")}
                    geo.update({k:float(pack[k][j]) for k in ("dx_ft","dy_ft","dz_ft")})
                    geo.update(cohort=cohort,geology_seed=gid)
                    sites=tuple((int(row[f"site_{i}_z"]),int(row[f"site_{i}_x"])) for i in range(2))
                    geologies.append((geo,sites))
    if len(geologies)!=len(set(ids)):
        raise ValueError("One or more requested stress geologies are absent")
    return spec,geologies


def hard_cap_policy(game,cap):
    """Exact capped welfare optimum on the finite horizon and declared menu."""
    @lru_cache(None)
    def value(state,remaining):
        if not remaining:
            return 0.,None
        choices=[]
        for p in game.profiles:
            follow,_,info=game.transition(state,p)
            if info["pressure_pa"]<=cap:
                child,_=value(follow,remaining-1)
                if np.isfinite(child):
                    choices.append((info["welfare"]+game.discount*child,-info["pressure_pa"],p))
        if choices:
            best=max(choices)
            return best[0],best[2]
        # Define continued play after an off-policy unreachable-cap state.
        # This fallback is only used to value deviations; root viability is checked.
        return -np.inf,(0,0)
    eye=np.eye(len(game.actions))
    def policy(state,remaining):
        p=value(state,remaining)[1]
        return eye[p[0]],eye[p[1]]
    return value,policy


def run_pressure_binding(archive,out,ids=(241042,2141027),horizon=3,menu=(0.,.5),charges=(.5,1.,2.)):
    if not 1<=horizon<=3 or tuple(menu)!=tuple(sorted(set(menu))) or menu[0]!=0 or not 2<=len(menu)<=3 or menu[-1]>1:
        raise ValueError("Use 1–3 stages and 2–3 increasing rate fractions starting with shut-in")
    spec,geologies=load_stress(archive,ids)
    cap=float(spec["cap_pa"])
    settings=dict(stage_days=spec["days"],full_rate=spec["q"],capacity_fraction=spec["capacity_fraction"],
                  dispatch_rule="proportional",pressure_damage=spec["damage_per_mpa2"]/1e12,
                  pressure_cap_pa=cap,min_spacing_ft=0.,
                  solver_parameters=dict(solubility_kg_m3=spec["solubility"],
                     dissolution_rate_s=spec["dissolution"],land_coefficient=spec["land"],
                     max_dt_days=spec["max_dt"],max_steps=spec["max_steps"]))
    out.mkdir(parents=True,exist_ok=True)
    dump(out/"scenario.json",dict(ids=ids,horizon=horizon,rate_fractions=menu,
          extra_charge_per_mpa2=charges,settings=settings,
          credit_accounting="discount-equivalent terminal storage credit accrued per stage"))
    summary=[]
    stage1=[]
    for geo,sites in geologies:
        tick=time.monotonic()
        game,root=reservoir_reference(geo,settings,horizon,fractions=menu,
                                     accrue_credit=True,fixed_sites=sites)
        gid=geo["geology_seed"]
        for p in game.profiles:
            _,payoffs,info=game.transition(root,p)
            stage1.append(dict(geology=gid,cohort=geo["cohort"],sites=sites,profile=p,
                rates_fraction=tuple(menu[a] for a in p),pressure_mpa=info["pressure_pa"]/1e6,
                above_cap=info["pressure_pa"]>cap,injected_kg=info["mass_kg"],
                private_0=payoffs[0],private_1=payoffs[1],resource_welfare=info["welfare"]))
        details={}
        for label,current in [("ordinary_nash",game)]+[(f"pressure_charge_{x:g}",with_charge(game,cap,x)) for x in charges]:
            policy,table=solve(current,root,"payoff",TOL)
            result=audit(current,root,policy,include_off_path=True,two_stage=True)
            if result["maximum_one_shot"]>10*TOL:
                raise RuntimeError(f"Backwards induction failed deviation audit for {gid}/{label}")
            row=dict(geology=gid,cohort=geo["cohort"],policy=label,sites=sites,
                     **summarize_path(current,result,cap),one_shot_gain=result["maximum_on_path"],
                     off_path_included=True,all_state_gain=result["maximum_one_shot"],
                     block2_gain=result["maximum_two_stage"],audited_states=len(result["states"]),
                     root_equilibrium_candidates=len(table[(root,horizon)]["equilibria"]))
            details[label]=dict(summary=row,audit=result)
            summary.append(row)
        value,policy=hard_cap_policy(game,cap)
        feasible_welfare=value(root,horizon)[0]
        if not np.isfinite(feasible_welfare):
            raise RuntimeError(f"No cap-feasible trajectory for {gid}")
        result=audit(game,root,policy,include_off_path=False,two_stage=True)
        metrics=summarize_path(game,result,cap)
        if abs(metrics["welfare"]-feasible_welfare)>1e-7 or metrics["breach_probability"]>TOL:
            raise RuntimeError(f"Capped path did not reproduce the planner value for {gid}")
        row=dict(geology=gid,cohort=geo["cohort"],policy="exact_hard_cap_coordinator",sites=sites,
            **metrics,one_shot_gain=result["maximum_on_path"],off_path_included=False,all_state_gain=None,
            block2_gain=result["maximum_two_stage"],audited_states=len(result["states"]),
            root_equilibrium_candidates=None)
        details["exact_hard_cap_coordinator"]=dict(summary=row,audit=result)
        summary.append(row)
        dump(out/f"case_{gid}.json",details)
        write_csv(out/"pressure_binding_summary.csv",summary)
        write_csv(out/"stage1_profiles.csv",stage1)
        print(f"Completed {geo['cohort']} {gid}: {game.transition.cache_info().misses} full solver transitions; "
              f"{time.monotonic()-tick:.1f} seconds",flush=True)
    return summary
