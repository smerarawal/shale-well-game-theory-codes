"""Paired CO2 layout and rate choices on the pressure-binding test geologies."""
from copy import deepcopy
from dataclasses import replace
from functools import lru_cache
from itertools import product
from pathlib import Path
import time

import numpy as np

from deep_static import TOL,safe_equilibria,write_csv
from pressure_binding_game import hard_cap_policy,load_stress
from reservoir import decisions,geology_fields,make_game,reservoir_reference
from run import dump
from static import equilibria


def site_menus(geo,fixed,alternatives=2):
    """Assign cells to the nearest baseline well and rank alternatives by local k."""
    h,w=geo["phi"].shape
    z=fixed[0][0]
    if z!=fixed[1][0] or not 0<z<h-1:
        raise ValueError("This experiment uses a common interior completion row")
    owned=[[],[]]
    for x in range(1,w-1):
        owner=min(range(2),key=lambda i:(abs(x-fixed[i][1]),i))
        if x==fixed[owner][1]:
            continue
        owned[owner].append((z,x))
    def score(site):
        return (float(np.sqrt(geo["kx_mD"][site]*geo["kz_mD"][site])),
                min(abs(site[1]-x) for _,x in fixed),-site[1])
    return tuple((fixed[i],*sorted(owned[i],key=score,reverse=True)[:alternatives]) for i in range(2))


def study(geo,sites,settings,minimum_spacing):
    menus=site_menus(geo,sites)
    game,_=make_game(geo,2,**settings)
    game.placement_rules=replace(game.placement_rules,
        candidate_cells_by_operator=tuple(frozenset(s) for s in menus),
        min_spacing_ft=minimum_spacing*geo["dx_ft"])
    start=game.initial_state(geo["phi"].shape)
    cap=settings["pressure_cap_pa"]
    q=settings["full_rate"]
    @lru_cache(None)
    def evaluate(a,b):
        _,record=game.step(deepcopy(start),geology_fields(geo),
                           decisions(start,[a[0],b[0]],[q*a[1],q*b[1]]))
        return record
    summaries={}
    details=[]
    for label,move,control in [("reference",False,False),("control_only",False,True),
                               ("placement_only",True,False),("joint",True,True)]:
        rates=(.125,.25,.5) if control else (.5,)
        actions=[[(None,0.)]+list(product(menus[i] if move else (sites[i],),rates))
                 for i in range(2)]
        shape=tuple(map(len,actions))
        u=np.zeros(shape+(2,))
        w=np.zeros(shape)
        p=np.zeros(shape)
        spacing=np.ones(shape,dtype=bool)
        profiles={}
        for profile in np.ndindex(shape):
            a,b=(actions[i][profile[i]] for i in range(2))
            if a[0] is not None and b[0] is not None and abs(a[0][1]-b[0][1])<minimum_spacing:
                spacing[profile]=False
                continue
            rec=evaluate(a,b)
            u[profile]=rec["operator_payoff_by_operator"]
            w[profile]=rec["project_resource_welfare"]
            p[profile]=rec["pressure_max_pa"]
            mass=np.asarray(rec["storage_accepted_kg_by_operator"])
            profiles[profile]=dict(arm=label,profile=profile,sites=(a[0],b[0]),
                rates_fraction=(a[1],b[1]),peak_mpa=p[profile]/1e6,welfare=w[profile],
                mass_0=float(mass[0]),mass_1=float(mass[1]),mass_kg=float(mass.sum()),
                private_0=u[profile+(0,)],private_1=u[profile+(1,)],
                under_cap=bool(p[profile]<=cap))
        feasible=spacing & (p<=cap)
        ordinary=safe_equilibria(u,spacing,TOL)
        gne=safe_equilibria(u,feasible,TOL)
        under=[key for key,row in profiles.items() if row["under_cap"]]
        def rank(key):
            # Prefer throughput, then lower peak, then a deterministic profile.
            return (w[key],profiles[key]["mass_kg"],-p[key],tuple(-x for x in key))
        best=max(under,key=rank)
        unrestricted=max(profiles,key=rank)
        near_frontier=set()
        max_mass=-1.
        for key in sorted(profiles,key=lambda k:(p[k],-profiles[k]["mass_kg"])):
            mass=profiles[key]["mass_kg"]
            if mass>max_mass+TOL:
                near_frontier.add(key)
                max_mass=mass
        for key,row in profiles.items():
            row.update(on_pressure_mass_frontier=key in near_frontier,
                       ordinary_nash=key in ordinary,cap_feasible_nash=key in gne)
        details.extend(profiles.values())
        summaries[label]=dict(planner=profiles[unrestricted],capped=profiles[best],
            above_cap_ordinary_count=sum(p[key]>cap for key in ordinary),
            ordinary_nash=[profiles[key] for key in ordinary],
            cap_nash=[profiles[key] for key in gne],
            best_gne_gap=w[best]-max(w[key] for key in gne) if gne else None,
            worst_gne_gap=w[best]-min(w[key] for key in gne) if gne else None)
    interaction={}
    for metric in ("mass_kg","welfare","mass_0","mass_1"):
        y={arm:v["capped"][metric] for arm,v in summaries.items()}
        interaction[metric]=y["joint"]-y["placement_only"]-y["control_only"]+y["reference"]
    return menus,summaries,interaction,details,evaluate.cache_info().misses


def persistence(geo,layout,settings,horizon=3):
    model,root=reservoir_reference(geo,settings,horizon,fractions=(0.,.125,.25,.5),
        accrue_credit=True,fixed_sites=layout)
    value,policy=hard_cap_policy(model,settings["pressure_cap_pa"])
    optimum=value(root,horizon)[0]
    if not np.isfinite(optimum):
        return dict(feasible=False)
    state=root
    mass=np.zeros(2)
    pressure=0.
    history=[]
    for stage in range(horizon):
        actions=tuple(int(np.argmax(a)) for a in policy(state,horizon-stage))
        state,_,info=model.transition(state,actions)
        mass+=np.asarray(info["mass_by_operator"])
        pressure=max(pressure,info["pressure_pa"])
        history.append(dict(stage=stage+1,rates_fraction=tuple(model.actions[i] for i in actions),
                            pressure_mpa=info["pressure_pa"]/1e6,
                            mass_kg=info["mass_kg"],mass_by_operator=info["mass_by_operator"]))
    if pressure>settings["pressure_cap_pa"]:
        raise RuntimeError("Planner rollout exceeded its declared cap")
    return dict(feasible=True,welfare=optimum,mass_0=mass[0],mass_1=mass[1],
                mass_kg=float(mass.sum()),peak_mpa=pressure/1e6,history=history,
                full_solver_transitions=model.transition.cache_info().misses)


def run_placement(archive,out,ids=(241042,2141027),run_two_stage=True):
    spec,geologies=load_stress(archive,ids)
    settings=dict(stage_days=spec["days"],full_rate=spec["q"],capacity_fraction=spec["capacity_fraction"],
                  dispatch_rule="proportional",pressure_damage=spec["damage_per_mpa2"]/1e12,
                  pressure_cap_pa=spec["cap_pa"],min_spacing_ft=0.,
                  solver_parameters=dict(solubility_kg_m3=spec["solubility"],
                     dissolution_rate_s=spec["dissolution"],land_coefficient=spec["land"],
                     max_dt_days=spec["max_dt"],max_steps=spec["max_steps"]))
    out.mkdir(exist_ok=True,parents=True)
    dump(out/"placement_settings.json",dict(ids=ids,settings=settings,
          spacing_cells=spec["spacing"],rates_fraction=[0,.125,.25,.5],
          sites="two additional permeability-ranked cells within each nearest-baseline territory",
          rollout="two-stage exact control at fixed baseline or selected static layout" if run_two_stage else None))
    rows=[]
    interactions=[]
    for geo,baseline in geologies:
        t=time.monotonic()
        gid=geo["geology_seed"]
        menus,summaries,interaction,details,count=study(geo,baseline,settings,int(spec["spacing"]))
        for name,a in summaries.items():
            row=a["capped"]
            rows.append(dict(cohort=geo["cohort"],geology=gid,arm=name,sites=row["sites"],
                rates=row["rates_fraction"],peak_mpa=row["peak_mpa"],welfare=row["welfare"],
                mass_0=row["mass_0"],mass_1=row["mass_1"],mass_kg=row["mass_kg"],
                ordinary_nash_count=len(a["ordinary_nash"]),above_cap_ordinary_count=a["above_cap_ordinary_count"],
                cap_nash_count=len(a["cap_nash"]),best_gne_gap=a["best_gne_gap"],worst_gne_gap=a["worst_gne_gap"]))
        interactions.append(dict(geology=gid,cohort=geo["cohort"],**interaction))
        write_csv(out/"placement_summary.csv",rows)
        write_csv(out/"placement_interaction.csv",interactions)
        write_csv(out/f"profiles_{gid}.csv",details)
        payload=dict(baseline=baseline,candidates=menus,summaries=summaries,
                     physical_calls=count,elapsed_s=time.monotonic()-t)
        dump(out/f"placement_{gid}.json",payload)
        print(f"{geo['cohort']} {gid}: {count} stage-one full solver calls in {time.monotonic()-t:.1f} seconds",
              flush=True)
        if run_two_stage:
            target=tuple(s if s is not None else baseline[i] for i,s in enumerate(summaries["joint"]["capped"]["sites"]))
            p0=persistence(geo,baseline,settings,2)
            p1=p0 if target==baseline else persistence(geo,target,settings,2)
            dump(out/f"two_stage_{gid}.json",dict(baseline_layout=baseline,joint_selected_layout=target,
                                                  baseline=p0,selected=p1))
            print(f"{gid}: two-stage placement transfer complete",flush=True)
    return rows
