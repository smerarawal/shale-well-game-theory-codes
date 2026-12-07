"""Matched solver-verified scaling retest with exact finite-menu references."""
from itertools import product
from pathlib import Path
from time import perf_counter
import json

import numpy as np
import pandas as pd

from co2_xz_solver import CO2XZConfig,CO2XZSolver,initial_state
from decision import SolverOutcome,decide
from shortlist import settings


TOL=1e-8


def well_layout(shape,operators,wells_per_operator,layout,spacing):
    """Use one synthetic completion row. Layouts preserve counts and separation."""
    nz,nx=shape
    cells=np.arange(1,nx-1)
    spacing=max(1,spacing)
    count=operators*wells_per_operator
    span=(count-1)*spacing
    if span>=len(cells):
        raise ValueError("Requested wells and spacing cannot fit the internal well row")
    if layout=="spread":
        xs=np.rint(np.linspace(cells[0],cells[-1],count)).astype(int)
    elif layout=="clustered":
        start=int((cells[0]+cells[-1]-span)//2)
        xs=start+np.arange(count)*spacing
    else:
        raise ValueError(f"Unknown layout {layout}")
    if np.min(np.diff(xs),initial=nx)<spacing:
        raise ValueError("Generated cells fail the spacing requirement")
    # Interleave ownership so two-well operators have comparable access to the row.
    return tuple(tuple((nz-2,int(x)) for x in xs[i::operators]) for i in range(operators))


def make_case(geo,operators,wells_per_operator,layout,spec,positive_rate,pipe_multiple):
    sites=well_layout(geo["phi"].shape,operators,wells_per_operator,layout,spec["spacing"])
    shape=geo["phi"].shape
    actions=np.asarray(list(product((0,1),repeat=operators)),dtype=int)
    requested=actions.astype(float)*(positive_rate*spec["q"])
    total=requested.sum(axis=1)
    scale=np.divide(pipe_multiple*spec["q"],total,out=np.ones_like(total),where=total>0)
    realized=requested*np.minimum(scale,1.)[:,None]
    rates=np.zeros((len(actions),*shape),dtype=np.float32)
    counts=np.zeros_like(rates)
    for i,own in enumerate(sites):
        for cell in own:
            key=(slice(None),)+cell
            rates[key]+=realized[:,i]/len(own)
            counts[key]+=realized[:,i]>0
    dims={k:float(geo[k]) for k in ("dx_ft","dy_ft","dz_ft")}
    inputs={k:np.repeat(geo[k].astype(np.float32)[None],len(actions),axis=0) for k in ("kx_mD","kz_mD","phi")}
    inputs.update({k:np.full(len(actions),v,dtype=np.float32) for k,v in dims.items()})
    inputs.update(well_rate_map=rates,well_count_map=counts)
    s=CO2XZSolver(CO2XZConfig(**dims,max_dt_s=spec["max_dt"]*86400.,
        max_steps=spec["max_steps"],solubility_kg_m3_brine=spec["solubility"],
        dissolution_rate_s_inv=spec["dissolution"],land_coefficient=spec["land"]))
    seconds=spec["days"]*86400.
    return s,seconds,inputs,actions,requested,realized,sites


def rank_pressure(model_peaks,mass,cap,damage):
    if not np.isfinite(model_peaks).all():
        raise ValueError("Surrogate predicted a non-finite peak")
    scores=mass-damage*(np.maximum(model_peaks-cap,0.)/1e6)**2
    return sorted(range(len(mass)),key=lambda j:(model_peaks[j]>cap,
        -scores[j] if model_peaks[j]<=cap else model_peaks[j],model_peaks[j],j))


def nash_sets(masses,peaks,cap,damage,players):
    """Ordinary pure Nash and Nash on the joint cap-feasible finite menu."""
    dims=(2,)*players
    total=masses.sum(axis=1)
    fractions=np.divide(masses,total[:,None],out=np.zeros_like(masses),where=total[:,None]>0)
    damage_total=damage*(np.maximum(peaks-cap,0.)/1e6)**2
    pay=(masses-fractions*damage_total[:,None]).reshape(dims+(players,))
    safe=(peaks<=cap).reshape(dims)
    pure=np.ones(dims,dtype=bool)
    restricted=safe.copy()
    for i in range(players):
        own=pay[...,i]
        pure &= own.max(axis=i,keepdims=True)-own<=TOL
        best=np.where(safe,own,-np.inf).max(axis=i,keepdims=True)
        restricted &= best-own<=TOL
    return set(np.flatnonzero(pure)),set(np.flatnonzero(restricted))


def same_state_case(geo,gid,cohort,operators,wells_per_operator,layout,spec,tr,members,device,
                    stages,shortlist_size,cap,damage,positive_rate,pipe_multiple,batch_size):
    solver,seconds,inputs,actions,requests,rates,sites=make_case(
        geo,operators,wells_per_operator,layout,spec,positive_rate,pipe_multiple)
    mass_by_operator=rates*seconds*solver.cfg.rho_co2_kg_m3
    planned_mass=mass_by_operator.sum(axis=1)
    rocking=[geo[k] for k in ("kx_mD","kz_mD","phi")]
    state=initial_state(geo["phi"].shape)
    records=[]
    menus=[]
    for stage in range(stages):
        inference_start=perf_counter()
        fields={k:np.repeat(np.asarray(state[k],dtype=np.float32)[None],len(actions),axis=0)
                for k in tr.STATE_KEYS}
        pressure_delta=np.mean([tr.predict_delta(m["model"],inputs,m["stats"],m["rate_scale"],
            device,batch=batch_size,dynamic=fields)[:,0] for m in members],axis=0)
        predicted=(fields["p_pa"]+pressure_delta).max(axis=(1,2))
        order=rank_pressure(predicted,planned_mass,cap,damage)
        inference_s=perf_counter()-inference_start

        def verifier():
            archive={}
            def evaluate(j):
                wells=[(*cell,float(rates[j,i]/len(own))) for i,own in enumerate(sites)
                       for cell in own if rates[j,i]>0.]
                following,diag,_=solver.advance(*rocking,state,wells,seconds)
                peak=float(diag["pmax_pa"])
                injection=float(diag["injected_co2_kg_stage"])
                outcome=SolverOutcome(peak,injection-damage*(max(peak-cap,0.)/1e6)**2)
                archive[j]=(following,outcome,injection)
                return outcome
            return evaluate,archive

        fast_verify,fast_data=verifier()
        full_verify,full_data=verifier()
        def fast_pass():
            t=perf_counter()
            d=decide(order,min(shortlist_size,len(order)),cap,fast_verify)
            return d,perf_counter()-t
        def complete_pass():
            t=perf_counter()
            d=decide(range(len(actions)),len(actions),cap,full_verify)
            return d,perf_counter()-t
        # Both runs begin from this exact state. Alternate execution order.
        if stage%2==0:
            proposal,fast_s=fast_pass()
            oracle,oracle_s=complete_pass()
        else:
            oracle,oracle_s=complete_pass()
            proposal,fast_s=fast_pass()
        true=np.asarray([full_data[j][1].peak_pa for j in range(len(actions))])
        amount=np.asarray([full_data[j][2] for j in range(len(actions))])
        verified_mass=np.divide(mass_by_operator,planned_mass[:,None],out=np.zeros_like(mass_by_operator),
                                where=planned_mass[:,None]>0)*amount[:,None]
        if any(abs(true[j]-fast_data[j][1].peak_pa)>1e-6 for j in proposal.verified):
            raise RuntimeError("Independent calls on the same state produced different pressures")
        pure,gne=nash_sets(verified_mass,true,cap,damage,operators)
        pred_pure,pred_gne=nash_sets(mass_by_operator,predicted,cap,damage,operators)
        chosen,exact=proposal.selected,oracle.selected
        gap=(full_data[exact][1].score-fast_data[chosen][1].score
             if chosen is not None and exact is not None else np.nan)
        tol=max(1.,.01*abs(full_data[exact][1].score)) if exact is not None else np.nan
        common=dict(cohort=cohort,geology=gid,operators=operators,wells_per_operator=wells_per_operator,
                    wells=operators*wells_per_operator,layout=layout,stage=stage+1)
        records.append(dict(**common,menu_size=len(actions),
            selected_action=chosen,oracle_action=exact,
            exact_match=chosen is not None and chosen==exact,
            near_optimal=bool(np.isfinite(gap) and gap<=tol),
            chosen_feasible=chosen is not None,oracle_feasible=exact is not None,
            feasible_regret=gap,decision=proposal.reason,fallback=proposal.fallback,
            verified_calls=len(proposal.verified),full_menu_calls=len(oracle.verified),
            inference_s=inference_s,verified_solver_s=fast_s,verified_total_s=inference_s+fast_s,
            full_solver_s=oracle_s,selected_peak_mpa=fast_data[chosen][1].peak_pa/1e6 if chosen is not None else None,
            selected_mass_kg=fast_data[chosen][2] if chosen is not None else None,
            near_cap_actions=int((np.abs(true-cap)<=1e6).sum()),breaching_actions=int((true>cap).sum()),
            false_safe_predictions=int(((predicted<=cap)&(true>cap)).sum()),
            solver_pure=len(pure),solver_cap_nash=len(gne),surrogate_pure=len(pred_pure),
            surrogate_cap_nash=len(pred_gne),matched_pure=len(pure & pred_pure),
            matched_cap_nash=len(gne & pred_gne),pure_sets_equal=pure==pred_pure,
            cap_nash_sets_equal=gne==pred_gne,maximum_active_wells=int(inputs["well_count_map"].sum(axis=(1,2)).max())))
        rank_ids={j:i+1 for i,j in enumerate(order)}
        for j in range(len(actions)):
            menus.append(dict(**common,action=j,requested_rate_m3_s=requests[j].tolist(),
                realized_rate_m3_s=rates[j].tolist(),rank=rank_ids[j],solver_peak_mpa=true[j]/1e6,
                neural_peak_mpa=predicted[j]/1e6,solver_mass_kg=amount[j],in_shortlist=j in proposal.shortlist,
                solver_pure=j in pure,solver_cap_nash=j in gne,
                surrogate_pure=j in pred_pure,surrogate_cap_nash=j in pred_gne))
        if chosen is None:
            break
        state=fast_data[chosen][0]
    return records,menus,sites


def geology_rows(tr,data_dir,cohorts,per_cohort,exclude,seed):
    for offset,cohort in enumerate(cohorts):
        data=tr.load_cohort(data_dir,"test",cohort)
        ids=sorted(set(map(int,data["geology_seed"]))-set(exclude))
        if len(ids)<per_cohort:
            raise ValueError(f"Only {len(ids)} eligible test seeds for {cohort}")
        chose=np.random.default_rng(seed+offset).choice(ids,per_cohort,replace=False)
        for gid in sorted(chose):
            i=np.flatnonzero((data["geology_seed"]==gid)&(data["stage_index"]==0))[0]
            yield cohort,int(gid),{k:np.asarray(data[k][i],dtype=float)
                                  for k in ("phi","kx_mD","kz_mD","dx_ft","dy_ft","dz_ft")}


def run(data_dir,out,config,tr,members,device,cohorts=("friendly","challenging","upper_ness"),
        per_cohort=1,operators=(2,4,8),well_counts=(1,2),layouts=("spread","clustered"),
        max_wells=8,stages=2,shortlist_size=3,cap=5e6,damage=1.,positive_rate=.5,
        pipe_multiple=2.,batch_size=32,exclude=(41050,241001,241041,241042,241049,2141000,2141027,2141036,2141045)):
    if per_cohort<1 or not 1<=stages<=6 or not 0<positive_rate<=1 or pipe_multiple<=0 or batch_size<1:
        raise ValueError("Invalid sampling, horizon, rate, capacity, or batch size")
    if any(n not in (2,4,8) for n in operators) or any(n<1 for n in well_counts):
        raise ValueError("Use 2, 4, or 8 operators and positive well counts")
    if shortlist_size<1:
        raise ValueError("Use a positive shortlist size")
    spec=settings(config)
    out.mkdir(parents=True,exist_ok=True)
    tick=perf_counter()
    rows=[]
    cells=[]
    failures=[]
    sampled=list(geology_rows(tr,data_dir,cohorts,per_cohort,exclude,1207))
    grid=[(n,w,layout) for n,w,layout in product(operators,well_counts,layouts) if n*w<=max_wells]
    if not grid:
        raise ValueError("Configured maximum wells excludes every comparison")
    count_plan=sum(2**n*stages for n,w,layout in grid)*len(sampled)
    metadata=dict(split="retrospective test",cohort_geology=[(c,g) for c,g,_ in sampled],
                  excluded_previously_used_ids=list(exclude),grid=grid,solver=spec,
                  estimated_full_menu_calls=count_plan,horizon=stages,cap_pa=cap,positive_rate_fraction=positive_rate,
                  field_pipeline_multiple_of_rate=pipe_multiple,damage_per_mpa2=damage,shortlist=shortlist_size,
                  nash="finite one-stage private payoffs including allocated pressure damage",
                  scope="same settings and geography, oracle on verified policy states, binary requested rates")
    (out/"scenario.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    print(f"{len(sampled)*len(grid)} matched layout cases, up to {count_plan} full-menu solver calls",flush=True)
    for cohort,gid,geo in sampled:
        for n,w,layout in grid:
            try:
                case,menu,sites=same_state_case(geo,gid,cohort,n,w,layout,spec,tr,members,device,
                        stages,shortlist_size,cap,damage,positive_rate,pipe_multiple,batch_size)
            except (FloatingPointError,RuntimeError) as error:
                failures.append(dict(cohort=cohort,geology=gid,operators=n,wells_per_operator=w,
                                     layout=layout,error=str(error)))
                pd.DataFrame(failures).to_csv(out/"incomplete_cases.csv",index=False)
                print(f"Incomplete {gid} n{n} w{w} {layout}: {error}",flush=True)
                continue
            rows.extend(case)
            cells.append(dict(cohort=cohort,geology=gid,operators=n,wells_per_operator=w,
                              layout=layout,sites=sites))
            slug=f"{gid}_n{n}_w{w}_{layout}"
            pd.DataFrame(menu).to_csv(out/f"action_menu_{slug}.csv",index=False)
            pd.DataFrame(rows).to_csv(out/"state_results.csv",index=False)
            print(f"{slug}: {len(case)} stages, {sum(r['verified_calls'] for r in case)} verified and "
                  f"{sum(r['full_menu_calls'] for r in case)} full calls; elapsed {(perf_counter()-tick)/60:.1f} min",
                  flush=True)
    with (out/"layouts.json").open("w",encoding="utf-8") as file:
        json.dump(cells,file,indent=2)
    metadata.update(completed_cases=len(cells),incomplete_cases=len(failures))
    (out/"scenario.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    if not rows:
        raise RuntimeError("No completed cases. See incomplete_cases.csv")
    data=pd.DataFrame(rows)
    group=data.groupby(["operators","wells_per_operator","layout","cohort"])
    summary=group.agg(geologies=("geology","nunique"),states=("stage","size"),
        oracle_feasible_states=("oracle_feasible","sum"),exact_matches=("exact_match","sum"),
        near_optimal_states=("near_optimal","sum"),fallbacks=("fallback","sum"),
        full_calls=("full_menu_calls","sum"),verified_calls=("verified_calls","sum"),
        avg_feasible_regret=("feasible_regret","mean"),full_s=("full_solver_s","sum"),
        verified_s=("verified_total_s","sum"),near_cap_actions=("near_cap_actions","sum"),
        breaches=("breaching_actions","sum"),action_false_safes=("false_safe_predictions","sum"),
        pure_set_matches=("pure_sets_equal","sum"),cap_nash_set_matches=("cap_nash_sets_equal","sum")).reset_index()
    summary["solver_call_reduction"]=1-summary.verified_calls/summary.full_calls
    summary["measured_time_ratio"]=summary.full_s/summary.verified_s
    summary.to_csv(out/"scaling_summary.csv",index=False)
    return summary
