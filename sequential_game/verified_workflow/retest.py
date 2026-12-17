"""Matched solver-verified scaling retest with exact finite-menu references."""
from itertools import product
from pathlib import Path
from time import perf_counter
import json
import hashlib

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_distribution

from co2_xz_solver import CO2XZConfig,CO2XZSolver,initial_state
from decision import SolverOutcome,decide
from adaptive_policy import adaptive_decide,fit_pressure_margins,PressureMargins
from shortlist import settings


TOL=1e-8
DEFAULT_TEST_EXCLUSIONS=(41050,241001,241041,241042,241049,2141000,2141027,2141036,2141045)


def geology_descriptor(geo):
    """Compact, interpretable descriptors used by the geology support guard."""
    values={}
    for key in ("kx_mD","kz_mD"):
        logk=np.log10(np.maximum(np.asarray(geo[key],dtype=float),1e-12))
        for tag,q in (("p05",5),("p50",50),("p95",95)):
            values[f"log10_{key}_{tag}"]=float(np.percentile(logk,q))
        values[f"log10_{key}_std"]=float(np.std(logk))
    phi=np.asarray(geo["phi"],dtype=float)
    values.update(phi_mean=float(phi.mean()),phi_std=float(phi.std()),
        phi_p05=float(np.percentile(phi,5)),phi_p95=float(np.percentile(phi,95)))
    return values


def outside_calibration_support(geo,cohort,support):
    """Return true when any geology descriptor leaves observed validation bounds."""
    if support is None or cohort not in support:
        return True
    descriptor=geology_descriptor(geo)
    bounds=support[cohort]
    return any(name not in bounds or value<bounds[name][0] or value>bounds[name][1]
               for name,value in descriptor.items())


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


def predicted_successor_state(predicted_states,action,previous_state,duration_s,injected_mass_kg):
    """Complete a surrogate-predicted field state with known solver bookkeeping.

    The learned model predicts the five spatial fields in STATE_KEYS. It does
    not predict elapsed time or cumulative injected mass; both follow exactly
    from the selected action's configured schedule.
    """
    successor={key:np.asarray(value[action]).copy() for key,value in predicted_states.items()}
    successor["time_s"]=float(previous_state["time_s"]+duration_s)
    successor["injected_co2_kg"]=float(previous_state["injected_co2_kg"]+injected_mass_kg)
    return successor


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
                    stages,shortlist_size,cap,damage,positive_rate,pipe_multiple,batch_size,
                    adaptive_margins=None,adaptive_support=None,
                    adaptive_solver_budget_fraction=.15,adaptive_min_solver_calls=2,
                    adaptive_hard_solver_budget_fraction=None,
                    adaptive_pressure_tie_tolerance_pa=50_000.,
                    adaptive_max_pressure_tie_checks=2):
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
        member_deltas=[tr.predict_delta(m["model"],inputs,m["stats"],m["rate_scale"],
            device,batch=batch_size,dynamic=fields) for m in members]
        member_peaks=np.stack([(fields["p_pa"]+delta[:,0]).max(axis=(1,2))
                               for delta in member_deltas])
        ensemble_spread=np.std(member_peaks,axis=0)
        mean_delta=np.mean(member_deltas,axis=0,dtype=np.float32)
        predicted_states=tr._to_states(inputs,mean_delta,dynamic=fields)
        predicted=predicted_states["p_pa"].max(axis=(1,2))
        order=rank_pressure(predicted,planned_mass,cap,damage)
        inference_s=perf_counter()-inference_start

        def verifier():
            archive={}
            def evaluate(j):
                solver_start=perf_counter()
                wells=[(*cell,float(rates[j,i]/len(own))) for i,own in enumerate(sites)
                       for cell in own if rates[j,i]>0.]
                following,diag,_=solver.advance(*rocking,state,wells,seconds)
                peak=float(diag["pmax_pa"])
                injection=float(diag["injected_co2_kg_stage"])
                outcome=SolverOutcome(peak,injection-damage*(max(peak-cap,0.)/1e6)**2)
                archive[j]=(following,outcome,injection,perf_counter()-solver_start)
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
        adaptive=None
        adaptive_gap=np.nan
        adaptive_solver_s=np.nan
        if adaptive_margins is not None:
            if cohort not in adaptive_margins:
                raise ValueError(f"No validation-calibrated pressure interval for cohort {cohort}")
            mass_map={j:float(planned_mass[j]) for j in range(len(actions))}
            prediction_map={j:float(predicted[j]) for j in range(len(actions))}
            spread_map={j:float(ensemble_spread[j]) for j in range(len(actions))}
            is_ood=outside_calibration_support(geo,cohort,adaptive_support)
            bounds_used=(not is_ood and np.isfinite(adaptive_margins[cohort].q_below)
                         and np.isfinite(adaptive_margins[cohort].q_above))
            solver_budget=min(len(actions),max(adaptive_min_solver_calls,
                int(np.ceil(adaptive_solver_budget_fraction*len(actions)))))
            hard_budget=(None if adaptive_hard_solver_budget_fraction is None else
                min(len(actions),max(adaptive_min_solver_calls,
                    int(np.ceil(adaptive_hard_solver_budget_fraction*len(actions))))))
            adaptive=adaptive_decide(order,1,cap,mass_map,
                prediction_map,spread_map,adaptive_margins[cohort],
                lambda j:full_data[j][1],
                out_of_support=is_ood,max_solver_calls=solver_budget,
                max_total_solver_calls=hard_budget,
                damage_per_mpa2=damage,
                pressure_tie_tolerance_pa=adaptive_pressure_tie_tolerance_pa,
                max_pressure_tie_checks=adaptive_max_pressure_tie_checks)
            adaptive_solver_s=sum(full_data[j][3] for j in adaptive.verified)
            if adaptive.selected is not None and exact is not None:
                adaptive_gap=(full_data[exact][1].score-full_data[adaptive.selected][1].score)
        else:
            # The fixed Top-K policy supplies the baseline trajectory when
            # this run is only collecting validation residuals.
            adaptive_margins = None
        common=dict(cohort=cohort,geology=gid,operators=operators,wells_per_operator=wells_per_operator,
                    wells=operators*wells_per_operator,layout=layout,stage=stage+1)
        record=dict(**common,menu_size=len(actions),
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
            cap_nash_sets_equal=gne==pred_gne,maximum_active_wells=int(inputs["well_count_map"].sum(axis=(1,2)).max()))
        if adaptive is not None:
            trigger_map=dict(adaptive.trigger_by_action)
            lower_map=dict(adaptive.pressure_lower_pa)
            upper_map=dict(adaptive.pressure_upper_pa)
            adaptive_choice=adaptive.selected
            adaptive_record=dict(adaptive_selected_action=adaptive_choice,
                adaptive_exact_match=adaptive_choice is not None and adaptive_choice==exact,
                adaptive_near_optimal=bool(np.isfinite(adaptive_gap) and adaptive_gap<=tol),
                adaptive_feasible=adaptive_choice is not None,
                adaptive_regret=adaptive_gap,
                adaptive_verified_calls=len(adaptive.verified),
                adaptive_full_menu_calls=len(actions),
                adaptive_pruned_calls=len(adaptive.pruned),
                adaptive_first_pass_calls=adaptive.first_pass_calls,
                adaptive_escalation_calls=len(adaptive.escalated),
                adaptive_full_menu=adaptive.full_menu,
                adaptive_certified=adaptive.certified,
                adaptive_budget_exhausted=adaptive.solver_budget_exhausted,
                adaptive_unresolved_actions=len(adaptive.unresolved),
                adaptive_zero_solver_calls=len(adaptive.verified)==0,
                adaptive_reason=adaptive.reason,
                adaptive_solver_s=adaptive_solver_s,
                adaptive_total_s=inference_s+adaptive_solver_s,
                adaptive_speedup_vs_full=(oracle_s/(inference_s+adaptive_solver_s)
                    if inference_s+adaptive_solver_s>0 else np.nan),
                adaptive_interval_coverage=sum(lower_map[j]<=true[j]<=upper_map[j]
                    for j in range(len(actions))),
                adaptive_interval_actions=len(actions),
                adaptive_bounds_used=bounds_used,
                adaptive_calibrated_actions=len(actions) if bounds_used else 0,
                adaptive_false_infeasible=sum(bounds_used and lower_map[j]>cap and true[j]<=cap
                    for j in range(len(actions))),
                adaptive_false_safe_recommendations=sum(
                    adaptive_choice==j and j not in adaptive.verified and bounds_used and
                    upper_map[j]<=cap and true[j]>cap for j in range(len(actions))),
                adaptive_selected_unsafe=(adaptive_choice is not None and true[adaptive_choice]>cap),
                adaptive_selected_solver_checked=(adaptive_choice in adaptive.verified
                    if adaptive_choice is not None else False),
                adaptive_pressure_tie_checks=len(adaptive.pressure_tie_checked),
                adaptive_pressure_tie_unresolved=len(adaptive.pressure_tie_unresolved),
                adaptive_pressure_tie_resolved=adaptive.pressure_tie_resolved,
                adaptive_missed_better_feasible=sum(
                    true[j]<=cap and (adaptive_choice is None or
                    full_data[j][1].score>full_data[adaptive_choice][1].score+1e-7)
                    for j in range(len(actions))),
                adaptive_triggers={name:sum(name in str(reason).split("|")
                    for _action,reason in adaptive.trigger_by_action)
                    for name in sorted({tag for reason in trigger_map.values()
                                        for tag in str(reason).split("|")})})
            record.update(adaptive_record)
        records.append(record)
        rank_ids={j:i+1 for i,j in enumerate(order)}
        for j in range(len(actions)):
            menus.append(dict(**common,action=j,requested_rate_m3_s=requests[j].tolist(),
                realized_rate_m3_s=rates[j].tolist(),rank=rank_ids[j],solver_peak_mpa=true[j]/1e6,
                neural_peak_mpa=predicted[j]/1e6,ensemble_spread_mpa=ensemble_spread[j]/1e6,
                solver_mass_kg=amount[j],solver_seconds=full_data[j][3],in_shortlist=j in proposal.shortlist,
                adaptive_checked=(adaptive is not None and j in adaptive.verified),
                adaptive_bounds_used=(adaptive is not None and bounds_used),
                adaptive_trigger=(dict(adaptive.trigger_by_action).get(j) if adaptive is not None else None),
                adaptive_selected_action=(adaptive.selected==j if adaptive is not None else False),
                adaptive_pressure_lower_mpa=(dict(adaptive.pressure_lower_pa).get(j, np.nan)/1e6
                    if adaptive is not None else np.nan),
                adaptive_pressure_upper_mpa=(dict(adaptive.pressure_upper_pa).get(j, np.nan)/1e6
                    if adaptive is not None else np.nan),
                solver_pure=j in pure,solver_cap_nash=j in gne,
                surrogate_pure=j in pred_pure,surrogate_cap_nash=j in pred_gne))
        if chosen is None or (adaptive is not None and adaptive.selected is None):
            break
        # When adaptive margins are supplied, propagate the action selected by
        # the adaptive policy so later stages follow its own reachable path.
        if adaptive is not None and adaptive.selected is not None:
            if adaptive.selected in adaptive.verified:
                state=full_data[adaptive.selected][0]
            else:
                state=predicted_successor_state(predicted_states,adaptive.selected,state,
                    seconds,float(planned_mass[adaptive.selected]))
        else:
            state=fast_data[chosen][0]
    return records,menus,sites


def geology_rows(tr,data_dir,cohorts,per_cohort,exclude,seed,split="test"):
    for offset,cohort in enumerate(cohorts):
        data=tr.load_cohort(data_dir,split,cohort)
        ids=sorted(set(map(int,data["geology_seed"]))-set(exclude))
        if len(ids)<per_cohort:
            raise ValueError(f"Only {len(ids)} eligible test seeds for {cohort}")
        chose=np.random.default_rng(seed+offset).choice(ids,per_cohort,replace=False)
        for gid in sorted(chose):
            i=np.flatnonzero((data["geology_seed"]==gid)&(data["stage_index"]==0))[0]
            yield cohort,int(gid),{k:np.asarray(data[k][i],dtype=float)
                                  for k in ("phi","kx_mD","kz_mD","dx_ft","dy_ft","dz_ft")}


def eligible_geology_counts(tr,data_dir,cohorts,exclude=DEFAULT_TEST_EXCLUSIONS,split="test"):
    counts={}
    for cohort in cohorts:
        data=tr.load_cohort(data_dir,split,cohort)
        counts[cohort]=len(set(map(int,data["geology_seed"]))-set(exclude))
    return counts


def run(data_dir,out,config,tr,members,device,cohorts=("friendly","challenging","upper_ness"),
        per_cohort=1,operators=(2,4,8),well_counts=(1,2),layouts=("spread","clustered"),
        max_wells=8,stages=2,shortlist_size=3,cap=5e6,damage=1.,positive_rate=.5,
        pipe_multiple=2.,batch_size=32,exclude=DEFAULT_TEST_EXCLUSIONS,
        split="test",adaptive_margins=None,adaptive_support=None,
        adaptive_solver_budget_fraction=.15,adaptive_min_solver_calls=2,
        adaptive_hard_solver_budget_fraction=None,
        adaptive_pressure_tie_tolerance_pa=50_000.,adaptive_max_pressure_tie_checks=2,
        resume=False,max_runtime_seconds=None):
    if per_cohort<1 or not 1<=stages<=6 or not 0<positive_rate<=1 or pipe_multiple<=0 or batch_size<1:
        raise ValueError("Invalid sampling, horizon, rate, capacity, or batch size")
    if any(n not in (2,4,8) for n in operators) or any(n<1 for n in well_counts):
        raise ValueError("Use 2, 4, or 8 operators and positive well counts")
    if shortlist_size<1:
        raise ValueError("Use a positive shortlist size")
    if (not 0 < adaptive_solver_budget_fraction <= 1 or adaptive_min_solver_calls < 1
            or (adaptive_hard_solver_budget_fraction is not None and
                not adaptive_solver_budget_fraction <= adaptive_hard_solver_budget_fraction <= 1)):
        raise ValueError("Invalid adaptive first-pass or hard total solver-call budget")
    spec=settings(config)
    out.mkdir(parents=True,exist_ok=True)
    tick=perf_counter()
    rows=[]
    cells=[]
    failures=[]
    sampled=list(geology_rows(tr,data_dir,cohorts,per_cohort,exclude,1207,split=split))
    grid=[(n,w,layout) for n,w,layout in product(operators,well_counts,layouts) if n*w<=max_wells]
    if not grid:
        raise ValueError("Configured maximum wells excludes every comparison")
    count_plan=sum(2**n*stages for n,w,layout in grid)*len(sampled)
    metadata=dict(split=split,cohort_geology=[(c,g) for c,g,_ in sampled],
                  excluded_previously_used_ids=list(exclude),grid=grid,solver=spec,
                  estimated_full_menu_calls=count_plan,horizon=stages,cap_pa=cap,positive_rate_fraction=positive_rate,
                  field_pipeline_multiple_of_rate=pipe_multiple,damage_per_mpa2=damage,shortlist=shortlist_size,
                  nash="finite one-stage private payoffs including allocated pressure damage",
                  adaptive_solver_policy=adaptive_margins is not None,
                  geology_support_guard=adaptive_support is not None,
                  adaptive_solver_budget_fraction=adaptive_solver_budget_fraction,
                  adaptive_min_solver_calls=adaptive_min_solver_calls,
                  adaptive_hard_solver_budget_fraction=adaptive_hard_solver_budget_fraction,
                  max_runtime_seconds=max_runtime_seconds,
                  adaptive_escalation="verify only unresolved payoff-relevant actions; stop when certified",
                  case_execution_order="operator_count_first_then_cohort_and_geology",
                  scope="same settings and geography, oracle on verified policy states, binary requested rates")
    scenario_path=out/"scenario.json"
    existing_cases=set()
    if resume:
        if not scenario_path.is_file():
            raise ValueError(f"Cannot resume without the original scenario manifest: {scenario_path}")
        saved=json.loads(scenario_path.read_text(encoding="utf-8"))
        expected=json.loads(json.dumps(metadata))
        compare_keys=("split","cohort_geology","excluded_previously_used_ids","grid","solver",
                      "horizon","cap_pa","positive_rate_fraction","field_pipeline_multiple_of_rate",
                      "damage_per_mpa2","shortlist","adaptive_solver_policy","geology_support_guard",
                      "adaptive_solver_budget_fraction","adaptive_min_solver_calls",
                      "adaptive_hard_solver_budget_fraction")
        mismatches=[key for key in compare_keys if saved.get(key)!=expected.get(key)]
        if mismatches:
            raise ValueError("Refusing to mix resumed cases with different settings: "
                             + ", ".join(mismatches))
        state_path=out/"state_results.csv"
        if state_path.is_file():
            rows=pd.read_csv(state_path).to_dict("records")
        failure_path=out/"incomplete_cases.csv"
        if failure_path.is_file():
            failures=pd.read_csv(failure_path).to_dict("records")
        geo_lookup={(cohort,gid):geo for cohort,gid,geo in sampled}
        for path in sorted(out.glob("action_menu_*.csv")):
            head=pd.read_csv(path,nrows=1)
            needed={"cohort","geology","operators","wells_per_operator","layout"}
            if head.empty or not needed.issubset(head.columns):
                raise ValueError(f"Cannot identify saved case in {path}")
            row=head.iloc[0]
            key=(str(row.cohort),int(row.geology),int(row.operators),
                 int(row.wells_per_operator),str(row.layout))
            if key in existing_cases:
                raise ValueError(f"Duplicate saved action-menu case: {key}")
            if key[:2] not in geo_lookup or (key[2],key[3],key[4]) not in grid:
                raise ValueError(f"Saved action menu is outside this scenario: {path.name}")
            existing_cases.add(key)
            geo=geo_lookup[key[:2]]
            sites=well_layout(geo["phi"].shape,key[2],key[3],key[4],spec["spacing"])
            cells.append(dict(cohort=key[0],geology=key[1],operators=key[2],
                wells_per_operator=key[3],layout=key[4],sites=sites,
                geology_descriptor=geology_descriptor(geo)))
        print(f"Resume enabled: {len(existing_cases)} of {len(sampled)*len(grid)} cases already saved; "
              f"{len(rows)} stage records loaded.",flush=True)
    else:
        (out/"scenario.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    print(f"{len(sampled)*len(grid)} matched layout cases, up to {count_plan} full-menu solver calls",flush=True)
    budget_stop=False
    for n,w,layout in grid:
        for cohort,gid,geo in sampled:
            case_key=(cohort,int(gid),int(n),int(w),layout)
            if case_key in existing_cases:
                continue
            reserve_seconds={2:15*60,4:45*60,8:7*3600}.get(int(n),2*3600)
            if (max_runtime_seconds is not None and
                    perf_counter()-tick+reserve_seconds>max_runtime_seconds):
                budget_stop=True
                print(f"Stopping before {gid} n{n} w{w} {layout}: "
                      f"remaining run budget is below the {reserve_seconds/3600:.2f} h "
                      "case-start reserve. Completed cases are checkpointed.",flush=True)
                break
            try:
                case,menu,sites=same_state_case(geo,gid,cohort,n,w,layout,spec,tr,members,device,
                        stages,shortlist_size,cap,damage,positive_rate,pipe_multiple,batch_size,
                        adaptive_margins=adaptive_margins,adaptive_support=adaptive_support,
                        adaptive_solver_budget_fraction=adaptive_solver_budget_fraction,
                        adaptive_min_solver_calls=adaptive_min_solver_calls,
                        adaptive_hard_solver_budget_fraction=adaptive_hard_solver_budget_fraction,
                        adaptive_pressure_tie_tolerance_pa=adaptive_pressure_tie_tolerance_pa,
                        adaptive_max_pressure_tie_checks=adaptive_max_pressure_tie_checks)
            except (FloatingPointError,RuntimeError) as error:
                failures.append(dict(cohort=cohort,geology=gid,operators=n,wells_per_operator=w,
                                     layout=layout,error=str(error)))
                pd.DataFrame(failures).to_csv(out/"incomplete_cases.csv",index=False)
                print(f"Incomplete {gid} n{n} w{w} {layout}: {error}",flush=True)
                continue
            rows.extend(case)
            slug=f"{gid}_n{n}_w{w}_{layout}"
            pd.DataFrame(menu).to_csv(out/f"action_menu_{slug}.csv",index=False)
            pd.DataFrame(rows).to_csv(out/"state_results.csv",index=False)
            cells.append(dict(cohort=cohort,geology=gid,operators=n,wells_per_operator=w,
                              layout=layout,sites=sites,geology_descriptor=geology_descriptor(geo)))
            existing_cases.add(case_key)
            with (out/"layouts.json").open("w",encoding="utf-8") as file:
                json.dump(cells,file,indent=2)
            metadata.update(completed_cases=len(existing_cases),incomplete_cases=len(failures))
            scenario_path.write_text(json.dumps(metadata,indent=2),encoding="utf-8")
            print(f"{slug}: {len(case)} stages, {sum(r['verified_calls'] for r in case)} verified and "
                  f"{sum(r['full_menu_calls'] for r in case)} full calls; elapsed {(perf_counter()-tick)/60:.1f} min",
                  flush=True)
        if budget_stop:
            break
    completed_keys={(c["cohort"],int(c["geology"]),int(c["operators"]),
                     int(c["wells_per_operator"]),c["layout"]) for c in cells}
    failures=[f for f in failures if (f["cohort"],int(f["geology"]),int(f["operators"]),
                                      int(f["wells_per_operator"]),f["layout"]) not in completed_keys]
    if failures:
        pd.DataFrame(failures).to_csv(out/"incomplete_cases.csv",index=False)
    else:
        (out/"incomplete_cases.csv").unlink(missing_ok=True)
    metadata.update(completed_cases=len(cells),incomplete_cases=len(failures))
    scenario_path.write_text(json.dumps(metadata,indent=2),encoding="utf-8")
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
    if adaptive_margins is not None:
        adaptive_group=data.groupby(["operators","wells_per_operator","layout","cohort"])
        adaptive_summary=adaptive_group.agg(adaptive_states=("stage","size"),
            adaptive_exact_matches=("adaptive_exact_match","sum"),
            adaptive_near_optimal_states=("adaptive_near_optimal","sum"),
            adaptive_feasible_states=("adaptive_feasible","sum"),
            adaptive_full_menus=("adaptive_full_menu","sum"),
            adaptive_verified_calls=("adaptive_verified_calls","sum"),
            adaptive_pruned_calls=("adaptive_pruned_calls","sum"),
            adaptive_first_pass_calls=("adaptive_first_pass_calls","sum"),
            adaptive_escalation_calls=("adaptive_escalation_calls","sum"),
            adaptive_certified_states=("adaptive_certified","sum"),
            adaptive_hard_budget_exhausted_states=("adaptive_budget_exhausted","sum"),
            adaptive_zero_solver_states=("adaptive_zero_solver_calls","sum"),
            adaptive_unresolved_actions=("adaptive_unresolved_actions","sum"),
            adaptive_regret_mean=("adaptive_regret","mean"),
            adaptive_solver_s=("adaptive_solver_s","sum"),
            adaptive_total_s=("adaptive_total_s","sum"),
            adaptive_speedup_mean=("adaptive_speedup_vs_full","mean"),
            adaptive_interval_covered=("adaptive_interval_coverage","sum"),
            adaptive_interval_actions=("adaptive_interval_actions","sum"),
            adaptive_false_infeasible=("adaptive_false_infeasible","sum"),
            adaptive_missed_better_feasible=("adaptive_missed_better_feasible","sum")).reset_index()
        summary=summary.merge(adaptive_summary,on=["operators","wells_per_operator","layout","cohort"],how="left")
        summary["adaptive_call_reduction"]=1-summary.adaptive_verified_calls/summary.full_calls
        summary["adaptive_empirical_interval_coverage"]=summary.adaptive_interval_covered/summary.adaptive_interval_actions
        summary["adaptive_time_speedup_vs_full"]=summary.full_s/summary.adaptive_total_s
    summary.to_csv(out/"scaling_summary.csv",index=False)
    return summary


def _json_safe_margin(margin):
    return {"cohort":margin.cohort,
        "q_below":margin.q_below if np.isfinite(margin.q_below) else None,
        "q_above":margin.q_above if np.isfinite(margin.q_above) else None,
        "calibration_geologies":margin.calibration_geologies,"source":margin.source,
        "alpha":margin.alpha,"spread_floor_pa":margin.spread_floor_pa}


def _binomial_interval(successes,total,confidence=.95):
    """Two-sided exact Clopper-Pearson interval for a geology-level rate."""
    successes,total=int(successes),int(total)
    if total<=0:
        return (float("nan"),float("nan"))
    tail=(1.-confidence)/2.
    lower=0. if successes==0 else float(beta_distribution.ppf(tail,successes,total-successes+1))
    upper=1. if successes==total else float(beta_distribution.ppf(1.-tail,successes+1,total-successes))
    return lower,upper


def _load_calibration_support(layouts_path):
    layouts=json.loads(layouts_path.read_text(encoding="utf-8"))
    grouped={}
    for row in layouts:
        cohort=row["cohort"]
        grouped.setdefault(cohort,{})[int(row["geology"])]=row["geology_descriptor"]
    support={}
    for cohort,geologies in grouped.items():
        names=next(iter(geologies.values())).keys()
        support[cohort]={name:[min(d[name] for d in geologies.values()),
                               max(d[name] for d in geologies.values())] for name in names}
    return support


def _adaptive_input_manifest(data_dir,members):
    config_path=Path(data_dir)/"dataset_config.json"
    if not config_path.is_file():
        return None
    checkpoints=[]
    for member in members:
        path=Path(member["path"])
        if not path.is_file():
            return None
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        checkpoints.append({"path":str(path),"sha256":digest})
    return {"dataset_config_sha256":hashlib.sha256(config_path.read_bytes()).hexdigest(),
            "checkpoints":checkpoints}


def _validation_calibration_cache_valid(calibration_out,out,data_dir,config,members,
        cohorts,geologies_per_cohort,stages,shortlist_size,cap,damage,positive_rate,
        pipe_multiple,max_wells):
    """Check whether completed validation solver outputs can be reused safely."""
    required=[calibration_out/"scenario.json",calibration_out/"state_results.csv",
              calibration_out/"layouts.json",out/"input_hashes.json"]
    if any(not path.is_file() for path in required):
        return False,"missing validation artifact or input manifest"
    menu_files=sorted(calibration_out.glob("action_menu_*.csv"))
    if not menu_files:
        return False,"no saved validation action menus"
    try:
        saved_inputs=json.loads((out/"input_hashes.json").read_text(encoding="utf-8"))
        expected_inputs=_adaptive_input_manifest(data_dir,members)
        if expected_inputs is None:
            return False,"dataset config or checkpoint is unavailable"
        if saved_inputs.get("dataset_config_sha256")!=expected_inputs["dataset_config_sha256"]:
            return False,"dataset config hash changed"
        saved_checkpoints=saved_inputs.get("checkpoints",[])
        if [(x.get("path"),x.get("sha256")) for x in saved_checkpoints]!=[
                (x["path"],x["sha256"]) for x in expected_inputs["checkpoints"]]:
            return False,"checkpoint hashes changed"
        meta=json.loads((calibration_out/"scenario.json").read_text(encoding="utf-8"))
        expected_solver=json.loads(json.dumps(settings(config)))
        expected_values={"split":"validation","grid":[[8,1,"spread"]],
            "solver":expected_solver,"horizon":stages,"shortlist":shortlist_size,
            "cap_pa":cap,"positive_rate_fraction":positive_rate,
            "field_pipeline_multiple_of_rate":pipe_multiple,"damage_per_mpa2":damage}
        for key,value in expected_values.items():
            if meta.get(key)!=value:
                return False,f"validation scenario setting changed: {key}"
        counts={c:sum(1 for cc,_gid in meta.get("cohort_geology",[]) if cc==c)
                for c in cohorts}
        if (meta.get("incomplete_cases",0)!=0 or meta.get("completed_cases",0)!=sum(counts.values())
                or any(counts[c]<geologies_per_cohort for c in cohorts)):
            return False,f"validation calibration is incomplete: {counts}"
        if len(menu_files)<meta.get("completed_cases",0):
            return False,"one or more validation action menus are missing"
        frame=pd.concat([pd.read_csv(path) for path in menu_files],ignore_index=True)
        if not {"cohort","geology","solver_peak_mpa","neural_peak_mpa",
                "ensemble_spread_mpa"}.issubset(frame.columns):
            return False,"validation action menus lack calibration fields"
        if frame[["solver_peak_mpa","neural_peak_mpa","ensemble_spread_mpa"]].isna().any().any():
            return False,"validation action menus contain missing pressure values"
        menu_counts=frame.groupby("cohort").geology.nunique().to_dict()
        if any(int(menu_counts.get(c,0))<geologies_per_cohort for c in cohorts):
            return False,f"saved action menus have too few calibration geologies: {menu_counts}"
    except Exception as error:
        return False,f"could not validate saved calibration: {error}"
    return True,"matching complete validation calibration"


def run_adaptive_solver_audit(data_dir,out,config,tr,members,device,
        cohorts=("friendly","intermediate","challenging","tarbert","upper_ness"),
        calibration_geologies_per_cohort=10,test_geologies_per_cohort=4,
        calibration_alpha=.10,minimum_calibration_geologies=9,
        operators=(2,4,8),well_counts=(1,2),layouts=("spread","clustered"),
        max_wells=8,stages=2,shortlist_size=3,cap=5e6,damage=1.,positive_rate=.5,
        pipe_multiple=2.,batch_size=32,adaptive_solver_budget_fraction=.15,
        adaptive_min_solver_calls=2,adaptive_hard_solver_budget_fraction=None,
        adaptive_pressure_tie_tolerance_pa=50_000.,adaptive_max_pressure_tie_checks=2,
        additional_test_exclusions=(),resume_heldout=False,
        total_runtime_budget_seconds=None):
    """Calibrate on validation geologies, then test one frozen policy on held-out cases."""
    audit_start=perf_counter()
    out.mkdir(parents=True,exist_ok=True)
    calibration_out=out/"validation_calibration"
    test_out=out/"heldout_test"
    calibration_out.mkdir(parents=True,exist_ok=True)
    test_out.mkdir(parents=True,exist_ok=True)
    # Fail fast before the expensive validation solver sweep if a fresh test
    # sample of the requested size cannot be formed from heldout geologies.
    requested_test_geologies=test_geologies_per_cohort
    test_exclusions=tuple(sorted(set(DEFAULT_TEST_EXCLUSIONS)|set(map(int,additional_test_exclusions))))
    available_test_geologies=eligible_geology_counts(
        tr,data_dir,cohorts,exclude=test_exclusions,split="test")
    insufficient={c:n for c,n in available_test_geologies.items()
                   if n<requested_test_geologies}
    if insufficient:
        raise ValueError("Fresh heldout geology requirement not met; no solver run started. "
            f"Need {requested_test_geologies} unused geologies per cohort after exclusions; "
            f"available={available_test_geologies}. Add independently generated and solver-labeled "
            "geologies to the test split, recording seeds and SPE10 slice IDs/buffers.")
    cache_valid,cache_reason=_validation_calibration_cache_valid(
        calibration_out,out,data_dir,config,members,cohorts,
        calibration_geologies_per_cohort,stages,shortlist_size,cap,damage,
        positive_rate,pipe_multiple,max_wells)
    if cache_valid:
        print("Reusing saved validation calibration; expensive Phase 1 solver calls are skipped.",flush=True)
    else:
        print(f"Phase 1/2: calibrating pressure intervals on validation geologies ({cache_reason})",flush=True)
        for pattern in ("action_menu_*.csv","state_results.csv","scaling_summary.csv",
                        "layouts.json","scenario.json","incomplete_cases.csv"):
            for stale in calibration_out.glob(pattern):
                stale.unlink()
        run(data_dir,calibration_out,config,tr,members,device,cohorts=cohorts,
            per_cohort=calibration_geologies_per_cohort,operators=(8,),well_counts=(1,),
            layouts=("spread",),max_wells=max_wells,stages=stages,shortlist_size=shortlist_size,
            cap=cap,damage=damage,positive_rate=positive_rate,pipe_multiple=pipe_multiple,
            batch_size=batch_size,exclude=(),split="validation")
    cal_meta=json.loads((calibration_out/"scenario.json").read_text(encoding="utf-8"))
    calibration_counts={c:sum(1 for cc,_gid in cal_meta["cohort_geology"] if cc==c)
                        for c in cohorts}
    if cal_meta.get("incomplete_cases",0) or any(
            calibration_counts[c]<calibration_geologies_per_cohort for c in cohorts):
        raise RuntimeError(f"Incomplete validation calibration cases: {calibration_counts}; "
                           "do not deploy adaptive thresholds from a partial calibration set")
    menu_files=sorted(calibration_out.glob("action_menu_*.csv"))
    if not menu_files:
        raise RuntimeError("Validation calibration wrote no complete action menus")
    calibration=pd.concat([pd.read_csv(path) for path in menu_files],ignore_index=True)
    rows=[]
    for row in calibration.itertuples(index=False):
        rows.append(dict(cohort=row.cohort,geology=row.geology,
            actual_peak_pa=float(row.solver_peak_mpa)*1e6,
            predicted_peak_pa=float(row.neural_peak_mpa)*1e6,
            ensemble_spread_pa=float(row.ensemble_spread_mpa)*1e6))
    margins=fit_pressure_margins(rows,alpha=calibration_alpha,
        minimum_geologies=minimum_calibration_geologies)
    support=_load_calibration_support(calibration_out/"layouts.json")
    margin_json={cohort:_json_safe_margin(margin) for cohort,margin in margins.items()}
    calibration_report={"split":"validation","alpha":calibration_alpha,
        "minimum_calibration_geologies":minimum_calibration_geologies,
        "geologies_per_cohort":{c:m.calibration_geologies for c,m in margins.items()},
        "pressure_margins":margin_json,"geology_descriptor_bounds":support,
        "adaptive_solver_policy":{"first_pass_budget_fraction":adaptive_solver_budget_fraction,
            "minimum_first_pass_calls":adaptive_min_solver_calls,
            "hard_total_budget_fraction":adaptive_hard_solver_budget_fraction,
            "pressure_tie_tolerance_pa":adaptive_pressure_tie_tolerance_pa,
            "maximum_pressure_tie_checks":adaptive_max_pressure_tie_checks,
            "escalation":"only unresolved actions whose possible payoff can change the selected decision"},
        "scope":f"N=8, one well per operator, spread layout; {stages}-stage baseline-reachable trajectories",
        "warning":"Empirical geology-level calibration. It is not a formal physical safety guarantee."}
    (out/"adaptive_calibration.json").write_text(json.dumps(calibration_report,indent=2),encoding="utf-8")
    print("Calibration multipliers:",json.dumps(margin_json,sort_keys=True),flush=True)

    test_geologies_per_cohort=requested_test_geologies
    if not resume_heldout:
        for pattern in ("action_menu_*.csv","state_results.csv","scaling_summary.csv",
                        "layouts.json","scenario.json","incomplete_cases.csv"):
            for stale in test_out.glob(pattern):
                stale.unlink()
    print("Phase 2/2: evaluating frozen triggers on held-out test geologies",flush=True)
    summary=run(data_dir,test_out,config,tr,members,device,cohorts=cohorts,
        per_cohort=test_geologies_per_cohort,operators=operators,well_counts=well_counts,
        layouts=layouts,max_wells=max_wells,stages=stages,shortlist_size=shortlist_size,
        cap=cap,damage=damage,positive_rate=positive_rate,pipe_multiple=pipe_multiple,
        batch_size=batch_size,split="test",adaptive_margins=margins,adaptive_support=support,
        adaptive_solver_budget_fraction=adaptive_solver_budget_fraction,
        adaptive_min_solver_calls=adaptive_min_solver_calls,
        adaptive_hard_solver_budget_fraction=adaptive_hard_solver_budget_fraction,
        adaptive_pressure_tie_tolerance_pa=adaptive_pressure_tie_tolerance_pa,
        adaptive_max_pressure_tie_checks=adaptive_max_pressure_tie_checks,
        exclude=test_exclusions,resume=resume_heldout,
        max_runtime_seconds=(None if total_runtime_budget_seconds is None else
            max(0.,total_runtime_budget_seconds-(perf_counter()-audit_start))))
    calibration_meta=cal_meta
    test_meta=json.loads((test_out/"scenario.json").read_text(encoding="utf-8"))
    cal_ids={(str(c),int(g)) for c,g in calibration_meta["cohort_geology"]}
    test_ids={(str(c),int(g)) for c,g in test_meta["cohort_geology"]}
    overlap=sorted(cal_ids & test_ids)
    if overlap:
        raise RuntimeError(f"Validation/test geology leakage detected: {overlap}")
    test_counts={c:sum(1 for cc,_gid in test_meta["cohort_geology"] if cc==c) for c in cohorts}
    expected_completed=sum(test_counts.values())*len(test_meta["grid"])
    if (test_meta.get("incomplete_cases",0) or
            any(test_counts[c]<test_geologies_per_cohort for c in cohorts) or
            test_meta.get("completed_cases",0)<expected_completed):
        saved_layouts=json.loads((test_out/"layouts.json").read_text(encoding="utf-8")) \
            if (test_out/"layouts.json").is_file() else []
        completed_by_operator={}
        for case in saved_layouts:
            key=str(int(case["operators"]))
            completed_by_operator[key]=completed_by_operator.get(key,0)+1
        partial={"status":"partial","full_test_verdict_available":False,
            "completed_cases":int(test_meta.get("completed_cases",0)),
            "expected_cases":int(expected_completed),
            "remaining_cases":max(0,int(expected_completed)-int(test_meta.get("completed_cases",0))),
            "incomplete_solver_cases":int(test_meta.get("incomplete_cases",0)),
            "planned_test_geologies_by_cohort":test_counts,
            "planned_geologies_per_cohort":int(test_geologies_per_cohort),
            "completed_cases_by_operator":completed_by_operator,
            "case_execution_order":test_meta.get("case_execution_order"),
            "note":"Descriptive interim results only. Do not use as a full adaptive-policy pass/fail or geology-level coverage claim."}
        (out/"partial_audit_status.json").write_text(json.dumps(partial,indent=2),encoding="utf-8")
        verdict={**partial,"recommendation":"continue_checkpointed_audit_or_report_as_partial"}
        print("Adaptive held-out audit stopped with partial results:",json.dumps(verdict,sort_keys=True),flush=True)
        print("Saved adaptive audit:",out,flush=True)
        return summary,verdict
    states=pd.read_csv(test_out/"state_results.csv")
    menu_files=sorted(test_out.glob("action_menu_*.csv"))
    action_rows=pd.concat([pd.read_csv(path) for path in menu_files],ignore_index=True)
    coverage_rows=[]
    for cohort,frame in action_rows.groupby("cohort"):
        used=frame.adaptive_bounds_used.fillna(False).astype(bool)
        within=(frame.adaptive_pressure_lower_mpa<=frame.solver_peak_mpa)&(
                 frame.solver_peak_mpa<=frame.adaptive_pressure_upper_mpa)
        false_infeasible=(frame.adaptive_pressure_lower_mpa>cap/1e6)&(
                           frame.solver_peak_mpa<=cap/1e6)&used
        ood=frame.adaptive_trigger.fillna("").str.contains("out_of_support",regex=False)
        geology_coverage=[]
        for _gid,geo_frame in frame.groupby("geology"):
            geo_used=geo_frame.adaptive_bounds_used.fillna(False).astype(bool)
            if not geo_used.any():
                continue
            geo_within=(geo_frame.adaptive_pressure_lower_mpa<=geo_frame.solver_peak_mpa)&(
                        geo_frame.solver_peak_mpa<=geo_frame.adaptive_pressure_upper_mpa)
            geology_coverage.append(bool(geo_within[geo_used].all()))
        coverage_rows.append(dict(cohort=cohort,geologies=frame.geology.nunique(),
            supported_geologies=len(geology_coverage),actions=len(frame),
            interval_coverage_all=float(within.mean()),
            supported_interval_coverage=(float(within[used].mean()) if used.any() else np.nan),
            fully_covered_supported_geology_fraction=(
                float(np.mean(geology_coverage)) if geology_coverage else 0.0),
            false_infeasible=int(false_infeasible.sum()),out_of_support_action_rows=int(ood.sum())))
    cohort_coverage=pd.DataFrame(coverage_rows)
    # Confidence intervals use independent geology outcomes, not thousands of
    # correlated action rows from the same geology.
    for row in coverage_rows:
        passed=int(round(row["fully_covered_supported_geology_fraction"]*row["supported_geologies"]))
        lo,hi=_binomial_interval(passed,row["supported_geologies"])
        row["fully_covered_geologies"]=passed
        row["geology_coverage_ci95_lower"]=lo
        row["geology_coverage_ci95_upper"]=hi
    cohort_coverage=pd.DataFrame(coverage_rows)
    cohort_coverage.to_csv(out/"adaptive_test_coverage_by_cohort.csv",index=False)
    trigger_rows=[]
    for cohort,frame in action_rows.groupby("cohort"):
        counts={}
        for text in frame.adaptive_trigger.dropna().astype(str):
            for name in text.split("|"):
                counts[name]=counts.get(name,0)+1
        trigger_rows.extend(dict(cohort=cohort,trigger=name,action_rows=count)
                            for name,count in sorted(counts.items()))
    pd.DataFrame(trigger_rows).to_csv(out/"adaptive_trigger_counts.csv",index=False)
    n_states=len(states)
    bounds_rows=action_rows.adaptive_bounds_used.fillna(False).astype(bool)
    within=(action_rows.adaptive_pressure_lower_mpa<=action_rows.solver_peak_mpa)&(
            action_rows.solver_peak_mpa<=action_rows.adaptive_pressure_upper_mpa)
    action_coverage=float(within[bounds_rows].mean()) if bounds_rows.any() else 0.0
    geology_coverage=[]
    geology_coverage_rows=[]
    for _key,frame in action_rows.groupby(["cohort","geology"]):
        used=frame.adaptive_bounds_used.fillna(False).astype(bool)
        if not used.any():
            continue
        within=(frame.adaptive_pressure_lower_mpa<=frame.solver_peak_mpa)&(
                frame.solver_peak_mpa<=frame.adaptive_pressure_upper_mpa)
        covered=bool(within[used].all())
        geology_coverage.append(covered)
        residual=(frame.solver_peak_mpa-frame.neural_peak_mpa)
        geology_coverage_rows.append(dict(cohort=str(_key[0]),geology=int(_key[1]),
            bounds_used_actions=int(used.sum()),all_bounds_covered=covered,
            max_underprediction_mpa=float(residual.max()),
            max_overprediction_mpa=float((-residual).max()),
            max_interval_miss_below_mpa=float(np.maximum(
                frame.adaptive_pressure_lower_mpa-frame.solver_peak_mpa,0.).max()),
            max_interval_miss_above_mpa=float(np.maximum(
                frame.solver_peak_mpa-frame.adaptive_pressure_upper_mpa,0.).max())))
    coverage=float(np.mean(geology_coverage)) if geology_coverage else 0.0
    pd.DataFrame(geology_coverage_rows).to_csv(out/"geology_level_coverage_and_residuals.csv",index=False)
    coverage_ci=_binomial_interval(sum(geology_coverage),len(geology_coverage),.95)
    cohort_coverage_ci={}
    for cohort,frame in pd.DataFrame(geology_coverage_rows).groupby("cohort"):
        ci=_binomial_interval(int(frame.all_bounds_covered.sum()),len(frame),.95)
        cohort_coverage_ci[str(cohort)]={"covered_geologies":int(frame.all_bounds_covered.sum()),
            "total_geologies":len(frame),"coverage":float(frame.all_bounds_covered.mean()),
            "ci95_lower":ci[0],"ci95_upper":ci[1]}
    minimum_cohort_coverage=float(cohort_coverage.fully_covered_supported_geology_fraction.min())
    false_infeasible=int(states.adaptive_false_infeasible.sum())
    missed=int(states.adaptive_missed_better_feasible.sum())
    near_optimal=float(states.adaptive_near_optimal.mean()) if n_states else 0.0
    call_reduction=float(1-states.adaptive_verified_calls.sum()/max(1,states.full_menu_calls.sum()))
    certified_fraction=float(states.adaptive_certified.mean()) if n_states else 0.0
    budget_exhausted=int(states.adaptive_budget_exhausted.sum())
    zero_solver_fraction=float(states.adaptive_zero_solver_calls.mean()) if n_states else 0.0
    escalation_fraction=float((states.adaptive_escalation_calls>0).mean()) if n_states else 0.0
    out_of_support_fraction=float((~states.adaptive_bounds_used.astype(bool)).mean()) if n_states else 0.0
    recommendation=("candidate_for_guarded_use" if coverage>=1-calibration_alpha and
        minimum_cohort_coverage>=1-calibration_alpha and
        false_infeasible==0 and missed==0 and near_optimal>=.99 and
        call_reduction>=.30 and certified_fraction>=.99 and budget_exhausted==0
        else "retain_exhaustive_fallback_and_refine_calibration")
    verdict={"recommendation":recommendation,"test_states":n_states,
        "requested_test_geologies_per_cohort":requested_test_geologies,
        "actual_test_geologies_per_cohort":test_geologies_per_cohort,
        "eligible_test_geologies_by_cohort":available_test_geologies,
        "validation_test_geology_overlap":overlap,
        "test_geology_family_coverage":coverage,"test_action_interval_coverage":action_coverage,
        "test_geology_family_coverage_ci95":{"lower":coverage_ci[0],"upper":coverage_ci[1]},
        "cohort_geology_coverage_with_ci95":cohort_coverage_ci,
        "minimum_cohort_geology_family_coverage":minimum_cohort_coverage,
        "target_geology_family_coverage":1-calibration_alpha,
        "false_infeasible_actions":false_infeasible,"missed_better_feasible_actions":missed,
        "adaptive_exact_action_match_fraction":float(states.adaptive_exact_match.mean()) if n_states else 0.0,
        "adaptive_near_optimal_fraction":near_optimal,"adaptive_solver_call_reduction":call_reduction,
        "adaptive_certified_state_fraction":certified_fraction,
        "adaptive_hard_budget_exhausted_states":budget_exhausted,
        "adaptive_zero_solver_state_fraction":zero_solver_fraction,
        "adaptive_escalation_state_fraction":escalation_fraction,
        "adaptive_out_of_support_or_uncalibrated_state_fraction":out_of_support_fraction,
        "adaptive_mean_solver_actions_per_state":float(states.adaptive_verified_calls.mean()) if n_states else 0.0,
        "adaptive_first_pass_calls":int(states.adaptive_first_pass_calls.sum()),
        "adaptive_escalation_calls":int(states.adaptive_escalation_calls.sum()),
        "adaptive_test_time_speedup_vs_full":float(states.full_solver_s.sum()/
            max(1e-12,states.adaptive_total_s.sum())),
        "limitations":["Short multi-stage test, binary rate menu, tested solver and geology support only.",
            "Pressure interval coverage is empirical and does not prove real-reservoir safety.",
            "Use exhaustive solver for any checkpoint, action menu, or geology outside this tested scope."]}
    (out/"adaptive_policy_verdict.json").write_text(json.dumps(verdict,indent=2),encoding="utf-8")
    print("Adaptive held-out verdict:",json.dumps(verdict,sort_keys=True),flush=True)
    print("Saved adaptive audit:",out,flush=True)
    return summary,verdict
