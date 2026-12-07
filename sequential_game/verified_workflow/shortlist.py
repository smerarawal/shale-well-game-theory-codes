"""Matched action menus and six-stage solver trajectories for CO2 control."""
from itertools import product
from pathlib import Path
from time import perf_counter
import json
import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from co2_xz_solver import CO2XZConfig, CO2XZSolver, initial_state
from decision import SolverOutcome, decide

FRACTIONS = np.array(list(product((0.,.5,1.),repeat=2)))


def settings(config):
    p = config["parameters"]
    return dict(q=float(p["rate_m3_s_per_operator"]), days=float(p["stage_days"]),
                max_dt=float(p["max_dt_days"]), max_steps=int(p["max_steps"]),
                solubility=float(p["solubility_kg_m3"]), dissolution=float(p["dissolution_rate_s"]),
                land=float(p["land_coefficient"]), spacing=int(p["min_spacing_cells"]))


def sample_geologies(data, n, seed=20261205, stress=False):
    ids = np.unique(data["geology_seed"])
    if stress:
        # Define a solver-informed stress subset. Keep the cohort and split intact.
        peak = data["p_pa_out"].max(axis=(1,2))
        active = (data["well_rate_map"]>0).sum(axis=(1,2))
        candidates = np.flatnonzero(active>=2)
        ranked = sorted(candidates,key=lambda j:(-float(peak[j]),int(data["geology_seed"][j]),int(j)))
        seen = set()
        for row in ranked:
            gid = int(data["geology_seed"][row])
            if gid not in seen:
                yield gid,int(row)
                seen.add(gid)
            if len(seen)==n:
                break
        if len(seen)<n:
            raise ValueError("Not enough stress geologies with two active wells")
        return
    sampled = np.random.default_rng(seed).choice(ids,min(n,len(ids)),replace=False)
    for gid in sorted(sampled):
        first = int(np.flatnonzero((data["geology_seed"]==gid)&(data["stage_index"]==0))[0])
        yield int(gid),first


def maps(rates, sites, shape):
    rate = np.zeros((len(rates),*shape),dtype=np.float32)
    count = np.zeros_like(rate)
    for i,(z,x) in enumerate(sites):
        rate[:,z,x] += rates[:,i]
        count[:,z,x] += rates[:,i]>0
    return rate,count


def score(records_mass, peak, cap, damage):
    return records_mass-damage*(np.maximum(peak-cap,0.)/1e6)**2


def select(solver_score, pressure, subset, cap):
    eligible = [i for i in subset if pressure[i]<=cap]
    if eligible:
        return max(eligible,key=lambda i:(solver_score[i],-pressure[i],-i))
    return min(subset,key=lambda i:(pressure[i],-solver_score[i],i))


def scenario(data, row, gid, cohort, split, spec, members, tr, device,
             shortlist, cap, damage, capacity, stress=False, collect_tail=False,
             decision_log=None, decision_only=False):
    dims = {k:float(data[k][row]) for k in ("dx_ft","dy_ft","dz_ft")}
    phi,kx,kz = (np.asarray(data[k][row],dtype=np.float64) for k in ("phi","kx_mD","kz_mD"))
    nz,nx = phi.shape
    x0 = max(1,nx//3)
    x1 = min(nx-2,max(2*nx//3,x0+spec["spacing"]))
    if x1-x0 < spec["spacing"] or x1==x0:
        raise ValueError("Fixed two-well menu cannot meet the dataset spacing")
    sites = ((nz-2,x0),(nz-2,x1))
    if stress:
        active = [tuple(map(int,p)) for p in np.argwhere(data["well_rate_map"][row]>0)]
        historical_pressure = data["p_pa_out"][row]
        active.sort(key=lambda p: (-float(historical_pressure[p]),p))
        sites = tuple(active[:2])
        if len(sites)!=2 or abs(sites[0][1]-sites[1][1])<spec["spacing"]:
            raise ValueError("Archived stress layout is inconsistent with dataset spacing")
    solver = CO2XZSolver(CO2XZConfig(**dims,max_dt_s=spec["max_dt"]*86400.,
                        max_steps=spec["max_steps"],solubility_kg_m3_brine=spec["solubility"],
                        dissolution_rate_s_inv=spec["dissolution"],land_coefficient=spec["land"]))
    if not 0 < capacity <= 1 or not 1 <= shortlist <= len(FRACTIONS):
        raise ValueError("Capacity must be in (0,1] and shortlist in [1,9]")
    seconds = spec["days"]*86400.
    requests = FRACTIONS*spec["q"]
    scale = np.minimum(1.,np.divide(2*capacity*spec["q"],requests.sum(axis=1),
                       out=np.ones(len(requests)),where=requests.sum(axis=1)>0))
    realized = requests*scale[:,None]
    rate,count = maps(realized,sites,phi.shape)
    mass = realized.sum(axis=1)*seconds*solver.cfg.rho_co2_kg_m3
    mass_order = sorted(range(len(rate)),key=lambda i:(-mass[i],i))
    controls = {"well_rate_map":rate,"well_count_map":count}
    stage_input = {**controls,**{k:np.tile(np.float32(v),len(rate)) for k,v in dims.items()},
                   **{k:np.repeat(v.astype(np.float32)[None],len(rate),axis=0)
                   for k,v in {"phi":phi,"kx_mD":kx,"kz_mD":kz}.items()}}
    candidate_rows,state_rows,training_rows = [],[],[]
    # Both policies reacquire the exact solver state between decisions.
    if decision_only and decision_log is None:
        raise ValueError("Decision-only mode needs a decision log")
    policies = () if decision_only else ("solver_greedy","surrogate_topk","surrogate_explore")
    if decision_log is not None:
        policies += ("verified_decision",)
    for episode,policy in enumerate(policies):
        state = initial_state(phi.shape)
        for stage in range(6):
            tick = perf_counter()
            dynamic = {k:np.repeat(np.asarray(state[k],dtype=np.float32)[None],len(rate),axis=0)
                       for k in tr.STATE_KEYS}
            deltas = [tr.predict_delta(m["model"],stage_input,m["stats"],m["rate_scale"],
                                       device,batch=len(rate),dynamic=dynamic) for m in members]
            predicted = (dynamic["p_pa"]+np.mean(deltas,axis=0)[:,0]).max(axis=(1,2))
            predicted_score = score(mass,predicted,cap,damage)
            order = sorted(range(len(rate)),key=lambda i: (predicted[i]>cap,
                         -predicted_score[i] if predicted[i]<=cap else predicted[i],
                         predicted[i],i))
            inference_seconds = perf_counter()-tick
            if not np.isfinite(predicted).all():
                raise ValueError(f"Non-finite surrogate pressure at {gid}, stage {stage+1}")
            if policy=="verified_decision":
                successors={}
                labels={}

                def verify(action):
                    q=realized[action]
                    wells=[(*site,float(q[i])) for i,site in enumerate(sites) if q[i]>0]
                    following,diag,_=solver.advance(kx,kz,phi,state,wells,seconds)
                    peak=float(diag["pmax_pa"])
                    value=float(score(mass[action],peak,cap,damage))
                    successors[action]=following
                    labels[action]={"peak_mpa":peak/1e6,"score":value}
                    return SolverOutcome(peak,value)

                tick=perf_counter()
                decision=decide(order,shortlist,cap,verify)
                verification_seconds=perf_counter()-tick
                chosen=decision.selected
                record=dict(split=split,cohort=cohort,geology=gid,stage=stage+1,
                    decision=decision.reason,cap_mpa=cap/1e6,
                    shortlist=list(decision.shortlist),solver_checked=list(decision.verified),
                    solver_feasible=list(decision.feasible),solver_rejected=list(decision.rejected),
                    fallback=decision.fallback,solver_calls=len(decision.verified),
                    selected_action=chosen,selected_injected_kg=float(mass[chosen]) if chosen is not None else None,
                    selected_solver_peak_mpa=labels[chosen]["peak_mpa"] if chosen is not None else None,
                    selected_solver_score=labels[chosen]["score"] if chosen is not None else None,
                    inference_s=inference_seconds,decision_and_solver_s=verification_seconds,
                    total_stage_s=inference_seconds+verification_seconds,
                    candidates=[dict(action=i,rank=rank+1,requested_rates_m3_s=requests[i].tolist(),
                        realized_rates_m3_s=realized[i].tolist(),neural_peak_mpa=float(predicted[i])/1e6,
                        neural_score=float(predicted_score[i]),solver=labels.get(i))
                        for rank,i in enumerate(order)])
                decision_log.append(record)
                if chosen is None:
                    break
                state=successors[chosen]
                continue
            actual, elapsed, successors = [],[],[]
            for j,q in enumerate(realized):
                tick = perf_counter()
                wells = [(z,x,float(q[i])) for i,(z,x) in enumerate(sites) if q[i]>0]
                following,diagnostics,_ = solver.advance(kx,kz,phi,state,wells,seconds)
                actual.append(float(diagnostics["pmax_pa"]))
                successors.append(following)
                elapsed.append(perf_counter()-tick)
            actual,elapsed = np.asarray(actual),np.asarray(elapsed)
            actual_score = score(mass,actual,cap,damage)
            if not np.isfinite(predicted).all() or not np.isfinite(actual).all():
                raise ValueError(f"Non-finite pressure estimate at {gid}, stage {stage+1}")
            oracle = select(actual_score,actual,range(len(rate)),cap)
            verified = select(actual_score,actual,order[:shortlist],cap)
            # At stages 2 and 4 the exploratory training path visits a feasible
            # near-cap alternative. It measures no deployment policy.
            explored = [j for j in order[:shortlist] if j!=verified and actual[j]<=cap]
            chosen = oracle if policy=="solver_greedy" or actual[verified]>cap else verified
            if policy=="surrogate_explore" and stage in (1,3) and explored:
                chosen = max(explored,key=lambda j:actual[j])
            if collect_tail and split=="train" and policy=="surrogate_explore":
                # Explicitly generate labels beyond the scenario cap. This
                # experimental branch is excluded from policy comparisons.
                above = [j for j in range(len(rate)) if mass[j]>0 and actual[j]>cap]
                if above and stage in (0,2,4):
                    chosen = (min(above,key=lambda j:actual[j]-cap) if stage!=2
                              else max(above,key=lambda j:actual[j]-predicted[j]))
            scope = dict(split=split,cohort=cohort,geology=gid,policy=policy,stage=stage+1)
            scope.update(site_0_z=sites[0][0],site_0_x=sites[0][1],site_1_z=sites[1][0],
                         site_1_x=sites[1][1], source_episode=int(data["episode_id"][row]),
                         source_stage=int(data["stage_index"][row]))
            tau = kendalltau(predicted_score,actual_score).statistic
            for k in (1,3,5,9):
                picked = select(actual_score,actual,order[:k],cap)
                oracle_feasible = actual[oracle]<=cap
                picked_feasible = actual[picked]<=cap
                comparable = oracle_feasible and picked_feasible
                mass_pick = select(actual_score,actual,mass_order[:k],cap)
                mass_feasible = actual[mass_pick]<=cap
                tolerance = max(1.,.01*abs(actual_score[oracle]))
                state_rows.append(dict(**scope,k=k,oracle_action=oracle,selected_action=picked,
                    oracle_in_shortlist=oracle in order[:k],oracle_feasible=oracle_feasible,
                    selected_feasible=picked_feasible,near_optimal=comparable and
                    actual_score[oracle]-actual_score[picked]<=tolerance,
                    feasible_score_gap=float(actual_score[oracle]-actual_score[picked]) if comparable else np.nan,
                    mass_only_near_optimal=oracle_feasible and mass_feasible and
                    actual_score[oracle]-actual_score[mass_pick]<=tolerance,
                    mass_only_fallback=not mass_feasible,
                    kendall_tau=float(tau),oracle_peak_mpa=float(actual[oracle])/1e6,
                    picked_peak_mpa=float(actual[picked])/1e6,
                    full_solver_seconds=float(elapsed.sum()),
                    shortlist_solver_seconds=float(elapsed[order[:k]].sum()),
                    fallback_to_full=not picked_feasible,
                    fallback_policy_solver_seconds=float(elapsed[order[:k]].sum()
                        if picked_feasible else elapsed.sum()),
                    inference_seconds=inference_seconds))
            for rank,j in enumerate(order,1):
                candidate_rows.append(dict(**scope,rank=rank,action=j,
                    request_0=float(requests[j,0]),request_1=float(requests[j,1]),
                    actual_rate_0=float(realized[j,0]),actual_rate_1=float(realized[j,1]),
                    mass_kg=float(mass[j]),predicted_peak_pa=float(predicted[j]),solver_peak_pa=float(actual[j]),
                    underprediction_pa=float(actual[j]-predicted[j]),predicted_score=float(predicted_score[j]),
                    solver_score=float(actual_score[j]),chosen=(j==chosen),solver_seconds=float(elapsed[j])))
            training_rows.append(dict(**{k:v[chosen] for k,v in stage_input.items()},
                **{f"{k}_in":np.asarray(state[k],dtype=np.float32) for k in tr.STATE_KEYS},
                **{f"{k}_out":np.asarray(successors[chosen][k],dtype=np.float32) for k in tr.STATE_KEYS},
                episode_id=episode,stage_index=stage,geology_seed=gid,pressure_max_pa=float(actual[chosen])))
            state = successors[chosen]
    return candidate_rows,state_rows,training_rows


def run(data_dir,out,cohorts,groups,config,members,tr,device,shortlist=3,
        cap=5e6,damage=1.,capacity=.65,stress=False,collect_tail=False):
    spec = settings(config)
    out.mkdir(parents=True,exist_ok=True)
    spec.update(shortlist=shortlist,cap_pa=cap,damage_per_mpa2=damage,
                capacity_fraction=capacity,solver_informed_stress_subset=stress,
                train_only_tail_collection=collect_tail)
    (out/"scenario.json").write_text(json.dumps(spec,indent=2))
    for split,n in groups.items():
        for cohort in cohorts:
            if n<1:
                continue
            data = tr.load_cohort(data_dir,split,cohort)
            candidates,states,transitions = [],[],[]
            for gid,row in sample_geologies(data,n,stress=stress):
                a,b,c = scenario(data,row,gid,cohort,split,spec,members,tr,device,
                                   shortlist,cap,damage,capacity,stress=stress,collect_tail=collect_tail)
                candidates+=a
                states+=b
                transitions+=c
                print(f"Completed {split} {cohort} geology {gid}",flush=True)
            pd.DataFrame(candidates).to_csv(out/f"action_menu_{split}_{cohort}.csv",index=False)
            pd.DataFrame(states).to_csv(out/f"state_regret_{split}_{cohort}.csv",index=False)
            np.savez_compressed(out/f"solver_paths_{split}_{cohort}.npz",
                                 **{k:np.stack([row[k] for row in transitions]) for k in transitions[0]})
    archive = pd.concat([pd.read_csv(p) for p in sorted(out.glob("state_regret_*.csv"))],ignore_index=True)
    real_policies = archive[archive.policy!="surrogate_explore"]
    table = real_policies.groupby(["split","cohort","policy","k"]).agg(
        geologies=("geology","nunique"),states=("stage","size"),oracle_defined=("oracle_feasible","sum"),
        near_optimal_states=("near_optimal","sum"),feasible_regret=("feasible_score_gap","mean"),
        mass_only_near_optimal_states=("mass_only_near_optimal","sum"),
        mass_only_fallbacks=("mass_only_fallback","sum"),
        rank_tau=("kendall_tau","mean"),full_solver_seconds=("full_solver_seconds","sum"),
        shortlist_solver_seconds=("shortlist_solver_seconds","sum"),
        full_menu_fallbacks=("fallback_to_full","sum"),
        fallback_policy_solver_seconds=("fallback_policy_solver_seconds","sum"),
        inference_seconds=("inference_seconds","sum")).reset_index()
    table.to_csv(out/"shortlist_summary.csv",index=False)
    candidates = pd.concat([pd.read_csv(p) for p in sorted(out.glob("action_menu_*.csv"))],ignore_index=True)
    selected = candidates[candidates.chosen].copy()
    selected["solver_breach"] = selected["solver_peak_pa"]>cap
    selected.groupby(["split","cohort","geology","policy"]).agg(
        stages=("stage","size"),injected_kg=("mass_kg","sum"),peak_pressure_pa=("solver_peak_pa","max"),
        breached_stages=("solver_breach","sum"),total_stage_score=("solver_score","sum")
    ).reset_index().to_csv(out/"trajectory_summary.csv",index=False)
    candidates.sort_values("underprediction_pa",ascending=False).groupby(
        ["split","cohort"]).head(20).to_csv(out/"largest_action_underpredictions.csv",index=False)
    return table


def audit_saved_menu(csv_path, data, candidates, tr, device, cap, damage):
    """Score the unchanged solver action labels from saved stage input states."""
    menu = pd.read_csv(csv_path)
    menu = menu[menu.policy == "surrogate_topk"]
    rows = []
    for (gid, stage), group in menu.groupby(["geology","stage"]):
        group = group.sort_values("action")
        mask = (data["geology_seed"]==gid)&(data["episode_id"]==1)&(data["stage_index"]==stage-1)
        found = np.flatnonzero(mask)
        if len(found)!=1 or len(group)!=9:
            raise ValueError(f"Missing or duplicate solver labels for geology {gid} stage {stage}")
        j = found[0]
        first = group.iloc[0]
        sites = [(int(first[f"site_{i}_z"]),int(first[f"site_{i}_x"])) for i in range(2)]
        shape = data["phi"][j].shape
        rates = group[["actual_rate_0","actual_rate_1"]].to_numpy()
        rate, count = maps(rates,sites,shape)
        inputs = {k:np.repeat(data[k][j:j+1],len(group),axis=0)
                  for k in ("phi","kx_mD","kz_mD","dx_ft","dy_ft","dz_ft")}
        inputs.update(well_rate_map=rate,well_count_map=count)
        dynamic = {k:np.repeat(data[f"{k}_in"][j:j+1],len(group),axis=0) for k in tr.STATE_KEYS}
        actual = group.solver_peak_pa.to_numpy()
        mass = group.mass_kg.to_numpy()
        actual_score = score(mass,actual,cap,damage)
        oracle = select(actual_score,actual,range(len(group)),cap)
        for label, model in candidates:
            delta = tr.predict_delta(model["model"],inputs,model["stats"],model["rate_scale"],
                                     device,batch=len(group),dynamic=dynamic)
            peak = (dynamic["p_pa"]+delta[:,0]).max(axis=(1,2))
            if not np.isfinite(peak).all():
                raise ValueError(f"Non-finite model pressure for {label}, geology {gid}, stage {stage}")
            predicted_score = score(mass,peak,cap,damage)
            order = sorted(range(len(group)),key=lambda i:(peak[i]>cap,
                -predicted_score[i] if peak[i]<=cap else peak[i],peak[i],i))
            picked = select(actual_score,actual,order[:3],cap)
            feasible = actual[oracle]<=cap and actual[picked]<=cap
            rows.append(dict(candidate=label,geology=int(gid),stage=int(stage),
                menu_rows=len(group),solver_breaches=int((actual>cap).sum()),
                accepts=int((peak<=cap).sum()),false_safe=int(((peak<=cap)&(actual>cap)).sum()),
                pressure_mae_mpa=float(np.abs(peak-actual).mean()/1e6),
                worst_under_mpa=float((actual-peak).max()/1e6),oracle_in_top3=oracle in order[:3],
                top3_feasible=actual[picked]<=cap,
                top3_score_regret=float(actual_score[oracle]-actual_score[picked]) if feasible else np.nan))
    return pd.DataFrame(rows)


def run_verified_decisions(data_dir,out,cohorts,geologies_per_cohort,config,members,tr,device,
                           shortlist=3,cap=5e6,damage=1.,capacity=1.,stress=True):
    """Run each stage with only shortlist calls, unless verification triggers fallback."""
    if geologies_per_cohort<1:
        raise ValueError("Select at least one geology per cohort")
    spec=settings(config)
    out.mkdir(exist_ok=True,parents=True)
    (out/"decision_settings.json").write_text(json.dumps(dict(
        **spec,policy="neural_shortlist_full_solver_decision",shortlist=shortlist,
        pressure_target="stage_end_grid_cell_max",cap_pa=cap,capacity=capacity,
        damage=damage,stress=stress,split="test"),indent=2),encoding="utf-8")
    rows=[]
    with (out/"decision_trace.jsonl").open("w",encoding="utf-8") as trace:
        for cohort in cohorts:
            data=tr.load_cohort(data_dir,"test",cohort)
            for gid,j in sample_geologies(data,geologies_per_cohort,stress=stress):
                result=[]
                scenario(data,j,gid,cohort,"test",spec,members,tr,device,
                         shortlist,cap,damage,capacity,stress=stress,
                         decision_log=result,decision_only=True)
                for row in result:
                    trace.write(json.dumps(row,allow_nan=False)+"\n")
                    rows.append({k:v for k,v in row.items() if k!="candidates"})
                    print(f"{cohort} {gid} stage {row['stage']}: {row['decision']}; "
                          f"action={row['selected_action']}, max pressure={row['selected_solver_peak_mpa']} MPa, "
                          f"solver calls={row['solver_calls']}",flush=True)
                trace.flush()
    df=pd.DataFrame(rows)
    df.to_csv(out/"decision_summary.csv",index=False)
    totals=df.assign(stopped=df.selected_action.isna()).groupby(["cohort","geology"]).agg(
        stages_attempted=("stage","size"),terminal_stop=("stopped","any"),
        total_injected_kg=("selected_injected_kg","sum"),peak_selected_mpa=("selected_solver_peak_mpa","max"),
        fallbacks=("fallback","sum"),solver_calls=("solver_calls","sum"),elapsed_stages_s=("total_stage_s","sum")
    ).reset_index()
    totals.to_csv(out/"decision_rollouts.csv",index=False)
    return df,totals
