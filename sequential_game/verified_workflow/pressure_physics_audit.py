"""Pressure-only comparisons against archived six-stage solver action menus."""
from dataclasses import replace
from pathlib import Path
from time import perf_counter
import json
import numpy as np
import pandas as pd
from co2_xz_solver import CO2XZSolver, CO2XZConfig
from shortlist import maps, score, select


def frozen(solver, geometry, pressure, mobile, trapped, qwell, duration, steps=1):
    """Hold both phase mobilities fixed across one or more pressure time steps."""
    kx, kz, phi = geometry
    _, water, gas = solver._mobilities(mobile, trapped)
    coeff = solver._face_coefficients(kx, kz, water, gas)
    updated = pressure
    maximum = -np.inf
    for _ in range(steps):
        updated = solver._pressure(updated, phi, *coeff, qwell, duration/steps, 1)
        maximum = max(maximum, float(updated.max()))
    return updated,maximum


def read_states(path):
    with np.load(path,allow_pickle=False) as src:
        return {k:src[k] for k in src.files}


def one_prediction(inputs, state, members, tr, device):
    return np.mean([tr.predict_delta(m["model"],inputs,m["stats"],m["rate_scale"],
                                   device,batch=len(inputs["phi"]),dynamic=state)
                    for m in members],axis=0,dtype=np.float32)


def inputs_for(data, row, rates, sites):
    count = len(rates)
    values = {k:np.repeat(data[k][row:row+1],count,axis=0)
              for k in ("phi","kx_mD","kz_mD","dx_ft","dy_ft","dz_ft")}
    q, active = maps(rates,sites,values["phi"].shape[1:])
    values.update(well_rate_map=q,well_count_map=active)
    return values


def simulator(data,j,cfg):
    return CO2XZSolver(CO2XZConfig(
        dx_ft=float(data["dx_ft"][j]),dy_ft=float(data["dy_ft"][j]),dz_ft=float(data["dz_ft"][j]),
        max_dt_s=cfg["max_dt"]*86400.,max_steps=cfg["max_steps"],
        land_coefficient=cfg["land"],solubility_kg_m3_brine=cfg["solubility"],
        dissolution_rate_s_inv=cfg["dissolution"]))


def full_state(archived, solver, elapsed):
    state={k:np.array(v,dtype=np.float64,copy=True) for k,v in archived.items()}
    # Float32 archive rounding can push an exactly saturated cell a few ulps over.
    bound=1.-solver.cfg.swc
    over=state["sg_mobile"]+state["sg_trapped"]-bound
    if np.max(over)>2e-7:
        raise ValueError("Archived saturation exceeds simulator bounds beyond rounding")
    state["sg_mobile"]-=np.maximum(over,0.)
    state["time_s"]=elapsed
    state["injected_co2_kg"]=0.
    return state


def peak_info(field, sites, rates):
    z,x = np.unravel_index(int(np.argmax(field)),field.shape)
    active = [site for site,rate in zip(sites,rates) if rate>0]
    return dict(peak_pa=float(field[z,x]),peak_z=int(z),peak_x=int(x),
                active_well_max_pa=max((float(field[p]) for p in active),default=np.nan),
                site_0_pressure_pa=float(field[sites[0]]),site_1_pressure_pa=float(field[sites[1]]))


def benchmark(source, out, members, tr, device, cohorts=("challenging","upper_ness"),
              replay_per_geology=2, refine=False):
    cfg=json.loads((source/"scenario.json").read_text())
    cap,damage,seconds = cfg["cap_pa"],cfg["damage_per_mpa2"],cfg["days"]*86400.
    rows,checks,menu_rows = [],[],[]
    for cohort in cohorts:
        data=read_states(source/f"solver_paths_test_{cohort}.npz")
        menus=pd.read_csv(source/f"action_menu_test_{cohort}.csv").query("policy == 'surrogate_topk'")
        for gid, table in menus.groupby("geology"):
            hits = table.groupby(["stage"]).size()
            if len(hits)!=6 or not (hits==9).all():
                raise ValueError(f"Expected nine actions over six stages for {gid}")
            selected=table.loc[table.chosen]
            if len(selected)!=6:
                raise ValueError(f"Missing chosen actions for {gid}")
            replay=table.loc[[table.solver_peak_pa.idxmax(),
                             (table.solver_peak_pa-cap).abs().idxmin()]].drop_duplicates()
            replay_keys={(int(r.stage),int(r.action)) for r in replay.head(replay_per_geology).itertuples()}
            predicted_state=None
            for stage, group in table.groupby("stage"):
                group=group.sort_values("action").reset_index(drop=True)
                found=np.flatnonzero((data["geology_seed"]==gid)&(data["stage_index"]==stage-1)&
                                     (data["episode_id"]==1))
                if len(found)!=1:
                    raise ValueError(f"Missing archive state at {cohort}/{gid}/{stage}")
                j=found[0]
                archived={k:data[f"{k}_in"][j] for k in tr.STATE_KEYS}
                if predicted_state is None:
                    predicted_state={k:v[None].copy() for k,v in archived.items()}
                recursive={k:v[0] for k,v in predicted_state.items()}
                s=simulator(data,j,cfg)
                original_rock=[data[k][j] for k in ("kx_mD","kz_mD","phi")]
                geometry=s._validate_fields(*original_rock)
                first=group.iloc[0]
                sites=[(int(first[f"site_{i}_z"]),int(first[f"site_{i}_x"])) for i in range(2)]
                rates=group[["actual_rate_0","actual_rate_1"]].to_numpy()
                inputs=inputs_for(data,j,rates,sites)
                tick=perf_counter()
                true_batch={k:np.repeat(v[None],len(group),axis=0) for k,v in archived.items()}
                teacher=archived["p_pa"]+one_prediction(inputs,true_batch,members,tr,device)[:,0]
                teacher_time=perf_counter()-tick
                tick=perf_counter()
                pred_batch={k:np.repeat(v,len(group),axis=0) for k,v in predicted_state.items()}
                change=one_prediction(inputs,pred_batch,members,tr,device)
                recursive_fields=recursive["p_pa"]+change[:,0]
                recursive_time=perf_counter()-tick
                fields={"ccs_gnn_true_state":[],"ccs_gnn_recursive":[]}
                for name in ("frozen_true_1","frozen_true_4","frozen_pred_pressure",
                             "frozen_pred_mobility","frozen_pred_both","frozen_pred_both_4"):
                    fields[name]=[]
                if refine:
                    for name in ("frozen_true_16","frozen_pred_both_8","frozen_pred_both_16",
                                 "frozen_pred_extrapolated","frozen_pred_adaptive"):
                        fields[name]=[]
                timing={name:0. for name in fields}
                timing["ccs_gnn_true_state"],timing["ccs_gnn_recursive"]=teacher_time,recursive_time
                for a,row in group.iterrows():
                    qwell=np.zeros(geometry[2].shape)
                    for site,q in zip(sites,rates[a]):
                        qwell[site]+=q
                    fields["ccs_gnn_true_state"].append(teacher[a])
                    fields["ccs_gnn_recursive"].append(recursive_fields[a])
                    t0=full_state(archived,s,(stage-1)*seconds)
                    t1=full_state(recursive,s,(stage-1)*seconds)
                    for name, pressure, sat, steps in (
                        ("frozen_true_1",t0,t0,1),("frozen_true_4",t0,t0,4),
                        ("frozen_pred_pressure",t1,t0,1),("frozen_pred_mobility",t0,t1,1),
                        ("frozen_pred_both",t1,t1,1),("frozen_pred_both_4",t1,t1,4)):
                        tick=perf_counter()
                        field,_=frozen(s,geometry,pressure["p_pa"],sat["sg_mobile"],
                                             sat["sg_trapped"],qwell,seconds,steps=steps)
                        timing[name]+=perf_counter()-tick
                        fields[name].append(field)
                    if refine:
                        p4=fields["frozen_pred_both_4"][-1]
                        local={}
                        for name,base,steps in (("frozen_pred_both_8",t1,8),
                                                ("frozen_pred_both_16",t1,16),
                                                ("frozen_true_16",t0,16)):
                            tick=perf_counter()
                            field,_=frozen(s,geometry,base["p_pa"],base["sg_mobile"],
                                           base["sg_trapped"],qwell,seconds,steps)
                            local[name]=(field,perf_counter()-tick)
                            fields[name].append(field)
                            timing[name]+=local[name][1]
                        p8,t8=local["frozen_pred_both_8"]
                        p16,t16=local["frozen_pred_both_16"]
                        # For first-order time stepping, extrapolate the end
                        # pressure field and then compute its maximum.
                        tick=perf_counter()
                        extrapolated=2*p8-p4
                        fields["frozen_pred_extrapolated"].append(extrapolated)
                        timing["frozen_pred_extrapolated"]+=t8+perf_counter()-tick
                        # Replay an adaptive rule with no access to solver labels.
                        # The first four-step result must be computed in all cases.
                        tick=perf_counter()
                        extra=0.
                        adaptive=p4
                        if abs(float(p4.max())-cap)<=1e6:
                            adaptive,extra=p8,t8
                            if abs(float(p8.max())-float(p4.max()))>.20e6 or abs(float(p8.max())-cap)<=.25e6:
                                adaptive,extra=p16,t8+t16
                        fields["frozen_pred_adaptive"].append(adaptive)
                        timing["frozen_pred_adaptive"]+=extra+perf_counter()-tick
                    if (int(stage),int(row.action)) in replay_keys:
                        wells=[(*site,float(q)) for site,q in zip(sites,rates[a]) if q>0]
                        for label, max_dt in (("recorded_dt",s.cfg.max_dt_s),
                                              ("half_max_dt",s.cfg.max_dt_s*.5),
                                              ("coarse_coupled",max(s.cfg.max_dt_s,seconds/4))):
                            replay_solver=CO2XZSolver(replace(s.cfg,max_dt_s=max_dt))
                            tick=perf_counter()
                            try:
                                end,diag,snapshots=replay_solver.advance(
                                    *original_rock,t0,wells,seconds,save_snapshots=True)
                            except (FloatingPointError,RuntimeError) as error:
                                checks.append(dict(cohort=cohort,geology=int(gid),stage=int(stage),
                                    action=int(row.action),mode=label,archived_peak_pa=row.solver_peak_pa,
                                    elapsed_s=perf_counter()-tick,error=str(error)))
                                continue
                            elapsed=perf_counter()-tick
                            idx=max(range(len(snapshots)),key=lambda i:snapshots[i]["p_pa"].max())
                            transient=snapshots[idx]["p_pa"]
                            checks.append(dict(cohort=cohort,geology=int(gid),stage=int(stage),
                                action=int(row.action),mode=label,archived_peak_pa=row.solver_peak_pa,
                                timestep_cap_days=max_dt/86400.,
                                stage_start_peak_pa=float(t0["p_pa"].max()),
                                **peak_info(end["p_pa"],sites,rates[a]),
                                within_stage_peak_pa=float(transient.max()),
                                within_stage_active_well_max_pa=max((float(snap["p_pa"][site])
                                    for snap in snapshots for site,q in zip(sites,rates[a]) if q>0),default=np.nan),
                                within_stage_time_days=(snapshots[idx]["time_s"]-t0["time_s"])/86400.,
                                stage_max_pressure_rise_pa=max(float((snap["p_pa"]-t0["p_pa"]).max()) for snap in snapshots),
                                steps=diag["steps"],elapsed_s=elapsed))
                actual=group.solver_peak_pa.to_numpy()
                mass=group.mass_kg.to_numpy()
                true_scores=score(mass,actual,cap,damage)
                oracle=select(true_scores,actual,range(len(group)),cap)
                if refine:
                    for method in ("frozen_pred_extrapolated","frozen_pred_adaptive"):
                        timing[method]+=timing["frozen_pred_both_4"]
                for name, estimates in fields.items():
                    peaks=np.array([field.max() for field in estimates])
                    if not np.isfinite(peaks).all():
                        raise ValueError(f"{name} produced non-finite pressure at {gid}/{stage}")
                    estimated_scores=score(mass,peaks,cap,damage)
                    order=sorted(range(len(group)),key=lambda i:(peaks[i]>cap,
                        -estimated_scores[i] if peaks[i]<=cap else peaks[i],peaks[i],i))
                    for k in (1,3,5):
                        keep=order[:k]
                        pick=select(true_scores,actual,keep,cap)
                        feasible=actual[pick]<=cap
                        audit_seconds=group.iloc[keep].solver_seconds.sum() if feasible else group.solver_seconds.sum()
                        menu_rows.append(dict(cohort=cohort,geology=int(gid),stage=int(stage),
                            method=name,k=k,oracle_in_shortlist=oracle in keep,
                            feasible=bool(feasible),fallback=not feasible,
                            regret=float(true_scores[oracle]-true_scores[pick]) if feasible and actual[oracle]<=cap else np.nan,
                            oracle_feasible=bool(actual[oracle]<=cap),rank_s=timing[name],
                            rank_with_neural_state_s=timing[name]+(recursive_time if name.startswith("frozen_pred") else 0.),
                            estimated_verify_s=audit_seconds,archived_full_solver_s=group.solver_seconds.sum()))
                    for a,field in enumerate(estimates):
                        predicted=peak_info(field,sites,rates[a])
                        rows.append(dict(cohort=cohort,geology=int(gid),stage=int(stage),
                            action=int(group.iloc[a].action),method=name,solver_peak_pa=float(actual[a]),
                            **predicted,under_pa=float(actual[a]-predicted["peak_pa"]),
                            accept=bool(predicted["peak_pa"]<=cap),false_safe=bool(predicted["peak_pa"]<=cap<actual[a])))
                chosen=np.flatnonzero(group.chosen.to_numpy())
                if len(chosen)!=1:
                    raise ValueError(f"Expected one chosen action at {gid}/{stage}")
                a=int(chosen[0])
                predicted_state=tr._to_states({k:v[a:a+1] for k,v in inputs.items()},change[a:a+1],dynamic=predicted_state)
            print(f"Finished {cohort} geology {gid}",flush=True)
    output(rows,checks,menu_rows,out)
    return pd.DataFrame(rows),pd.DataFrame(checks),pd.DataFrame(menu_rows)


def output(rows,checks,menus,out):
    out.mkdir(parents=True,exist_ok=True)
    actions=pd.DataFrame(rows)
    audits=pd.DataFrame(menus)
    actions.to_csv(out/"pressure_by_action.csv",index=False)
    audits.to_csv(out/"shortlist_by_state.csv",index=False)
    pd.DataFrame(checks).to_csv(out/"full_solver_timestep_replays.csv",index=False)
    actions.groupby(["cohort","method"]).agg(
        geologies=("geology","nunique"),action_rows=("action","size"),
        mae_mpa=("under_pa",lambda s:s.abs().mean()/1e6),
        p95_under_mpa=("under_pa",lambda s:s.quantile(.95)/1e6),
        largest_under_mpa=("under_pa",lambda s:s.max()/1e6),
        accepted=("accept","sum"),false_safe=("false_safe","sum")
    ).reset_index().to_csv(out/"pressure_summary.csv",index=False)
    audits.groupby(["cohort","method","k"]).agg(
        states=("stage","size"),oracle_hits=("oracle_in_shortlist","sum"),fallbacks=("fallback","sum"),
        avg_feasible_regret=("regret","mean"),ranking_s=("rank_s","sum"),
        ranking_with_neural_state_s=("rank_with_neural_state_s","sum"),
        estimated_verification_s=("estimated_verify_s","sum"),
        archived_full_solver_s=("archived_full_solver_s","sum")
    ).reset_index().to_csv(out/"shortlist_summary.csv",index=False)
