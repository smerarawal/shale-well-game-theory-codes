"""Pressure tie-break and unilateral full-solver verification on paired menus."""
from itertools import groupby, product
from time import perf_counter
import json

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from co2_xz_solver import initial_state
from decision import SolverOutcome,decide
from retest import make_case,rank_pressure,nash_sets,settings


def frozen_bank(solver,geo,state,source,seconds,steps):
    """Same pressure operator as the existing solver, with reused LU and multiple RHS."""
    kx,kz,phi=solver._validate_fields(geo["kx_mD"],geo["kz_mD"],geo["phi"])
    cfg=solver.cfg
    _,water,gas=solver._mobilities(state["sg_mobile"],state["sg_trapped"])
    txw,txg,tzw,tzg=solver._face_coefficients(kx,kz,water,gas)
    nz,nx=phi.shape
    ids=np.arange(nz*nx).reshape(nz,nx)
    acc=(phi*cfg.total_compressibility_pa_inv*solver.cell_volume*steps/seconds).ravel()
    diag=acc.copy()
    gravity=np.zeros_like(phi)
    g=(cfg.rho_brine_kg_m3*tzw+cfg.rho_co2_kg_m3*tzg)*cfg.gravity_m_s2*solver.dz
    gravity[:-1]-=g
    gravity[1:]+=g
    off_rows,off_cols,off_values=[],[],[]
    for a,b,v in ((ids[:,:-1],ids[:,1:],txw+txg),(ids[:-1],ids[1:],tzw+tzg)):
        a,b,v=a.ravel(),b.ravel(),v.ravel()
        np.add.at(diag,a,v)
        np.add.at(diag,b,v)
        off_rows.extend([a,b]);off_cols.extend([b,a]);off_values.extend([-v,-v])
    matrix=coo_matrix((np.concatenate([diag,*off_values]),
                       (np.concatenate([ids.ravel(),*off_rows]),np.concatenate([ids.ravel(),*off_cols])))).tocsc()
    solve=splu(matrix)
    pressure=np.repeat(state["p_pa"].reshape(-1,1),len(source),axis=1)
    constant=source.reshape(len(source),-1).T+gravity.reshape(-1,1)
    for _ in range(steps):
        pressure=solve.solve(acc[:,None]*pressure+constant)
    return pressure.T.reshape(len(source),nz,nx)


def assert_pressure_kernel(solver,geo,state,source,seconds):
    """Compare one batched step against the existing pressure kernel."""
    kx,kz,phi=solver._validate_fields(geo["kx_mD"],geo["kz_mD"],geo["phi"])
    _,water,gas=solver._mobilities(state["sg_mobile"],state["sg_trapped"])
    coeff=solver._face_coefficients(kx,kz,water,gas)
    got=frozen_bank(solver,geo,state,source,seconds,1)
    expect=np.array([solver._pressure(state["p_pa"],phi,*coeff,q,seconds,1) for q in source])
    np.testing.assert_allclose(got,expect,atol=.05,rtol=1e-8)


def score_private(by_op,peaks,cap,damage):
    total=by_op.sum(axis=1)
    shares=np.divide(by_op,total[:,None],out=np.zeros_like(by_op),where=total[:,None]>0)
    return by_op-shares*(damage*(np.maximum(peaks-cap,0.)/1e6)**2)[:,None]


def deviations(proposals,actual_private,actual_peaks,cap,operators,restricted):
    """Check every binary unilateral switch from every predicted equilibrium."""
    if not proposals:
        return dict(proposed=0,verified=0,infeasible=0,worst_gain=None,verification_profiles=0)
    verified=0
    infeasible=0
    gains=[]
    checked=set()
    for j in proposals:
        checked.add(j)
        if restricted and actual_peaks[j]>cap:
            infeasible+=1
            continue
        values=[0.]
        for i in range(operators):
            alt=j^(1<<(operators-i-1))
            checked.add(alt)
            if not restricted or actual_peaks[alt]<=cap:
                values.append(actual_private[alt,i]-actual_private[j,i])
        gain=max(values)
        gains.append(gain)
        verified+=gain<=1e-8
    return dict(proposed=len(proposals),verified=verified,infeasible=infeasible,
                worst_gain=max(gains) if gains else None,verification_profiles=len(checked))


def read_geologies(tr,data,cohorts,count,excluded):
    for cohort in cohorts:
        d=tr.load_cohort(data,"test",cohort)
        peaks=np.asarray(d["p_pa_out"]).max(axis=(1,2))
        scores={}
        for gid,peak in zip(d["geology_seed"],peaks):
            gid=int(gid)
            if gid not in excluded:
                scores[gid]=max(scores.get(gid,-np.inf),float(peak))
        if len(scores)<count:
            raise ValueError(f"{cohort} has only {len(scores)} eligible geology IDs")
        ordered=sorted(scores,key=lambda gid:(-scores[gid],gid))[:count]
        for gid in ordered:
            i=np.flatnonzero((d["geology_seed"]==gid)&(d["stage_index"]==0))[0]
            yield cohort,gid,{k:np.asarray(d[k][i],dtype=float) for k in
                ("phi","kx_mD","kz_mD","dx_ft","dy_ft","dz_ft")}


def run_case(geo,gid,cohort,n,layout,spec,tr,members,device,stages,k,pools,cap,damage,
             positive_rate,pipe_multiple,batch_size):
    solver,seconds,inputs,actions,_,rates,sites=make_case(geo,n,1,layout,spec,positive_rate,pipe_multiple)
    source=np.zeros((len(actions),*geo["phi"].shape))
    for i,own in enumerate(sites):
        for z,x in own:
            source[:,z,x]+=rates[:,i]/len(own)
    state=initial_state(geo["phi"].shape)
    states=[]
    strategic=[]
    pressure=[]
    assert_pressure_kernel(solver,geo,state,source[:2],seconds)
    mass_by_op=rates*seconds*solver.cfg.rho_co2_kg_m3
    mass=mass_by_op.sum(axis=1)
    for stage in range(stages):
        tick=perf_counter()
        dynamic={field:np.repeat(np.asarray(state[field],dtype=np.float32)[None],len(actions),axis=0)
                 for field in tr.STATE_KEYS}
        delta=np.mean([tr.predict_delta(m["model"],inputs,m["stats"],m["rate_scale"],device,
                       batch=batch_size,dynamic=dynamic)[:,0] for m in members],axis=0)
        neural=(dynamic["p_pa"]+delta).max(axis=(1,2))
        baseline_order=rank_pressure(neural,mass,cap,damage)
        neural_s=perf_counter()-tick
        def rank_hybrid(pool):
            start=perf_counter()
            enriched=baseline_order[:min(pool,len(actions))]
            p4=frozen_bank(solver,geo,state,source[enriched],seconds,4)
            p8=frozen_bank(solver,geo,state,source[enriched],seconds,8)
            hybrid=neural.copy()
            hybrid[enriched]=(2*p8-p4).max(axis=(1,2))
            order=[]
            # Keep the original cap class and reorder equal-throughput actions.
            for (above_cap,_),group in groupby(enriched,
                    key=lambda j:(neural[j]>cap,round(float(mass[j]),8))):
                tied=list(group)
                order.extend(tied if above_cap else sorted(tied,key=lambda j:(hybrid[j],j)))
            order+=baseline_order[len(enriched):]
            return order,hybrid,set(enriched),perf_counter()-start

        def pool_name(pool):
            return "physics_tie_break_top_k" if len(pools)==1 else f"physics_pool_{pool:03d}"

        def verified(order,k_check):
            solved={}
            def transition(j):
                cells=[(*cell,float(rates[j,i])) for i,(cell,) in enumerate(sites) if rates[j,i]>0]
                next_state,d,_=solver.advance(*(geo[f] for f in ("kx_mD","kz_mD","phi")),
                                               state,cells,seconds)
                q=float(d["injected_co2_kg_stage"])
                p=float(d["pmax_pa"])
                value=SolverOutcome(p,q-damage*(max(p-cap,0.)/1e6)**2)
                solved[j]=(next_state,value,q)
                return value
            start=perf_counter()
            decision=decide(order,k_check,cap,transition)
            return decision,solved,perf_counter()-start
        if stage%2:
            fd,fl,ft=verified(range(len(actions)),len(actions))
        if not stage%2:
            bd,bl,bt=verified(baseline_order,k)
        hybrid_arms={}
        for pool in (pools if not stage%2 else reversed(pools)):
            order,hybrid,enriched,compute=rank_hybrid(pool)
            hybrid_arms[pool]=(hybrid,enriched,compute,verified(order,k))
        if stage%2:
            bd,bl,bt=verified(baseline_order,k)
        else:
            fd,fl,ft=verified(range(len(actions)),len(actions))
        actual=np.asarray([fl[j][1].peak_pa for j in range(len(actions))])
        actual_mass=np.asarray([fl[j][2] for j in range(len(actions))])
        verified_mass=mass_by_op*np.divide(actual_mass,mass,out=np.zeros_like(mass),where=mass>0)[:,None]
        private=score_private(verified_mass,actual,cap,damage)
        truth=nash_sets(verified_mass,actual,cap,damage,n)
        common=dict(cohort=cohort,geology=gid,operators=n,layout=layout,stage=stage+1)
        methods=[("neural_top_k",0,(bd,bl,bt),neural_s)]
        methods.extend((pool_name(pool),pool,hybrid_arms[pool][3],neural_s+hybrid_arms[pool][2]) for pool in pools)
        for name,pool,(dec,labels,verify_s),ranking in methods:
            j=dec.selected
            ref=fd.selected
            states.append(dict(**common,method=name,pool=pool,chosen=j,oracle_action=ref,
                oracle_feasible=ref is not None,chosen_feasible=j is not None,fallback=dec.fallback,
                regret=fl[ref][1].score-labels[j][1].score if j is not None and ref is not None else None,
                mass_kg=labels[j][2] if j is not None else None,
                peak_mpa=labels[j][1].peak_pa/1e6 if j is not None else None,
                oracle_peak_mpa=fl[ref][1].peak_pa/1e6 if ref is not None else None,
                solver_calls=len(dec.verified),full_solver_calls=len(fd.verified),
                measured_seconds=ranking+verify_s,full_solver_seconds=ft,
                actions_near_cap=int((abs(actual-cap)<=1e6).sum()),solver_breaches=int((actual>cap).sum())))
        estimates=[("neural",neural)]
        estimates.extend(("pool_hybrid" if len(pools)==1 else pool_name(pool),hybrid_arms[pool][0]) for pool in pools)
        for name,est in estimates:
            predicted=nash_sets(mass_by_op,est,cap,damage,n)
            for scoped,proposals,found in zip((False,True),predicted,truth):
                strategic.append(dict(**common,model=name,cap_constrained=scoped,
                    oracle_equilibria=len(found),exact_set=proposals==found,
                    missed_equilibria=len(found-proposals),
                    **deviations(proposals,private,actual,cap,n,scoped)))
        for pool in pools:
            hybrid,enriched,_,_=hybrid_arms[pool]
            for j in range(len(actions)):
                pressure.append(dict(**common,pool=pool,action=j,in_hybrid_pool=j in enriched,
                    solver_peak_mpa=actual[j]/1e6,neural_peak_mpa=neural[j]/1e6,
                    hybrid_or_neural_peak_mpa=hybrid[j]/1e6))
        if bd.selected is None:
            break
        state=bl[bd.selected][0]
    return states,strategic,pressure


def run(data,out,config,tr,members,device,cohorts,n_ops,layouts,geologies_per_cohort,stages,k,pool,
        positive_rate=.5,pipe_multiple=2.,batch_size=32,excluded_geologies=()):
    pools=(pool,) if isinstance(pool,int) else tuple(sorted(set(pool)))
    if (not n_ops or any(n not in (2,4,8) for n in n_ops)
            or not 1<=k<=min(2**n for n in n_ops) or not pools or any(p<k for p in pools)):
        raise ValueError("Invalid operator or shortlist configuration")
    if not 1<=stages<=6 or geologies_per_cohort<1 or not 0<positive_rate<=1 or pipe_multiple<=0:
        raise ValueError("Invalid case settings")
    out.mkdir(parents=True,exist_ok=True)
    spec=settings(config)
    exclude={41033,41050,141047,241001,241032,241041,241042,241049,2041007,2141000,
             2141027,2141036,2141045,2141058}
    exclude.update(excluded_geologies)
    samples=list(read_geologies(tr,data,cohorts,geologies_per_cohort,exclude))
    (out/"scenario.json").write_text(json.dumps(dict(
        selected=[(c,g) for c,g,_ in samples],excluded=sorted(exclude),selection="high archived pressure within retrospective test split",
        operator_counts=n_ops,layouts=layouts,stages=stages,k=k,pool=pool,cap_mpa=5.,
        rate_fraction=positive_rate,capacity_multiple=pipe_multiple,
        state_source="neural shortlist verified trajectory",
        equilibrium_scope="one-stage payoff tables with direct unilateral solver verification"),indent=2))
    decisions=[]
    deviations_rows=[]
    pressure_rows=[]
    start=perf_counter()
    for (cohort,gid,geo),n,layout in product(samples,n_ops,layouts):
        a,b,c=run_case(geo,gid,cohort,n,layout,spec,tr,members,device,stages,k,pools,5e6,1.,
                       positive_rate,pipe_multiple,batch_size)
        decisions+=a
        deviations_rows+=b
        pressure_rows+=c
        pd.DataFrame(decisions).to_csv(out/"paired_decisions.csv",index=False)
        pd.DataFrame(deviations_rows).to_csv(out/"equilibrium_verification.csv",index=False)
        pd.DataFrame(pressure_rows).to_csv(out/"pressure_predictions.csv",index=False)
        print(f"{cohort} {gid} N={n} {layout} done at {(perf_counter()-start)/60:.1f} min",flush=True)
    f=pd.DataFrame(decisions)
    totals=f.groupby(["method","pool","operators"]).agg(states=("stage","size"),
        cap_feasible=("chosen_feasible","sum"),fallbacks=("fallback","sum"),
        peak_mpa=("peak_mpa","mean"),mean_mass_kg=("mass_kg","mean"),mean_regret=("regret","mean"),
        calls=("solver_calls","sum"),seconds=("measured_seconds","sum"),
        full_menu_calls=("full_solver_calls","sum"),
        full_menu_seconds=("full_solver_seconds","sum")).reset_index()
    totals["speedup_vs_full_menu"]=totals.full_menu_seconds/totals.seconds
    totals["seconds_saved_vs_full_menu"]=totals.full_menu_seconds-totals.seconds
    totals.to_csv(out/"method_summary.csv",index=False)
    keys=["cohort","geology","operators","layout","stage"]
    baseline=f[f.method=="neural_top_k"].set_index(keys)
    reference=f[f.pool==pools[0]].set_index(keys)
    comparisons=[]
    for pool,arm in f[f.pool>0].groupby("pool"):
        physics=arm.set_index(keys)
        paired=pd.DataFrame({
            "cap_stress":baseline.actions_near_cap.gt(0),
            "near_cap_actions":baseline.actions_near_cap,
            "above_cap_actions":baseline.solver_breaches,
            "both_feasible":baseline.chosen_feasible & physics.chosen_feasible,
            "action_changed":baseline.chosen.fillna(-1).ne(physics.chosen.fillna(-1)),
            "added_headroom_mpa":baseline.peak_mpa-physics.peak_mpa,
            "change_in_mass_kg":physics.mass_kg-baseline.mass_kg,
            "change_in_score_regret":physics.regret-baseline.regret,
            "change_in_solver_calls":physics.solver_calls-baseline.solver_calls,
            "change_in_seconds":physics.measured_seconds-baseline.measured_seconds,
            "added_headroom_vs_smallest_pool_mpa":reference.peak_mpa-physics.peak_mpa,
            "regret_change_vs_smallest_pool":physics.regret-reference.regret,
            "mass_change_vs_smallest_pool_kg":physics.mass_kg-reference.mass_kg,
            "extra_seconds_vs_smallest_pool":physics.measured_seconds-reference.measured_seconds,
            "remaining_gap_to_oracle_mpa":(physics.peak_mpa-physics.oracle_peak_mpa).where(
                physics.regret.abs().le(1e-8)),
        })
        comparisons.append(paired.assign(pool=pool))
    pd.concat(comparisons).to_csv(out/"matched_deltas.csv")
    return totals
