"""Two-operator feedback comparisons on fixed sites, using simulator outcomes."""
from functools import lru_cache
import hashlib
import json
import time

import numpy as np

from deep_static import TOL, write_csv
from dynamic import FiniteGame, audit, open_loop, solve
from reservoir import load_geologies, load_settings, reservoir_reference
from run import dump


def with_charge(game,cap,rate):
    """Add a unilateral pressure-harm charge. Resource welfare excludes transfers."""
    def harm(pressure):
        return (max(0.,pressure-cap)/1e6)**2
    def transition(state,p):
        child,reward,info=game.transition(state,p)
        current=harm(info["pressure_pa"])
        transfer=[]
        for i in range(2):
            absent=list(p)
            absent[i]=0
            reference=game.transition(state,tuple(absent))[2]["pressure_pa"]
            transfer.append(rate*(current-harm(reference)))
        return child,reward-np.asarray(transfer),dict(info,pressure_transfers=transfer)
    return FiniteGame(game.actions,transition,game.horizon,game.discount)


def planner(game,cap,lookahead):
    """Reference allocating the best joint action under a one-period pressure cap."""
    eye=np.eye(len(game.actions))
    @lru_cache(None)
    def rec(state,depth):
        if depth==0:
            return 0.,None
        choices=[]
        for p in game.profiles:
            following,_,info=game.transition(state,p)
            if info["pressure_pa"]<=cap:
                value=info["welfare"]+game.discount*rec(following,depth-1)[0]
                choices.append((value,-info["pressure_pa"],p))
        if choices:
            value,_,selected=max(choices)
            return value,selected
        # A pre-existing pressure breach may leave no feasible control.
        # Shut in explicitly and record the breach on the resulting trace.
        return -np.inf,(0,0)
    def policy(state,remaining):
        p=rec(state,min(remaining,lookahead))[1]
        return eye[p[0]],eye[p[1]]
    return policy


def summarize_path(game,result,cap):
    """Evaluate each supported future path and account for institutional transfers."""
    expected_mass=np.zeros(2)
    transfers=np.zeros(2)
    breach_probability=0.
    worst_pressure=0.
    welfare=0.
    for trace in result["trajectories"]:
        prob=trace["probability"]
        state=()
        breached=False
        for stage,p in enumerate(trace["path"]):
            state,_,info=game.transition(state,p)
            expected_mass+=prob*np.asarray(info["mass_by_operator"])
            transfers+=prob*game.discount**stage*np.asarray(info.get("pressure_transfers",[0.,0.]))
            pressure=info["pressure_pa"]
            worst_pressure=max(worst_pressure,pressure)
            breached=breached or pressure>cap
        breach_probability+=prob*breached
        welfare+=prob*trace["discounted_welfare"]
    return dict(welfare=welfare,mass_0=expected_mass[0],mass_1=expected_mass[1],
                private_0=result["root_payoff"][0],private_1=result["root_payoff"][1],
                transfer_0=transfers[0],transfer_1=transfers[1],
                peak_mpa=worst_pressure/1e6,breach_probability=breach_probability)


def budgeted_reference(geo,settings,horizon,menu,budget):
    original,root=reservoir_reference(geo,settings,horizon,fractions=menu,accrue_credit=True)
    def transition(state,p):
        if original.transition.cache_info().misses>=budget:
            # Stop rather than silently shorten the evaluated horizon.
            raise RuntimeError(f"Physical transition budget {budget} exhausted")
        return original.transition(state,p)
    return FiniteGame(menu,transition,horizon,original.discount),root,original


def run_dynamic(data,out,cohorts,per_cohort=1,run_six=True,six_limit=2,budget=4800,
                dispatches=("proportional","fixed_equal"),charges=(.5,1.,2.)):
    out.mkdir(parents=True,exist_ok=True)
    settings=load_settings(data)
    cfg_path=data/"dataset_config.json"
    dump(out/"dynamic_provenance.json",dict(dataset=str(data),
        dataset_config_sha256=hashlib.sha256(cfg_path.read_bytes()).hexdigest(),tol=TOL,
        cohorts=cohorts,geologies_per_cohort=per_cohort,discount=.95,cap_pa=settings["pressure_cap_pa"],
        dispatches=dispatches,charges=charges,six_limit=six_limit,physical_budget_per_scenario=budget))
    geologies=load_geologies(data,list(cohorts),per_cohort)
    rows=[]
    six_ids=[]
    for cohort in cohorts:
        chosen=next((g for g in geologies if g["cohort"]==cohort),None)
        if chosen is not None and len(six_ids)<six_limit:
            six_ids.append(chosen["geology_seed"])
    for geology in geologies:
        gid=int(geology["geology_seed"])
        for horizon,menu in [(3,(0.,.5,1.)),(6,(0.,.5))]:
            if horizon==6 and (not run_six or gid not in six_ids):
                continue
            for dispatch in dispatches if horizon==3 else ("proportional",):
                cap=settings["pressure_cap_pa"]
                scenario=dict(settings,dispatch_rule=dispatch)
                game,root,original=budgeted_reference(geology,scenario,horizon,menu,budget)
                policy_specs=[("myopic",game,"payoff",1),("receding_2",game,"payoff",2)]
                if horizon==3:
                    policy_specs += [("exact_payoff",game,"payoff",None),("exact_regulator",game,"regulator",None)]
                    policy_specs += [(f"charge_{rate:g}",with_charge(game,cap,rate),"payoff",None) for rate in charges]
                else:
                    policy_specs += [(f"charge_{rate:g}_receding",with_charge(game,cap,rate),"payoff",2)
                                     for rate in charges[:1]]
                details={}
                for name,current,selection,depth in policy_specs+[
                        ("coordinator_under_cap",game,"planner",2),
                        *(([("open_loop",game,"open_loop",0)]) if horizon==3 else [])]:
                    t=time.monotonic()
                    key=dict(cohort=geology["cohort"],geology=gid,horizon=horizon,dispatch=dispatch,policy=name)
                    try:
                        table=None
                        if selection=="planner":
                            policy=planner(current,cap,depth)
                        elif selection=="open_loop":
                            policy,table=open_loop(current,root,TOL)
                        else:
                            policy,table=solve(current,root,selection,TOL,depth)
                        result=audit(current,root,policy,include_off_path=depth is None,two_stage=True)
                        if depth is None and result["maximum_one_shot"]>TOL*10:
                            raise RuntimeError("Full-horizon policy failed its independent deviation audit")
                        values=summarize_path(current,result,cap)
                        row=dict(**key,**values,one_shot_gain=result["maximum_on_path"],
                            exact_all_state_gain=result["maximum_one_shot"] if depth is None else None,
                            block_2_gain=result["maximum_two_stage"],
                            physical_transitions=original.transition.cache_info().misses,
                            wall_s=time.monotonic()-t,status="complete")
                        details[name]=dict(result=result,summary=row)
                        if isinstance(table,dict) and selection not in ("planner","open_loop"):
                            details[name]["continuations"]=[dict(state=state,depth=left,**value)
                                                           for (state,left),value in table.items()]
                        elif table is not None:
                            details[name]["schedule_game"]=table
                    except RuntimeError as error:
                        row=dict(**key,status="incomplete",reason=str(error),
                                 physical_transitions=original.transition.cache_info().misses)
                        details[name]={"summary":row}
                    rows.append(row)
                    print(f"{geology['cohort']} {gid} {horizon}-stage {dispatch} {name}: {row['status']}",flush=True)
                    write_csv(out/"dynamic_policy_summary.csv",rows)
                    dump(out/f"dynamic_{gid}_h{horizon}_{dispatch}.json",details)
    return rows
