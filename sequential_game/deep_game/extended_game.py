"""Additional finite equilibrium experiments on saved solver payoff tables."""
from pathlib import Path
import numpy as np

from deep_static import TOL, write_csv
from run import dump, load_archive
from static import correlation_lp, equilibria


def increasing_differences(u):
    """Minimum own-action/other-action cross-difference on an ordered rate grid."""
    minima=[]
    for i in range(u.shape[-1]):
        for j in range(u.shape[-1]):
            if i!=j:
                difference=np.diff(np.diff(u[...,i],axis=i),axis=j)
                if difference.size:
                    minima.append(float(difference.min()))
    return min(minima,default=0.)


def tremble_payoffs(u,epsilon):
    """Independent uniform action trembles around each intended profile."""
    mixed=u.copy()
    for i in range(u.shape[-1]):
        mixed=(1.-epsilon)*mixed+epsilon*mixed.mean(axis=i,keepdims=True)
    return mixed


def stackelberg(u,w,leader,pressure,cap,tol):
    """Pure commitment with optimistic or pessimistic follower tie-breaking."""
    follower=1-leader
    possible=[]
    for a in range(u.shape[leader]):
        options=[]
        for b in range(u.shape[follower]):
            p=(a,b) if leader==0 else (b,a)
            options.append(p)
        best=max(u[p+(follower,)] for p in options)
        possible.append([p for p in options if u[p+(follower,)]>=best-tol])
    optimistic=max((p for finalists in possible for p in finalists),
                   key=lambda p:(u[p+(leader,)],-np.ravel_multi_index(p,w.shape)))
    secured=[min(finalists,key=lambda p:(u[p+(leader,)],np.ravel_multi_index(p,w.shape)))
             for finalists in possible]
    pessimistic=max(secured,key=lambda p:(u[p+(leader,)],-np.ravel_multi_index(p,w.shape)))
    def row(profile):
        return dict(profile=profile,private_payoffs=u[profile],welfare=float(w[profile]),
                    peak_mpa=float(pressure[profile]/1e6),above_cap=bool(pressure[profile]>cap))
    return dict(leader=leader,optimistic=row(optimistic),pessimistic=row(pessimistic))


def randomized_updates(u, starts, rounds, rng,tol):
    """Random order per round; matched starts for random ties and inertia."""
    shape=u.shape[:-1]
    replies={}
    rows=[]
    for trial,start in enumerate(starts):
        generator=np.random.default_rng(rng+trial)
        orders=[generator.permutation(len(shape)) for _ in range(rounds)]
        draws=generator.random((rounds,len(shape)))
        for rule in ("keep_current","random_tie"):
            p=tuple(start)
            first=None
            ever_left=False
            switches=0
            t=0
            def best(player):
                key=p,player
                if key not in replies:
                    v=u[p[:player]+(slice(None),)+p[player+1:]+(player,)]
                    replies[key]=np.flatnonzero(v>=v.max()-tol)
                return replies[key]
            def is_nash():
                return all(p[i] in best(i) for i in range(len(shape)))
            for order,num in zip(orders,draws):
                if rule=="keep_current" and is_nash():
                    break
                for i,draw in zip(order,num):
                    if is_nash() and first is None:
                        first=t
                    elif first is not None and not is_nash():
                        ever_left=True
                    choices=best(i)
                    a=p[i] if rule=="keep_current" and p[i] in choices else int(choices[int(draw*len(choices))])
                    switches+=a!=p[i]
                    p=p[:i]+(a,)+p[i+1:]
                    t+=1
            end_nash=is_nash()
            if end_nash and first is None:
                first=t
            elif first is not None and not end_nash:
                ever_left=True
            rows.append(dict(rule=rule,trial=trial,initial=tuple(start),final=p,
                first_hit=first,ended_nash=end_nash,left_after_hit=ever_left,switches=switches,updates=t))
    return rows


def learning_paths(u,pressure,cap,w,iterations,seed):
    """Finite-table fictitious play and external-regret matching."""
    n=u.shape[-1]
    shape=u.shape[:-1]
    outputs=[]
    for mode in ("fictitious_play","regret_matching"):
        rng=np.random.default_rng(seed)
        played=[np.ones(k) for k in shape]
        regrets=[np.zeros(k) for k in shape]
        history=np.zeros(shape)
        checkpoints=[]
        for t in range(1,iterations+1):
            if mode=="fictitious_play":
                joint=np.ones(shape)
                for i,counts in enumerate(played):
                    reshape=[1]*n
                    reshape[i]=shape[i]
                    joint*= (counts/counts.sum()).reshape(reshape)
                actions=[]
                for i in range(n):
                    best=(u[...,i]*joint).sum(axis=tuple(j for j in range(n) if j!=i))
                    # Remove the player's own empirical factor. Others' frequencies stay fixed.
                    best/=played[i]/played[i].sum()
                    ids=np.flatnonzero(best>=best.max()-TOL)
                    actions.append(int(rng.choice(ids)))
            else:
                actions=[]
                for i,regret in enumerate(regrets):
                    positive=np.maximum(regret,0.)
                    weights=positive/positive.sum() if positive.sum()>0 else np.full(shape[i],1./shape[i])
                    actions.append(int(rng.choice(shape[i],p=weights)))
            p=tuple(actions)
            history[p]+=1
            for i in range(n):
                played[i][p[i]]+=1
                alternatives=u[p[:i]+(slice(None),)+p[i+1:]+(i,)]
                regrets[i]+=alternatives-u[p+(i,)]
            if t in {min(25,iterations),min(100,iterations),iterations}:
                q=history/t
                checkpoints.append(dict(iteration=t,cce_gap=max(0.,float(max(r.max() for r in regrets)/t)),
                    empirical_welfare=float((q*w).sum()),
                    empirical_breach_fraction=float(q[pressure>cap].sum())))
        outputs.append(dict(method=mode,checkpoints=checkpoints))
    return outputs


def run_suite(archive,out,starts=24,rounds=20,iterations=300,run_lp=False):
    out.mkdir(parents=True,exist_ok=True)
    cases=load_archive(archive)
    ledger=[]
    runs=[]
    learning_rows=[]
    for index,case in enumerate(cases):
        u=np.asarray(case["expected_payoffs"],dtype=float)
        w=np.asarray(case["expected_resource_welfare"],dtype=float)
        risk=np.asarray(case["pressure_geologies_pa"],dtype=float)
        pressure=risk.max(axis=0)
        cap=case["key"]["pressure_cap_pa"]
        feasible=pressure<=cap
        pure,_,_=equilibria(u,TOL)
        ref=w.max()
        safe_ref=float(w[feasible].max()) if feasible.any() else None
        best=max((float(w[p]) for p in pure),default=None)
        worst=min((float(w[p]) for p in pure),default=None)
        rate=case["key"]["action_menu"]=="rate"
        cross=increasing_differences(u) if rate else None
        trembles={}
        for eps in (.01,.05,.1):
            outcomes,_,_=equilibria(tremble_payoffs(u,eps),TOL)
            trembles[str(eps)]={"retained":len(set(pure)&set(outcomes)),"intended_pure_count":len(outcomes)}
        commitments=[stackelberg(u,w,i,pressure,cap,TOL) for i in range(2)] if u.shape[-1]==2 else []
        generator=np.random.default_rng(1207+index)
        origins=np.column_stack([generator.integers(k,size=starts) for k in u.shape[:-1]])
        for row in randomized_updates(u,origins,rounds,10700+index*starts,TOL):
            runs.append(dict(case_id=case["case_id"],operators=u.shape[-1],**row))
        if u.shape[-1]<=4:
            for diagnostic in learning_paths(u,pressure,cap,w,iterations,3600+index):
                for row in diagnostic["checkpoints"]:
                    learning_rows.append(dict(case_id=case["case_id"],operators=u.shape[-1],
                                              method=diagnostic["method"],**row))
        ledger.append(dict(case_id=case["case_id"],key=case["key"],pure_count=len(pure),
            minimum_increasing_difference=cross,increasing_differences=bool(cross>=-TOL) if rate else None,
            planner_welfare=float(ref),hard_cap_welfare=safe_ref,
            worst_nash_welfare=worst,best_nash_welfare=best,
            worst_nash_gap=float(ref-worst) if worst is not None else None,
            best_nash_gap=float(ref-best) if best is not None else None,
            worst_nash_breach_fraction=max((float(np.mean(risk[(slice(None),)+p]>cap)) for p in pure),default=None),
            trembles=trembles,commitments=commitments))
        if run_lp:
            ledger[-1]["ce"]=correlation_lp(u,w)
            ledger[-1]["cce"]=correlation_lp(u,w,coarse=True)
            if u.shape[-1]==2:
                from dynamic import stage_equilibria
                found,_=stage_equilibria(u,TOL,include_mixed=True)
                ledger[-1]["mixed_representatives"]=[dict(player_0=a,player_1=b,
                    welfare=float((np.outer(a,b)*w).sum()))
                    for a,b in found if (a>TOL).sum()>1 or (b>TOL).sum()>1]
        if (index+1)%50==0:
            print(f"Extended equilibrium cases {index+1}/{len(cases)}",flush=True)
    dump(out/"extended_equilibrium_details.json",ledger)
    write_csv(out/"extended_equilibrium_summary.csv",[{**row["key"],**{k:v for k,v in row.items()
                  if k not in ("key","trembles","commitments","ce","cce","mixed_representatives")}} for row in ledger])
    write_csv(out/"random_order_trials.csv",runs)
    write_csv(out/"learning_checkpoints.csv",learning_rows)
    summary=[]
    for n in sorted({r["operators"] for r in runs}):
        for rule in ("keep_current","random_tie"):
            group=[r for r in runs if r["operators"]==n and r["rule"]==rule]
            hits=[r for r in group if r["first_hit"] is not None]
            summary.append(dict(operators=n,rule=rule,starts=len(group),
                hits=len(hits),ended_nash=sum(r["ended_nash"] for r in group),
                left_after_hit=sum(r["left_after_hit"] for r in hits)))
    write_csv(out/"random_order_summary.csv",summary)
    return summary
