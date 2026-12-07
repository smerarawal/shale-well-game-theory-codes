"""Game-first analysis: exact static basin maps and cap-conditioned equilibria."""
import csv
from pathlib import Path

import numpy as np
from run import dump, load_archive
from static import equilibria

TOL=1e-8


def update_maps(u, tol):
    """Precompute deterministic inertia-preserving best replies."""
    shape=u.shape[:-1]
    ids=np.arange(np.prod(shape)).reshape(shape)
    coordinates=np.indices(shape).reshape(len(shape),-1)
    replies=[]
    for i in range(len(shape)):
        values=u[...,i]
        best=values.max(axis=i,keepdims=True)
        canonical=np.broadcast_to((values>=best-tol).argmax(axis=i,keepdims=True),shape)
        replies.append(np.where(values>=best-tol,coordinates[i].reshape(shape),canonical).ravel())
    simultaneous=ids[tuple(replies)]
    current=ids.ravel().copy()
    for i in range(len(shape)):
        coords=list(coordinates[:,current])
        coords[i]=replies[i][current]
        current=ids[tuple(coords)]
    return {"cyclic_inertia":current,"synchronous_inertia":simultaneous}


def basins(successors, equilibrium_ids):
    """Exact terminal classification for one deterministic sweep map."""
    destinations={}
    for start in range(len(successors)):
        path=[]
        positions={}
        node=start
        while node not in destinations and node not in positions and node not in equilibrium_ids:
            positions[node]=len(path)
            path.append(node)
            node=int(successors[node])
        if node in equilibrium_ids:
            outcome=("equilibrium",node)
        elif node in destinations:
            outcome=destinations[node]
        else:
            outcome=("cycle",tuple(sorted(path[positions[node]:])))
        for visited in path:
            destinations[visited]=outcome
        destinations[start]=outcome
    sizes={}
    for outcome in destinations.values():
        sizes[outcome]=sizes.get(outcome,0)+1
    return sizes


def safe_equilibria(u,feasible,tol):
    """Generalized Nash: a unilateral switch must preserve joint cap feasibility."""
    gains=[]
    for i in range(u.shape[-1]):
        own=u[...,i]
        best=np.where(feasible,own,-np.inf).max(axis=i,keepdims=True)
        gains.append(np.where(feasible,best-own,np.inf))
    regret=np.max(gains,axis=0)
    return [tuple(p) for p in np.argwhere(feasible & (regret<=tol))]


def static_case(case,tol=TOL):
    u=np.asarray(case["expected_payoffs"],dtype=float)
    w=np.asarray(case["expected_resource_welfare"],dtype=float)
    pressure=np.max(case["pressure_geologies_pa"],axis=0)
    mass=np.asarray(case["injected_geologies_kg"]).mean(axis=0)
    cap=case["key"]["pressure_cap_pa"]
    feasible=pressure<=cap
    pure,strict,regrets=equilibria(u,tol)
    gne=safe_equilibria(u,feasible,tol)
    ids={int(np.ravel_multi_index(p,w.shape)) for p in pure}
    maps=update_maps(u,tol)
    dynamics={}
    for name,successors in maps.items():
        exact=basins(successors,ids)
        dynamics[name]=dict(starts=w.size,settled=sum(n for (kind,_),n in exact.items() if kind=="equilibrium"),
            equilibrium_basins=[dict(profile=np.unravel_index(k,w.shape),starts=n)
                                for (kind,k),n in exact.items() if kind=="equilibrium"],
            cycles=[dict(profiles=[np.unravel_index(p,w.shape) for p in k],length=len(k),starts=n)
                    for (kind,k),n in exact.items() if kind=="cycle"])
    def summarize(profiles):
        return [dict(profile=p,welfare=float(w[p]),worst_peak_mpa=float(pressure[p]/1e6),
                     expected_mass_kg_by_player=mass[p],private_payoffs=u[p],
                     gain_if_unconstrained=float(regrets[p])) for p in profiles]
    best=float(w.max())
    safe_best=float(w[feasible].max()) if feasible.any() else None
    safe_pure=[p for p in pure if feasible[p]]
    cap_opt=[tuple(p) for p in np.argwhere(feasible & (abs(w-safe_best)<=tol))] if feasible.any() else []
    gne_best=max((float(w[p]) for p in gne),default=None)
    gne_worst=min((float(w[p]) for p in gne),default=None)
    return dict(case_id=case["case_id"],key=case["key"],profiles=w.size,
        cap_feasible_fraction=float(feasible.mean()),pure_count=len(pure),strict_count=len(strict),
        unsafe_pure_count=len(pure)-len(safe_pure),generalized_nash_count=len(gne),
        welfare_unconstrained=best,welfare_coordinated_under_cap=safe_best,
        welfare_cost_of_cap=best-safe_best if safe_best is not None else None,
        safe_gne_best_welfare=gne_best,safe_gne_worst_welfare=gne_worst,
        best_gne_welfare_gap=safe_best-gne_best if gne_best is not None else None,
        worst_gne_welfare_gap=safe_best-gne_worst if gne_worst is not None else None,
        pure_outcomes=summarize(pure),safe_gne_outcomes=summarize(gne),
        coordinated_cap_outcomes=summarize(cap_opt),dynamics=dynamics)


def archive_study(archive,out):
    rows=[static_case(case) for case in load_archive(archive)]
    out.mkdir(parents=True,exist_ok=True)
    dump(out/"static_game_details.json",rows)
    flat=[]
    for x in rows:
        row={k:v for k,v in x.items() if k not in
             {"key","pure_outcomes","safe_gne_outcomes","coordinated_cap_outcomes","dynamics"}}
        row.update(x["key"])
        for name,t in x["dynamics"].items():
            row[f"{name}_settled_fraction"]=t["settled"]/t["starts"]
            row[f"{name}_cycle_basins"]=len(t["cycles"])
        flat.append(row)
    write_csv(out/"static_game_summary.csv",flat)
    groups=[]
    for n in sorted({r["n_operators"] for r in flat}):
        a=[r for r in flat if r["n_operators"]==n]
        groups.append(dict(operators=n,cases=len(a),cases_with_unsafe_pure=sum(r["unsafe_pure_count"]>0 for r in a),
                           cases_without_safe_ordinary_nash=sum(r["unsafe_pure_count"]==r["pure_count"]
                                                                and r["pure_count"]>0 for r in a),
                           cases_with_gne=sum(r["generalized_nash_count"]>0 for r in a),
                           cases_with_positive_worst_gne_gap=sum((r["worst_gne_welfare_gap"] or 0.)>TOL for r in a),
                           cases_with_sync_cycles=sum(r["synchronous_inertia_cycle_basins"]>0 for r in a),
                           cyclic_mean_settlement=np.mean([r["cyclic_inertia_settled_fraction"] for r in a]),
                           synchronous_mean_settlement=np.mean([r["synchronous_inertia_settled_fraction"] for r in a])))
    write_csv(out/"static_by_operator_count.csv",groups)
    return groups


def write_csv(path,rows):
    if not rows:
        return
    columns=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",encoding="utf-8",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
