"""Payoff accounting, exhaustive pure deviations and paired robustness checks."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

from phase4_engine import ACTIONS, COHORTS, SITES

TOL = 1e-9
COST = {"vertical":.55,"short":.50,"horizontal":.85}
# price / delivered tonne, capital multiplier, cost / requested tonne
ECON = {"central":(1.,1.,.08),"no_booking":(1.,1.,0.),
        "low_credit":(.45,1.5,.08),"high_booking":(1.,1.,.20)}
RULES = {"open":(20.,np.inf),"screen":(20.,.35),"spacing":(100.,np.inf),
         "wide":(150.,np.inf)}
KEY = ["scenario","cohort","rep"]


def separation(a,b):
    """Minimum plan-view distance between axis-aligned completion traces."""
    if "out" in (a,b):
        return np.inf
    sites = [SITES[i][s.split("-")[0]] for i,s in enumerate((a,b))]
    dx,dy = np.abs(np.subtract(*sites))
    return float(np.hypot(max(0,dx-50*sum("horizontal" in s for s in (a,b))),dy))


def payoff(action, kg, requested, econ):
    if action=="out":
        return 0.
    site,completion,_ = action.split("-")
    price,multiplier,booking = ECON[econ]
    capital = COST[completion]+(.04 if site=="outer" else 0.)
    return (price-.12)*kg/1000 - booking*requested/1000 - multiplier*capital - .08


def solve(ua,ub,allowed):
    """Feasible pure NE, planner maximizers, unilateral gains; axes A then B."""
    if not allowed.any():
        raise ValueError("No feasible profiles")
    welfare = ua+ub
    best_a = np.where(allowed,ua,-np.inf).max(axis=0,keepdims=True)
    best_b = np.where(allowed,ub,-np.inf).max(axis=1,keepdims=True)
    gain = np.where(allowed,np.maximum(best_a-ua,best_b-ub),np.nan)
    stable = allowed & (gain<=TOL)
    efficient = allowed & (welfare>=welfare[allowed].max()-TOL)
    return stable, efficient, gain


def pairs(mask):
    return ["|".join((ACTIONS[i],ACTIONS[j])) for i,j in zip(*np.nonzero(mask))]


def table(group,econ):
    idx = pd.MultiIndex.from_product([ACTIONS,ACTIONS],names=["A","B"])
    t = group.set_index(["A","B"]).reindex(idx).reset_index()
    if len(group)!=len(idx) or t.isna().any().any():
        raise ValueError("Need a complete, unique joint menu")
    t["spacing_ft"] = [separation(a,b) for a,b in zip(t.A,t.B)]
    for p in ("A","B"):
        t["u"+p] = [payoff(a,x,y,econ) for a,x,y in
                     zip(t[p],t[p+"_kg"],t[p+"_request"])]
    return t


def evaluate(t,rule,allowed_override=None):
    spacing,cap = RULES[rule]
    size = len(ACTIONS)
    def matrix(k):
        return t[k].to_numpy().reshape(size,size)
    allowed = (matrix("spacing_ft")>=spacing)&(matrix("peak")<=cap+1e-10)
    if allowed_override is not None:
        allowed &= allowed_override
    ua,ub = matrix("uA"),matrix("uB")
    ne,planner,gain = solve(ua,ub,allowed)
    welfare = ua+ub
    optimum = welfare[planner].max()
    best = welfare[ne].max() if ne.any() else np.nan
    worst = welfare[ne].min() if ne.any() else np.nan
    result = dict(allowed=int(allowed.sum()), nash=int(ne.sum()),planner_count=int(planner.sum()),
        nash_profiles=json.dumps(pairs(ne)),planner_profiles=json.dumps(pairs(planner)),
        planner_welfare=optimum,best_nash=best,worst_nash=worst,
        best_gap=optimum-best,worst_gap=optimum-worst,over_screen=int((ne&(matrix("peak")>.35+1e-10)).sum()),
        planner_stable=bool((ne&planner).any()),
        min_planner_deviation_gain=float(gain[planner].min()),
        min_feasible_deviation_gain=float(np.nanmin(gain)))
    detail = t.assign(feasible=allowed.ravel(),nash=ne.ravel(),planner=planner.ravel(),
                      deviation_gain=gain.ravel(),welfare=welfare.ravel())
    return result,detail


def compare(games):
    cols = ["cohort","rep","economics","rule"]
    base = games[games.scenario=="base"].set_index(cols)
    rows = []
    for r in games[games.scenario!="base"].to_dict("records"):
        b = base.loc[tuple(r[c] for c in cols)]
        entry = {c:r[c] for c in KEY+["economics","rule"]}
        for field in ("nash","planner"):
            x,y = [set(json.loads(s[field+"_profiles"])) for s in (r,b)]
            entry[field+"_same"] = x==y
            entry[field+"_overlap"] = bool(x&y)
        entry["abs_welfare_change"] = abs(r["planner_welfare"]-b.planner_welfare)
        rows.append(entry)
    return pd.DataFrame(rows)


def analyse(out):
    data = pd.read_csv(out/"profiles.csv")
    if not np.allclose(data.A_kg+data.B_kg,data.mass,rtol=0,atol=1e-6):
        raise ValueError("Operator ledger mismatch")
    games,details = [],[]
    for key,group in data.groupby(KEY):
        for econ in ECON:
            t = table(group,econ)
            for rule in RULES:
                result,d = evaluate(t,rule)
                games.append(dict(zip(KEY,key),economics=econ,rule=rule,**result))
                if econ=="central":
                    details.append(d.assign(rule=rule))
    g = pd.DataFrame(games)
    g.to_csv(out/"games.csv",index=False)
    pd.concat(details).to_csv(out/"central_profiles.csv",index=False)
    comparisons = compare(g)
    if len(comparisons):
        comparisons.to_csv(out/"robustness.csv",index=False)
    # Choose actions before observing geology. Each cohort has weight 1/5.
    # The pressure screen must hold on every selected map, not just in expectation.
    base = data[data.scenario=="base"].copy()
    if set(base.cohort)!=set(COHORTS):
        raise ValueError("Missing geology cohort")
    scenarios = {"equal":[1,1,1,1,1],"stress":[1,1,3,1,3],"friendly":[3,1,1,1,1]}
    pooled = []
    for mix,weights in scenarios.items():
        counts = base.groupby("cohort").rep.nunique()
        probs = {c:w/sum(weights)/counts[c] for c,w in zip(COHORTS,weights)}
        outcomes = []
        for _,group in base.groupby(KEY):
            t = table(group,"central")
            outcomes.append(t.assign(weight=probs[group.cohort.iloc[0]]))
        expected = outcomes[0][["A","B","spacing_ft"]].copy()
        for field in ("uA","uB"):
            expected[field] = sum(t[field]*t.weight for t in outcomes)
        expected["peak"] = np.maximum.reduce([t.peak.to_numpy() for t in outcomes])
        for rule in RULES:
            result,e = evaluate(expected,rule)
            oracle = g[(g.scenario=="base")&(g.economics=="central")&(g.rule==rule)]
            perfect = (oracle.cohort.map(probs)*oracle.planner_welfare).sum()
            pooled.append(dict(mix=mix,rule=rule,oracle=perfect,
                               information_value=perfect-result["planner_welfare"],**result))
    pd.DataFrame(pooled).to_csv(out/"uncertainty.csv",index=False)
    print(g[(g.scenario=="base")&(g.economics=="central")].groupby("rule").agg(
        maps=("rep","size"),nash=("nash","sum"),over=("over_screen","sum"),
        stable=("planner_stable","sum"),mean_gap=("best_gap","mean")))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    analyse(**vars(parser.parse_args()))
