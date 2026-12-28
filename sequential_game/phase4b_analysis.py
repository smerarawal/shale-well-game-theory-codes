"""Recompute decision and grid diagnostics from completed checkpoints."""
import sys
import json
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from phase4b_replay import ACTIONS, recommendations, upper, utility, record
from phase4b_extra import MENU, expanded_well
from phase4_analysis import COST, solve, TOL

LIMIT = .35+1e-10
PAIRS = list(product(ACTIONS,repeat=2))
COSTS = dict(COST,deep=.58,cross=.85)


def distance(pair):
    if "out" in pair:
        return np.inf
    a,b = [expanded_well(i,x) for i,x in enumerate(pair)]
    gap = np.maximum(np.subtract(a.start_ft,b.end_ft),np.subtract(b.start_ft,a.end_ft))
    return np.linalg.norm(np.maximum(gap[:2],0))


def value(d,i,case):
    tag = "AB"[i]
    a = d[tag]
    if a=="out":
        return 0.
    site,k,_ = a.split("-")
    price = .7 if case=="low_price" else 1.
    access = dict(outer=.04,inner=0.,third=.02)[site]
    if case=="third_premium" and site=="third":
        access += .25
    capital = COSTS[k]*(.55 if case=="lateral_discount" and k in ("horizontal","cross") else 1.)
    if case=="B_cost":
        capital *= 1+.5*i
    return (price-.12)*d[tag+"_kg"]/1000-.08*d[tag+"_request"]/1000-capital-access-.08


def games(data,key):
    pairs = list(product(MENU,repeat=2))
    def matrix(fn):
        return np.array([fn(p) for p in pairs]).reshape(len(MENU),-1)
    dist = matrix(distance)
    peak = matrix(lambda p:data[p]["peak"])
    for case in ("central","low_price","third_premium","lateral_discount","B_cost"):
        ua,ub = [matrix(lambda p:value(data[p],i,case)) for i in range(2)]
        for rule,spacing,cap in (("open",20,np.inf),("screen",20,LIMIT),("wide_screen",150,LIMIT)):
            ok = (dist>=spacing)&(peak<=cap)
            old = None
            for n in (len(ACTIONS),len(MENU)):
                s = np.s_[:n,:n]
                ne,pl,gain = solve(ua[s],ub[s],ok[s])
                def profiles(mask):
                    return sorted("|".join((MENU[i],MENU[j])) for i,j in zip(*np.nonzero(mask)))
                sets = profiles(ne),profiles(pl)
                best = (ua[s]+ub[s])[pl].max()
                if old is None:
                    old = sets,best
                yield dict(**key,case=case,rule=rule,n=n,nash=ne.sum(),planner=pl.sum(),
                           nash_ids=json.dumps(sets[0]),planner_ids=json.dumps(sets[1]),
                           nash_changed=sets[0]!=old[0][0],planner_changed=sets[1]!=old[0][1],
                           third_ne=any("third" in p for p in sets[0]),
                           third_pl=any("third" in p for p in sets[1]),
                           welfare=best,improvement=best-old[1],above=(ne&(peak[s]>LIMIT)).sum())


def audit(data,row,key,ceilings,dev):
    cap = LIMIT if row.rule=="screen" else np.inf
    u = {p:utility(d) for p,d in data.items()}
    if any((v>ceilings[p]+1e-8).any() for p,v in u.items()):
        raise ValueError("Invalid dispatch bound")
    best = max(v.sum() for p,v in u.items() if data[p]["peak"]<=cap)
    if any(v.sum()>=best-TOL for p,v in ceilings.items() if p not in u):
        raise ValueError("Missing possible planner maximizer")
    planners = sorted("|".join(p) for p,v in u.items()
                      if data[p]["peak"]<=cap and v.sum()>=best-TOL)
    for role in ("nash","planner"):
        for pair in json.loads(getattr(row,role+"_profiles")):
            p = tuple(pair.split("|"))
            info = dict(**key,rule=row.rule,role=role,pair=pair)
            feasible = data[p]["peak"]<=cap
            gains = [0.]
            for i,x in enumerate(p):
                for action in ACTIONS:
                    if action==x:
                        continue
                    q = (action,p[1]) if i==0 else (p[0],action)
                    allowed = data[q]["peak"]<=cap
                    diff = u[q][i]-u[p][i]
                    if allowed:
                        gains.append(diff)
                    dev.append(dict(**info,operator=i,alternative=action,allowed=allowed,
                                    incumbent_allowed=feasible,delta=diff,peak=data[q]["peak"]))
            yield dict(**info,feasible=feasible,gain=max(gains) if feasible else np.nan,
                       stable=feasible and max(gains)<=TOL,optimal=pair in planners,
                       welfare=u[p].sum(),best=best,planner_ids=json.dumps(planners),
                       regret=best-u[p].sum() if feasible else np.nan)


def compare(a,b):
    d = dict(pressure=abs(a["peak"]-b["peak"]),
             mass_pct=100*abs(a["mass"]-b["mass"])/max(b["mass"],1e-12),
             dissolved_pp=100*abs(a["fraction"]-b["fraction"]),
             mobile=abs(a["mobile"]-b["mobile"]),
             closure_pp=100*abs(a["close"]/max(1,a["mass"])-b["close"]/max(1,b["mass"])),
             same=(a["peak"]<=LIMIT)==(b["peak"]<=LIMIT))
    d["passes"] = (d["same"] and d["pressure"]<=.01 and d["mass_pct"]<=2 and
                   max(d["dissolved_pp"],d["closure_pp"])<=5 and d["mobile"]<=.02)
    return d


def run(prior,out):
    g = pd.read_csv(prior/"games.csv")
    picks = recommendations(g)
    base = g[(g.scenario=="base")&(g.economics=="central")&g.rule.isin(["open","screen"])]
    ceilings = {p:upper(*p) for p in PAIRS}
    decisions,dev,grid,expanded,profiles = [],[],[],[],[]
    for (c,r),pairs in sorted(picks.items()):
        key = dict(cohort=c,rep=r)
        data = {}
        for i,a in enumerate(ACTIONS):
            for j,b in enumerate(ACTIONS):
                raw = json.loads((prior/f"{c}_{r}_base"/f"{i:02}_{j:02}.json").read_text())
                if (a,b)!=(raw["A"],raw["B"]):
                    raise ValueError("Wrong original menu")
                data[a,b] = dict(**key,A=a,B=b,**record(raw["rows"]))
        checks = {(8,0.):data.copy(),(12,0.):{},(16,0.):{}}
        for folder in ("replay","supports","extra"):
            for path in (out/folder).glob(f"{c}_{r}_*.json"):
                d = json.loads(path.read_text())
                target = data if folder=="extra" else checks.setdefault((d["grid"],d.get("width",0.)),{})
                p = d["A"],d["B"]
                if (d["cohort"],d["rep"])!=(c,r) or p in target:
                    raise ValueError(path)
                target[p] = d
        expanded.extend(games(data,key))
        for (n,w),table in checks.items():
            if w==0:
                for row in base[(base.cohort==c)&(base.rep==r)].itertuples():
                    results = list(audit(table,row,dict(**key,grid=n),ceilings,dev))
                    if n==8 and any(not x["stable" if x["role"]=="nash" else "optimal"] for x in results):
                        raise ValueError("Baseline mismatch")
                    decisions.extend(results)
            profiles.extend(dict(d,grid=n,width=w) for d in table.values())
        for w in (0.,.5,1.):
            for lo,hi in ((8,12),(8,16),(12,16)):
                for p in sorted(pairs):
                    grid.append(dict(**key,pair="|".join(p),width=w,lo=lo,hi=hi,
                                     **compare(checks[lo,w][p],checks[hi,w][p])))
    for name,rows in dict(decisions=decisions,deviations=dev,grid=grid,expanded=expanded,
                          simulated=profiles).items():
        df = pd.DataFrame(rows)
        df.to_csv(out/f"{name}.csv",index=False)
        if name=="decisions":
            print(df.groupby(["grid","rule","role"]).agg(count=("pair","size"),feasible=("feasible","sum"),
                   stable=("stable","sum"),optimal=("optimal","sum"),gain=("gain","max"),regret=("regret","max")).to_string())
        if name=="grid":
            print(df.groupby(["width","lo","hi"]).agg({**{k:"max" for k in ("pressure","mass_pct","dissolved_pp","closure_pp","mobile")},"same":"sum","passes":"sum"}).to_string())
        if name=="expanded":
            print(df[df.n==17].groupby(["case","rule"])[["nash_changed","planner_changed","third_ne","third_pl","improvement"]].sum().to_string())


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
