"""Small-game mixed Nash support enumeration using NumPy alone."""
from itertools import combinations, product
import hashlib
import json
from pathlib import Path
import numpy as np

from deep_static import write_csv
from run import dump,load_archive


def positive_distribution(payoff, own, support, tolerance=1e-8):
    """Find a feasible opponent mix that maximizes its smallest support weight."""
    restricted=payoff[:,support]
    differences=restricted-restricted[own[0]]
    differences=differences/max(1.,np.abs(differences).max())
    k=len(support)
    others=sorted(set(range(len(payoff)))-set(own))
    eq=np.vstack([np.r_[np.ones(k),0.],np.c_[differences[list(own)],np.zeros(len(own))]])
    rhs=np.r_[1.,np.zeros(len(own))]
    inequalities=np.vstack([np.c_[differences[others],np.zeros(len(others))],
                            np.c_[-np.eye(k),np.ones(k)],np.r_[np.zeros(k),-1.]])
    free=k+1-np.linalg.matrix_rank(eq,tol=1e-11)
    best=None
    for active in combinations(range(len(inequalities)),free):
        design=np.vstack([eq,inequalities[list(active)]])
        if np.linalg.matrix_rank(design,tol=1e-11)!=k+1:
            continue
        y=np.r_[rhs,np.zeros(len(active))]
        vertex,_,_,_=np.linalg.lstsq(design,y,rcond=1e-11)
        if np.max(abs(eq@vertex-rhs))>1e-9 or np.max(inequalities@vertex)>1e-9:
            continue
        if vertex[-1]>tolerance and (best is None or vertex[-1]>best[-1]):
            best=vertex
    if best is None:
        return None
    distribution=np.zeros(payoff.shape[1])
    distribution[list(support)]=best[:-1]/best[:-1].sum()
    return distribution


def mixed_representatives(u,w,tol=1e-8):
    """Find one representative per feasible non-pure two-player support pair."""
    m,n=u.shape[:2]
    rows=[s for k in range(1,m+1) for s in combinations(range(m),k)]
    cols=[s for k in range(1,n+1) for s in combinations(range(n),k)]
    results=[]
    for a,b in product(rows,cols):
        if len(a)==len(b)==1:
            continue
        y=positive_distribution(u[...,0],a,b,tol)
        if y is None:
            continue
        x=positive_distribution(u[...,1].T,b,a,tol)
        if x is None:
            continue
        v0=u[...,0]@y
        v1=x@u[...,1]
        gain=max(0.,float(v0.max()-x@v0),float(v1.max()-v1@y))
        if gain<=tol:
            results.append(dict(support_0=a,support_1=b,player_0=x.tolist(),player_1=y.tolist(),
                                welfare=float(x@w@y),max_unilateral_gain=gain))
    return results


def mixed_audit(archive,out):
    out.mkdir(parents=True,exist_ok=True)
    details=[]
    flat=[]
    for case in load_archive(archive):
        if case["key"]["n_operators"]!=2:
            continue
        mix=mixed_representatives(np.asarray(case["expected_payoffs"],dtype=float),
                                  np.asarray(case["expected_resource_welfare"],dtype=float))
        details.append(dict(case_id=case["case_id"],key=case["key"],mixed=mix))
        flat.append(dict(case_id=case["case_id"],supports=len(mix),
                         both_mix=any(len(x["support_0"])>1 and len(x["support_1"])>1 for x in mix),
                         largest_unilateral_gain=max((r["max_unilateral_gain"] for r in mix),default=None)))
    dump(out/"mixed_support_details.json",details)
    write_csv(out/"mixed_support_by_game.csv",flat)
    result=dict(two_player_games=len(flat),games_with_mixing=sum(r["supports"]>0 for r in flat),
                games_with_both_mixing=sum(r["both_mix"] for r in flat),
                support_representatives=sum(r["supports"] for r in flat),
                tolerance=1e-8,archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
    dump(out/"mixed_support_summary.json",result)
    return result
