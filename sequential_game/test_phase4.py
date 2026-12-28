"""Regression and independent enumeration checks for Phase 4."""
import json

import numpy as np
import pytest

from phase4_engine import (ACTIONS, PIPE, RATE, cached, dispatch, simulate,
                           geology, upscale, well)
from phase4_analysis import solve, payoff, separation


def test_menu():
    assert len(ACTIONS)==len(set(ACTIONS))==13
    assert well(0,"out") is None
    assert min(separation(a,b) for a in ACTIONS for b in ACTIONS)==pytest.approx(np.hypot(10,20))
    assert separation("inner-horizontal-full","inner-horizontal-full")<100
    assert separation("inner-vertical-full","inner-vertical-full")>100


def test_dispatch():
    for a in ACTIONS:
        for b in ACTIONS:
            for stage in range(1,7):
                req,q = dispatch((a,b),stage,PIPE)
                assert np.isclose(q.sum(),min(req.sum(),PIPE),atol=1e-16)
                assert (q<=req).all()
                if min(req)>0:
                    assert q[0]/req[0]==pytest.approx(q[1]/req[1])
    _,q = dispatch(("inner-vertical-full","outer-short-full"),1,PIPE)
    np.testing.assert_allclose(q,[.75*RATE]*2,atol=1e-16)


def test_no_development():
    rock = upscale(geology("friendly",0,None)[0],4)
    r = simulate(rock,("out","out"))
    assert len(r)==8 and all(t["mass_kg"]==0 and t["peak_MPa"]==0 for t in r)
    assert payoff("out",0,0,"central")==0


def test_pressure_and_mass():
    rock = upscale(geology("challenging",0,None)[0],4)
    rows = simulate(rock,("inner-vertical-full","outer-horizontal-ramp"))
    assert len(rows)==8
    assert rows[5]["mass_kg"]==rows[-1]["mass_kg"]
    assert rows[-1]["dissolved_kg"]+rows[-1]["trapped_kg"]+rows[-1]["mobile_kg"]==pytest.approx(rows[-1]["mass_kg"])
    for r in rows:
        for tag in "AB":
            assert r[tag+"_bhp_MPa"]<=.35+1e-10
            assert r[tag+"_kg"]<=r[tag+"_dispatch"]+1e-6
            assert r[tag+"_dispatch"]<=r[tag+"_request"]+1e-6


def test_revenue_uses_realized_delivery():
    a = "inner-vertical-full"
    assert payoff(a,2000,3000,"central")-payoff(a,1000,3000,"central")==pytest.approx(.88)
    assert payoff(a,2000,3000,"central")-payoff(a,2000,2000,"central")==pytest.approx(-.08)


def test_no_pure_and_constrained():
    u = np.array([[1.,-1.],[-1.,1.]])
    ne,plan,_ = solve(u,-u,np.ones_like(u,dtype=bool))
    assert not ne.any() and plan.all()
    only = np.array([[True,False],[False,False]])
    ne,plan,_ = solve(u,-u,only)
    np.testing.assert_array_equal(ne,only)
    np.testing.assert_array_equal(plan,only)


def test_brute_force_comparison():
    rng = np.random.default_rng(42)
    for _ in range(40):
        a,b = rng.integers(-2,4,(2,5,6))
        valid = rng.random((5,6))>.35
        valid[0,0]=True
        ne,plan,gain = solve(a,b,valid)
        welfare = max(a[i,j]+b[i,j] for i,j in zip(*np.where(valid)))
        for i,j in np.ndindex(valid.shape):
            if not valid[i,j]:
                assert not ne[i,j] and not plan[i,j]
                continue
            ga = max(a[k,j]-a[i,j] for k in range(5) if valid[k,j])
            gb = max(b[i,k]-b[i,j] for k in range(6) if valid[i,k])
            assert gain[i,j]==max(ga,gb)
            assert ne[i,j]==(max(ga,gb)==0)
            assert plan[i,j]==(a[i,j]+b[i,j]==welfare)


def test_cache(tmp_path):
    path=tmp_path/"x.json"
    assert cached(path,lambda:[3])==[3]
    assert cached(path,lambda:[9])==[3]
    path.write_text("{")
    with pytest.raises(json.JSONDecodeError):
        cached(path,lambda:[9])


def test_spacing_and_pressure_are_distinct_shared_constraints():
    import pandas as pd
    from phase4_analysis import table,evaluate
    g = pd.DataFrame([dict(A=a,B=b,A_kg=0,B_kg=0,A_request=0,B_request=0,
                           peak=.36 if a!="out" and b!="out" else 0.)
                      for a in ACTIONS for b in ACTIONS])
    frame=table(g,"central")
    assert evaluate(frame,"open")[0]["allowed"]==169
    assert evaluate(frame,"screen")[0]["allowed"]==25
    assert evaluate(frame,"wide")[0]["allowed"]<evaluate(frame,"spacing")[0]["allowed"]


def test_embedded_sources_are_current():
    from pathlib import Path
    import ast
    root=Path(__file__).parent
    cells=json.loads((root/"CO2_PHASE4_PLACEMENT_CONTROL_KAGGLE.ipynb").read_text())["cells"]
    cell=next(c for c in cells if c["source"][0].startswith("sources = "))
    for name,text in ast.literal_eval(ast.parse("".join(cell["source"])).body[0].value).items():
        assert (root/name).read_text()==text
