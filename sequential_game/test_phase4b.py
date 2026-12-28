import numpy as np
import pytest
from phase4_engine import upscale, geology, simulate
from phase4_analysis import separation
from phase4b_replay import regrid, accelerated, record, utility, upper
from phase4b_extra import MENU
from phase4b_analysis import PAIRS, distance, value, compare
from phase4b_dissolution import uptake, batch


@pytest.mark.parametrize("n",[4,8,12,16])
def test_remap(n):
    rock = geology("friendly",0,None)[0]
    new = regrid(rock,n)
    assert new[-1].mean()==pytest.approx(rock[-1].mean(),abs=1e-14)
    if n!=16:
        np.testing.assert_allclose(new,upscale(rock,n),rtol=1e-12)
    for a in regrid([np.ones_like(x) for x in rock],n):
        np.testing.assert_allclose(a,1.)


@pytest.mark.parametrize("n",[8,12])
def test_cholesky(n):
    rock = regrid(geology("challenging",1,None)[0],n)
    p = ("inner-short-ramp","outer-horizontal-full")
    baseline = record(simulate(rock,p))
    with accelerated():
        d = dict(A=p[0],B=p[1],**record(simulate(rock,p)))
    for k,v in baseline.items():
        assert d[k]==pytest.approx(v,abs=1e-7,rel=1e-7)
    assert (utility(d)<=upper(*p)+1e-8).all()
    np.testing.assert_allclose(utility(d),[value(d,i,"central") for i in range(2)])


def test_sites():
    assert len(set(MENU))==17
    for p in PAIRS:
        assert distance(p)==pytest.approx(separation(*p))
    assert distance(("third-cross-full","third-cross-full"))==190


@pytest.mark.parametrize("law",["mobile","capacity"])
def test_batch(law):
    def err(dt):
        return max(row["error_pp"] for row in batch(.04,law,dt))
    assert err(.5)<err(1)<.3


def test_slab():
    for t in (.001,.01,.1,.3):
        a,b = uptake(t,64)
        assert 0<a<1 and abs(a-b)<.0006


def test_gate():
    d = dict(peak=.349,mass=100,fraction=.5,mobile=.1,close=50)
    assert compare(d,d)["passes"]
    assert not compare(d,dict(d,peak=.351))["passes"]



def test_audit_requires_all_deviations():
    from types import SimpleNamespace
    from phase4b_analysis import audit
    row = SimpleNamespace(rule="screen",nash_profiles='["out|out"]',planner_profiles="[]")
    data = {p:dict(A=p[0],B=p[1],A_kg=0,B_kg=0,A_request=0,B_request=0,peak=0.)
            for p in PAIRS if "out" in p}
    bounds = {p:utility(d) for p,d in data.items()}
    dev = []
    assert list(audit(data,row,{},bounds,dev))[0]["stable"]
    assert len(dev)==24
    missing = ("inner-short-full","out")
    del data[missing]
    with pytest.raises(KeyError):
        list(audit(data,row,{},bounds,[]))
    bounds[missing] = np.array([1.,0.])
    with pytest.raises(ValueError,match="planner"):
        list(audit(data,row,{},bounds,[]))
