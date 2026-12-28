"""Local kinetics versus independent ODE integration and a diffusion benchmark."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.linalg import eigh_tridiagonal
from co2_xyz_solver import CO2XYZConfig, CO2XYZSolver, initial_state

DAY = 86400
TIMES = [1,30,180]


def reference(sg, law):
    mass = sg*650
    def rhs(t, y):
        water_limit = 30*(1-(mass-y[0])/650)
        deficit = max(water_limit-y[0],0)
        return [DAY*2e-7*deficit*((mass-y[0])/water_limit if law=="mobile" else 1)]
    sol = solve_ivp(rhs,(0,180),[0.],method="DOP853",rtol=1e-11,atol=1e-13,t_eval=TIMES)
    if not sol.success:
        raise ValueError(sol.message)
    return np.minimum(sol.y[0]/mass,1.)


def advance(state, days, law="mobile", dt=1):
    solver = CO2XYZSolver(CO2XYZConfig(max_dt_s=dt*DAY,dissolution_model=law))
    a = np.ones_like(state["sg_mobile"])
    return solver.advance(a,a,a,.2*a,state,[],days*DAY,gravity_sign=0)[0]


def batch(sg,law,dt):
    state = initial_state((2,2,2),np.full((2,2,2),sg))
    last = 0
    for t,exact in zip(TIMES,reference(sg,law)):
        state = advance(state,t-last,law,dt)
        last = t
        water = 1-state["sg_mobile"]-state["sg_trapped"]
        value = (water*state["c_dissolved_kg_m3"]).mean()/(650*sg)
        yield dict(law=law,sg=sg,days=t,dt=dt,reference=exact,xyz=value,error_pp=100*abs(value-exact))


def uptake(t,n):
    # Wen et al. (2018), arxiv.org/pdf/1801.02537, Pi=0. Integrated slab solution.
    w = np.pi*(np.arange(1000)+.5)
    exact = 1-2*np.sum(np.exp(-w*w*t)/(w*w))
    # Evolve deficit with zero at top face and reflecting bottom, exact in time.
    diag = np.full(n,-2.)
    diag[0],diag[-1] = -3.,-1.
    lam,v = eigh_tridiagonal(diag,np.ones(n-1))
    return exact,1-np.mean(v@(np.exp(lam*n*n*t)*v.sum(axis=0)))


def run(out):
    out.mkdir(exist_ok=True,parents=True)
    df = pd.DataFrame(row for law in ("mobile","capacity") for sg in (.002,.04,.1)
                      for dt in (1,.5,.25) for row in batch(sg,law,dt))
    df.to_csv(out/"kinetics.csv",index=False)
    print(df.groupby(["law","dt"]).error_pp.max())
    rows = []
    for n in (8,16,32,64):
        c = np.zeros((n+1,2,2))
        c[0] = 30
        state = initial_state(c.shape,dissolved_kg_m3=c)
        # One zero-flow step suffices to detect lack of transport across this interface.
        interior = advance(state,1)["c_dissolved_kg_m3"][1:].mean()/30
        for t in (.001,.01,.03,.1,.3):
            exact,value = uptake(t,n)
            rows.append(dict(n=n,t=t,exact=exact,fv=value,error=abs(value-exact),
                             xyz_one_day_interior=interior))
    df = pd.DataFrame(rows)
    df.to_csv(out/"diffusion.csv",index=False)
    print(df.groupby("n").error.max())


if __name__=="__main__":
    run(Path(sys.argv[1]))
