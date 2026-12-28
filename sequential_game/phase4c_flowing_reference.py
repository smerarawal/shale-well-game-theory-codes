"""Independent flowing two-phase column reference using a scalar ODE system.

Total Darcy flux is zero in an incompressible closed column. Eliminate pressure
analytically and integrate the resulting countercurrent fluxes, dissolved
transport and finite-rate transfer together with SciPy. The reference imports
no production flux, well, dissolution or timestep code.
"""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

DAY = 86400.
LENGTH = 4.
POROSITY = .22
RHO_G = 650.
RHO_W = 1030.
G = 9.81
DIFFUSION = 1e-9
SOLUBILITY = 30.
RATE = 2e-7
TIMES = np.array([0.,2.,7.,14.])*DAY


def inputs(n, layered):
    z = (np.arange(n)+.5)/n
    permeability = np.where(z<.5,150.,45.) if layered else np.full(n,100.)
    saturation = .015+.22*np.exp(-((z-.75)/.12)**2)
    concentration = 3+10*np.exp(-((z-.32)/.08)**2)
    return permeability,saturation,concentration


def reference(n, layered):
    permeability,saturation,concentration = inputs(n,layered)
    dz = LENGTH/n
    k_face = 2e-15/(1/permeability[:-1]+1/permeability[1:])*.9869233
    def ode(t, state):
        sg,dissolved = state.reshape(2,n)
        water = 1-sg
        c = dissolved/water
        # z increases down and brine flows down while gas flows up.
        mw = ((water[:-1]-.15)/.85)**2/.001
        mg = (sg[1:]/.85)**2/.00006
        qw = k_face*G*(RHO_W-RHO_G)*mw*mg/(mw+mg)
        coefficient = 2/(1/water[:-1]+1/water[1:])
        solute_flux = qw*c[:-1] - POROSITY*coefficient*DIFFUSION*np.diff(c)/dz
        transfer = RATE*RHO_G*sg*np.maximum(1-c/SOLUBILITY,0)
        return np.r_[np.diff(np.r_[0.,qw,0.])/(POROSITY*dz)-transfer/RHO_G,
                     -np.diff(np.r_[0.,solute_flux,0.])/(POROSITY*dz)+transfer]
    initial = np.r_[saturation,(1-saturation)*concentration]
    solution = solve_ivp(ode,(0,TIMES[-1]),initial,t_eval=TIMES[1:],method="DOP853",
                         rtol=1e-11,atol=1e-13)
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.y.T.reshape(-1,2,n)


def compare(n, dt_days, layered, corrected):
    from co2_xyz_solver import CO2XYZConfig, CO2XYZSolver, FT_TO_M, initial_state, hydrostatic_pressure_field

    permeability,saturation,concentration = inputs(n,layered)
    shape = n,1,2
    array = np.ones(shape)
    rock = permeability[:,None,None]*array
    phi = POROSITY*array
    config = CO2XYZConfig(dz_ft=LENGTH/n/FT_TO_M, max_dt_s=DAY*dt_days,
                          land_coefficient=1e12, dissolution_model="mobile",
                          aqueous_diffusivity_m2_s=DIFFUSION,
                          consistent_phase_fluxes=corrected, land_scanning=True)
    solver = CO2XYZSolver(config)
    state = initial_state(shape,saturation[:,None,None]*array,concentration[:,None,None])
    state["p_pa"] = hydrostatic_pressure_field(shape,config)
    initial_mass = solver.component_masses(state,phi)["total_co2_kg"]
    ref = reference(n,layered)
    for i,duration in enumerate(np.diff(TIMES)):
        state,_,_ = solver.advance(rock,rock,rock,phi,state,[],duration)
        sg = state["sg_mobile"][:,0,0]
        c = state["c_dissolved_kg_m3"][:,0,0]
        sg_ref,d_ref = ref[i]
        d_actual = c*(1-sg-state["sg_trapped"][:,0,0])
        mass = solver.component_masses(state,phi)["total_co2_kg"]
        yield dict(n=n,days=TIMES[i+1]/DAY,dt_days=dt_days,layered=layered,
                   corrected=corrected,sg_rmse=np.sqrt(np.mean((sg-sg_ref)**2)),
                   dissolved_rmse=np.sqrt(np.mean((d_actual-d_ref)**2)),
                   initial_sg_shift=np.sqrt(np.mean((sg_ref-saturation)**2)),
                   dissolved_share_error_pp=100*abs(np.sum(d_actual-d_ref)) /
                                            np.sum(RHO_G*saturation+(1-saturation)*concentration),
                   relative_mass_error=abs(mass-initial_mass)/initial_mass)


def run(out):
    rows = []
    for n,dt,layered,corrected in product((24,48),(.25,.0625),(False,True),(False,True)):
        try:
            rows.extend(dict(row,status="completed") for row in list(compare(n,dt,layered,corrected)))
        except FloatingPointError as exc:
            if corrected:
                raise
            rows.append(dict(n=n,dt_days=dt,layered=layered,corrected=corrected,
                             status=f"failed: {exc}"))
    table = pd.DataFrame(rows)
    verified = table[table.corrected]
    daily = verified[verified.dt_days == .25]
    refined = verified[verified.dt_days == .0625]
    if (len(verified)!=24 or daily.sg_rmse.max()>.01 or refined.sg_rmse.max()>.005
            or verified.relative_mass_error.max()>1e-9):
        raise ValueError("Flowing-column benchmark exceeded tolerance")
    out.mkdir(exist_ok=True,parents=True)
    table.to_csv(out/"flowing_column.csv",index=False)
    print(table.groupby(["corrected","dt_days"])[["sg_rmse","dissolved_rmse",
          "dissolved_share_error_pp","relative_mass_error"]].max().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    run(parser.parse_args().out)
