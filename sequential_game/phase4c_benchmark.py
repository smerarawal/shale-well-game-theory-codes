"""Matched closed brine comparison with NIST FiPy and a cosine solution."""
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from fipy import Grid1D, CellVariable, TransientTerm, DiffusionTerm
from co2_xyz_solver import CO2XYZConfig, CO2XYZSolver, FT_TO_M, initial_state


def benchmark(n, dt, layered=False):
    duration = .1
    diffusivity = 1.
    z = (np.arange(n) + .5) / n
    phi = np.where(z < .5, .1, .3) if layered else .2*np.ones(n)
    initial = 10 + 5 * np.cos(np.pi*z)
    exact = 10 + 5 * np.cos(np.pi*z) * np.exp(-np.pi**2*duration)
    mesh = Grid1D(nx=n, dx=1/n)
    fipy_phi = CellVariable(mesh=mesh, value=phi)
    field = CellVariable(mesh=mesh, value=initial)
    equation = TransientTerm(coeff=fipy_phi) == DiffusionTerm(coeff=fipy_phi.harmonicFaceValue)
    steps = math.ceil(duration/dt)
    for _ in range(steps):
        equation.solve(var=field, dt=duration/steps)
    shape = (n,1,2)
    solid = np.ones(shape)
    porosity = phi[:,None,None]*solid
    state = initial_state(shape, dissolved_kg_m3=initial[:,None,None])
    solver = CO2XYZSolver(CO2XYZConfig(dz_ft=1/(n*FT_TO_M),max_dt_s=dt,
                                      aqueous_diffusivity_m2_s=diffusivity))
    after, _, _ = solver.advance(solid,solid,solid,porosity,state,[],duration,gravity_sign=0)
    xyz = after["c_dissolved_kg_m3"][:,0,0]
    independent = np.asarray(field.value)
    rel_mass = abs(phi @ (xyz-initial))/(phi @ initial)
    return dict(n=n,dt=dt,layered=layered,xyz_fipy_max=float(np.max(abs(xyz-independent))),
                xyz_analytic_max=None if layered else float(np.max(abs(xyz-exact))),
                xyz_relative_mass_error=rel_mass, min_concentration=xyz.min(),
                max_concentration=xyz.max())


def stationary_two_phase(n, dt_days):
    """Independent method of lines for finite transfer coupled to brine diffusion."""
    from scipy.integrate import solve_ivp

    length = 0.48
    dz = length / n
    phi, rho, sat_limit, rate, diffusion = .2, 650., 30., 2e-7, 1e-9
    z = (np.arange(n) + .5) / n
    gas = rho * (.006 + .075*np.exp(-((z-.30)/.14)**2))
    initial = np.concatenate((gas, np.zeros(n)))
    duration = 30 * 86400

    def integrand(t, values):
        mobile, dissolved = values.reshape(2,n)
        brine = 1 - mobile/rho
        concentration = dissolved / brine
        transfer = rate * mobile * np.clip(1-concentration/sat_limit,0,1)
        # Sum equal and opposite diffusive transfers per pore volume.
        water_at_face = 2/(1/brine[1:] + 1/brine[:-1])
        diffusive_rate = diffusion/dz**2 * water_at_face * np.diff(concentration)
        transport = np.diff(np.r_[0., diffusive_rate, 0.])
        return np.r_[-transfer, transfer + transport]

    ref = solve_ivp(integrand,(0,duration),initial,method="DOP853",rtol=1e-10,atol=1e-12)
    if not ref.success:
        raise RuntimeError(ref.message)
    reference = ref.y[:,-1].reshape(2,n)
    shape = (n,1,2)
    rock = np.ones(shape)
    state = initial_state(shape, gas_seed=np.broadcast_to(gas[:,None,None]/rho,shape))
    solver = CO2XYZSolver(CO2XYZConfig(dz_ft=dz/FT_TO_M,
                                      max_dt_s=dt_days*86400,
                                      aqueous_diffusivity_m2_s=diffusion,
                                      dissolution_model="mobile"))
    output, _, _ = solver.advance(rock,rock,rock,phi*rock,state,[],duration,gravity_sign=0)
    mobile = output["sg_mobile"][:,0,0]*rho
    dissolved = (1-mobile/rho)*output["c_dissolved_kg_m3"][:,0,0]
    return dict(n=n,dt_days=dt_days,
                max_mobile_kg_m3_pore_volume=abs(mobile-reference[0]).max(),
                max_dissolved_kg_m3_pore_volume=abs(dissolved-reference[1]).max(),
                dissolved_share_error_pp=100*abs(np.sum(dissolved-reference[1]))/gas.sum(),
                relative_mass_error=abs(np.sum(mobile+dissolved-gas))/gas.sum())


def run(out):
    out.mkdir(exist_ok=True,parents=True)
    table = pd.DataFrame(benchmark(n, dt, layered) for n in (12,24,48)
                         for dt in (.001,.00025) for layered in (False,True))
    assert table.xyz_relative_mass_error.max()<1e-12
    assert table.xyz_fipy_max.max()<.085
    table.to_csv(out/"fipy.csv",index=False)
    print(table.to_string(index=False))
    paired = pd.DataFrame(stationary_two_phase(n,dt) for n in (12,24) for dt in (1,.5,.25))
    assert paired.relative_mass_error.max()<1e-12
    paired.to_csv(out/"stationary_two_phase.csv",index=False)
    print(paired.to_string(index=False))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
