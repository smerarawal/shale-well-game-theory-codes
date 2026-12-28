import numpy as np
import pytest

from co2_xyz_solver import CO2XYZConfig, CO2XYZSolver, _divergence
from phase4c_flowing_reference import compare


def test_upwind_pressure_balances_the_fluxes_used_for_transport():
    shape = (5,2,3)
    z = np.indices(shape)[0]
    poro = np.full(shape,.18)
    rock = tuple(np.full(shape,v) for v in (1e-13,1e-13,3e-14))
    gas = .02+.18*(z/4)**2
    solver = CO2XYZSolver(CO2XYZConfig(consistent_phase_fluxes=True))
    old = z*solver.dz*1030*9.81
    _,water,gas_mobility = solver._mobilities(gas,0)
    q = np.zeros(shape)
    q[3,1,1] = 2e-8
    dt = 3600.
    p, fluxes = solver._upwind_pressure(old,poro,rock,water,gas_mobility,q,dt,1,None)
    xw,yw,xg,yg,zw,zg = fluxes
    residual = poro*solver.cell_volume*1e-9*(p-old)/dt+_divergence(xw+xg,yw+yg,zw+zg)-q
    assert np.max(abs(residual)) < 2e-13
    assert np.max(abs(zg)) > 0


@pytest.mark.parametrize("layered",[False,True])
def test_flowing_reference_improves_with_time_refinement(layered):
    coarse = list(compare(24,.25,layered,True))[-1]
    fine = list(compare(24,.0625,layered,True))[-1]
    legacy = list(compare(24,.0625,layered,False))[-1]
    assert fine["initial_sg_shift"]>.02
    assert fine["sg_rmse"]<min(.002,coarse["sg_rmse"],legacy["sg_rmse"])
    assert fine["relative_mass_error"]<1e-12


def test_native_restriction_preserves_integrated_pore_saturation():
    from phase4c_nested_plume import restrict

    rng = np.random.default_rng(25)
    phi_native = rng.uniform(.1,.3,(2,2,2))
    phi_fine = phi_native.repeat(2,axis=0).repeat(2,axis=1).repeat(2,axis=2)
    gas = rng.uniform(0,.85,(4,4,4))
    assert 8*np.sum(phi_native*restrict(gas)) == pytest.approx(np.sum(phi_fine*gas))
