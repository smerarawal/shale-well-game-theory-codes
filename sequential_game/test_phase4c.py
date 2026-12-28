from dataclasses import replace
import numpy as np
import pytest

from co2_xyz_solver import CO2XYZConfig, CO2XYZSolver, initial_state
from phase4c_analysis import common, field_metrics
from phase4c_benchmark import stationary_two_phase


def test_zero_diffusivity_preserves_legacy_branch():
    shape = (5,2,3)
    a = np.ones(shape)
    s = initial_state(shape, dissolved_kg_m3=np.arange(5)[:,None,None])
    control = CO2XYZSolver(CO2XYZConfig())
    model = CO2XYZSolver(replace(control.cfg, aqueous_diffusivity_m2_s=0))
    for key, value in control.advance(a,a,a,.2*a,s,[],3600,gravity_sign=0)[0].items():
        np.testing.assert_array_equal(model.advance(a,a,a,.2*a,s,[],3600,gravity_sign=0)[0][key],value)


def test_diffusion_conservative_and_positive_for_large_step():
    solver = CO2XYZSolver(CO2XYZConfig(aqueous_diffusivity_m2_s=1.))
    rng = np.random.default_rng(10)
    water = rng.uniform(.01,1.,(4,3,2))
    concentration = np.zeros_like(water)
    concentration[0,0,0] = 30
    mass = water*concentration
    updated = solver.diffuse_dissolved_mass(mass,water,dt=3.)
    assert updated.sum()==pytest.approx(mass.sum(),rel=1e-14)
    assert (updated>0).all()
    assert (updated/water).max()<30.


def test_diffusion_in_all_xyz_directions():
    solver = CO2XYZSolver(CO2XYZConfig(aqueous_diffusivity_m2_s=.01))
    m = np.zeros((3,3,3))
    m[1,1,1] = 1.
    a = solver.diffuse_dissolved_mass(m,np.ones_like(m),dt=1.)
    assert min(a[1,1,0],a[1,0,1],a[0,1,1])>0.
    assert a.sum()==pytest.approx(1.)


def test_diffusion_and_dissolution_converge_to_independent_integrator():
    coarse = stationary_two_phase(12,1)
    fine = stationary_two_phase(12,.25)
    assert fine["max_dissolved_kg_m3_pore_volume"] < coarse["max_dissolved_kg_m3_pore_volume"]
    assert fine["relative_mass_error"]<1e-12


def test_field_metric_consistency_for_repeated_cells():
    keys = ("pressure_mpa","sg_mobile","sg_trapped","c_dissolved_kg_m3")
    lo = {f"6_{k}": np.arange(8).reshape(2,2,2) / 10 for k in keys}
    hi = {k: common(a,6) for k,a in lo.items()}
    metrics = field_metrics(lo,hi,6)
    assert metrics["passes"] and metrics["plume_iou"]==1 and metrics["mobile_rmse"]==0
