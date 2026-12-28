from dataclasses import replace

import numpy as np
import pytest

from co2_xyz_solver import (CO2XYZConfig, CO2XYZSolver, FT_TO_M, initial_state,
                            hydrostatic_pressure_field)
from co2_xyz_wells import WellControl, allocate, well_index
from co2_3d_study import DAY, RATE, LENGTH, fixed_sources, sources
from run_co2_phase3 import layout


def setup(n=8, model="mobile", rate=2e-7):
    cfg = CO2XYZConfig(dx_ft=LENGTH[0]/n, dy_ft=LENGTH[1]/n, dz_ft=LENGTH[2]/n,
                       dissolution_rate_s_inv=rate, dissolution_model=model)
    rock = [np.full((n,)*3, k) for k in (150., 80., 10., .2)]
    state = initial_state((n,)*3)
    state["p_pa"] = hydrostatic_pressure_field((n,)*3, cfg)
    return CO2XYZSolver(cfg), rock, state


def test_index_isotropic():
    k = 1e-13
    expected = 2*np.pi*k*5/np.log(.14*np.sqrt(2)*10/.1)
    assert well_index(k,k,10,10,5,.1,0) == pytest.approx(expected, abs=1e-22)
    assert well_index(k,k,10,10,5,.1,1) < expected
    with pytest.raises(ValueError):
        well_index(k,k,10,10,5,10,0)


@pytest.mark.parametrize("n", [4,8,12,16])
def test_open_lengths(n):
    solver, rock, state = setup(n)
    x = layout("mixed")
    y = replace(x[1], name="C", start_ft=(340,70,35), end_ft=(340,170,35))
    ctrl = WellControl(x+[y], solver, rock, state["p_pa"])
    np.testing.assert_allclose(ctrl.groups@ctrl.length, np.array([12,100,100])*FT_TO_M)
    assert (ctrl.wi > 0).all()


def test_reject_faces_and_diagonals():
    solver, rock, state = setup()
    w = layout("solo")[0]
    for invalid in [replace(w, start_ft=(120,110,30), end_ft=(120,110,42)),
                    replace(w, end_ft=(141,110,42)), replace(w, end_ft=(140,110,52))]:
        with pytest.raises(ValueError):
            WellControl([invalid],solver,rock,state["p_pa"])


def test_complementarity():
    h = np.eye(3)*1e10
    q, dual = allocate(h, np.array([1e4,-1e4,2e3]),
                       np.array([[1.,1.,0.],[0.,0.,1.]]), np.array([RATE,RATE]))
    np.testing.assert_allclose(q,[RATE,0,2e-7],atol=1e-15)
    np.testing.assert_allclose(dual,[6000,0],atol=1e-7)


def test_rate_cap_recovery_and_shut_in():
    solver, rock, state = setup()
    w = layout("solo")[0]
    ref = state["p_pa"].copy()
    ctrl = WellControl([replace(w,max_buildup_pa=150000.)], solver, rock, ref)
    for stage in range(6):
        state, diag, _ = solver.advance(*rock, state, [], 30*DAY, control=ctrl)
        assert ctrl.max_bhp[0] <= 150000
        assert np.all(ctrl.volumes >= 0)
        assert ctrl.volumes.sum()*650 == pytest.approx(diag["injected_co2_kg_stage"])
        if not stage:
            assert ctrl.volumes.sum() == pytest.approx(RATE*30*DAY)
    assert ctrl.capped_s[0] > 0
    high = WellControl([w], solver, rock, ref)
    state, _, _ = solver.advance(*rock, state, [], DAY, control=high)
    assert high.volumes.sum() == pytest.approx(RATE*DAY)
    state, d, _ = solver.advance(*rock,state,[],DAY)
    assert d["injected_co2_kg_stage"] == 0.
    assert abs(d["mass_balance_residual_kg"]) < 1e-8


def test_symmetry_and_permutation():
    solver, rock, state = setup()
    specs = layout("vertical")
    outputs = []
    for pair in (specs, specs[::-1]):
        ctrl = WellControl(pair,solver,rock,state["p_pa"])
        new, _, _ = solver.advance(*rock,state,[],DAY,control=ctrl)
        outputs.append(new["p_pa"])
        np.testing.assert_allclose(ctrl.bhp[0],ctrl.bhp[1],atol=1e-5)
    np.testing.assert_allclose(*outputs,atol=1e-6)


def test_mobile_transfer_bounded_and_capacity_legacy():
    values = []
    for mode, rate in (("mobile",0),("mobile",2e-7),("capacity",2e-7)):
        solver, rock, state = setup(model=mode, rate=rate)
        _, d, _ = solver.advance(*rock,state,list(fixed_sources(8)),DAY)
        assert d["total_co2_kg"] == pytest.approx(2*RATE*DAY*650)
        values.append(d["dissolved_kg"])
    assert values[0] == 0 < values[1] < values[2]
    assert values[2] == pytest.approx(2*RATE*DAY*650)


def test_uniform_source_geometry():
    for n in (4,8):
        np.testing.assert_allclose(sorted(fixed_sources(n)), sorted(sources(n)))
    for n in (4,8,12,16):
        assert sum(w[-1] for w in fixed_sources(n)) == pytest.approx(2*RATE, abs=1e-15)

@pytest.mark.parametrize("n", [4,8,12,16])
def test_fixed_support_reciprocity(n):
    solver, rock, state = setup(n)
    ctrl = WellControl(layout("mixed_box"),solver,rock,state["p_pa"])
    np.testing.assert_allclose(ctrl.scatter.sum(axis=0),1.)
    np.testing.assert_allclose(ctrl.groups@ctrl.length,np.array([12,100])*FT_TO_M)
    field = np.arange(n**3,dtype=float)
    ctrl.q = np.arange(len(ctrl.wi),dtype=float)+1.
    assert np.dot(field,ctrl.rates().ravel()) == pytest.approx(np.dot(ctrl.scatter.T@field,ctrl.q))
    assert ctrl.rates().sum() == pytest.approx(ctrl.q.sum())


def test_all_connections_closed_no_backflow():
    solver, rock, state = setup()
    ctrl = WellControl(layout("mixed"),solver,rock,state["p_pa"].copy())
    state["p_pa"] += 1e6
    _, d, _ = solver.advance(*rock,state,[],DAY,control=ctrl)
    assert d["injected_co2_kg_stage"] == 0
    np.testing.assert_allclose(ctrl.zero_s,[DAY,DAY])
    assert not np.any(ctrl.volumes)


def test_coupled_allocation_against_independent_optimizer():
    from scipy.optimize import minimize
    groups = np.array([[1.,1.,0.,0.],[0.,0.,1.,1.]])
    rng = np.random.default_rng(37)
    for _ in range(20):
        matrix = rng.uniform(size=(4,4))
        h = matrix.T@matrix + np.eye(4)*.25
        target = rng.uniform(.05,1,2)
        drive = rng.uniform(-.1,2,4)
        q, _ = allocate(h*1e10,drive*1e4,groups,target*1e-6)
        opt = minimize(lambda x: .5*x@h@x-drive@x, np.zeros(4), method="SLSQP",
                       jac=lambda x:h@x-drive, bounds=[(0,None)]*4,
                       constraints=[dict(type="ineq", fun=lambda x:target-groups@x)],
                       options=dict(ftol=1e-13))
        assert opt.success
        np.testing.assert_allclose(q*1e6, opt.x, atol=2e-6)


def test_dissolution_closed_cell_inventory():
    # With no intercell flux or injection the initial mobile gas is the only supply.
    solver, rock, state = setup()
    state["sg_mobile"][:] = .002
    state["sg_max"][:] = .002
    state["p_pa"][:] = 0
    initial = solver.component_masses(state,rock[-1])["mobile_gas_kg"]
    _, d, _ = solver.advance(*rock,state,[],DAY,gravity_sign=0)
    assert d["dissolved_kg"] == pytest.approx(initial*(-np.expm1(-2e-7*DAY)))
    assert d["total_co2_kg"] == pytest.approx(initial)


def test_notebook_matches_sources():
    import ast
    import json
    from pathlib import Path
    from co2_3d_study import SOURCE
    root = Path(__file__).resolve().parent
    nb = json.loads((root/"CO2_PHASE3_WELLS_KAGGLE.ipynb").read_text())
    cell = next("".join(c["source"]) for c in nb["cells"] if c["source"][0].startswith("sources = "))
    files = ast.literal_eval(ast.parse(cell).body[0].value)
    assert set(files) == set(SOURCE) | {"co2_xyz_wells.py","run_co2_phase3.py","report_co2_phase3.py"}
    for filename, body in files.items():
        assert body == (root/filename).read_text()
