from collections import defaultdict

import numpy as np
import pytest

from co2_xyz_solver import CO2XYZConfig, CO2XYZSolver, hydrostatic_pressure_field
from co2_xyz_wells import Injector, connections


def test_fixed_segments_preserve_source_stencil_and_conductance_on_nested_grids():
    well = Injector("A",(185,110,31),(185,110,43),1e-6,100000.,
                    support_ft=(120,60,12),connection_spacing_ft=4)
    def assemble(n):
        cfg = CO2XYZConfig(dx_ft=480/n,dy_ft=240/n,dz_ft=48/n)
        solver = CO2XYZSolver(cfg)
        ref = hydrostatic_pressure_field((n,)*3,cfg)
        native = np.arange(24**3,dtype=float).reshape((24,)*3)*.002+1.
        for axis in range(3):
            native = native.repeat(n//24,axis=axis)
        return list(connections(well,solver,(native,native,native),ref))

    coarse, fine = assemble(24),assemble(48)
    assert len(coarse)==len(fine)==3
    for (ia,wa,ka,ha,la),(ib,wb,kb,hb,lb) in zip(coarse,fine):
        assert np.sum(wa)==pytest.approx(1.)
        assert np.sum(wb)==pytest.approx(1.)
        assert ka==pytest.approx(kb)
        assert la==pytest.approx(lb)
        parent = defaultdict(float)
        for idx,w in zip(ib,wb):
            indices = np.array(np.unravel_index(idx,(48,)*3))//2
            parent[np.ravel_multi_index(tuple(indices),(24,)*3)] += w
        np.testing.assert_allclose([parent[k] for k in ia],wa,atol=1e-12)


@pytest.mark.parametrize("value",[0.,-1.,np.nan])
def test_invalid_fixed_connection_spacing(value):
    solver = CO2XYZSolver(CO2XYZConfig())
    ref = hydrostatic_pressure_field((4,)*3,solver.cfg)
    k = np.ones_like(ref)
    well = Injector("A",(35,34,2.5),(35,34,6.5),1e-6,80000.,connection_spacing_ft=value)
    with pytest.raises(ValueError,match="spacing"):
        list(connections(well,solver,(k,k,k),ref))
