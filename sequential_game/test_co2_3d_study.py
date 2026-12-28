import numpy as np
import pytest
from co2_3d_study import (RATE, geology, upscale, fixed_sources, sources, pressure_reference,
                          transport_reference, solve)


def test_references():
    assert pressure_reference()["status"] == transport_reference()["status"] == "PASS"


@pytest.mark.parametrize("n", [4, 8, 12])
def test_matched_geometry(n):
    rock, _ = geology("challenging", 0, None)
    reduced = upscale(rock, n)
    assert reduced[-1].mean() == pytest.approx(rock[-1].mean())
    assert all(a.shape == (n,)*3 and a.min() > 0 for a in reduced)
    for wells in (sorted(sources(n)), sorted(fixed_sources(n))):
        points = np.array(wells)
        assert points[:, 3].sum() == pytest.approx(2*RATE)
        for x in (.25, .75):
            sel = points[(points[:, 2] < n/2) == (x < .5)]
            center = np.average((sel[:, :3]+.5)/n, axis=0, weights=sel[:, 3])
            np.testing.assert_allclose(center, [.75, .5, x])
    if n != 12:
        np.testing.assert_allclose(sorted(sources(n)), sorted(fixed_sources(n)))


def test_pressure_and_shut_in(tmp_path):
    parent, _ = geology("friendly", 1, None)
    rows = solve(parent, "coarse", tmp_path, 1., {})
    assert len(rows) == 8 and all(r["checks_pass"] for r in rows)
    assert rows[-1]["injected_kg"] == rows[5]["injected_kg"]
    assert rows[-1]["phase"] == "shut-in"


def test_axis_averages():
    slab = np.ones((24,)*3)
    slab[:, :, ::2] = 3
    kx, ky, kz, _ = upscale([slab]*4, 4)
    np.testing.assert_allclose(kx, 1.5)
    np.testing.assert_allclose(ky, 2.)
    np.testing.assert_allclose(kz, 2.)

