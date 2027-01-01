"""Run after compare_followup.py to check paired evidence and missing cases."""
from pathlib import Path
import numpy as np
import pandas as pd

def check(directory):
    root = Path(directory)
    scalar = pd.read_csv(root / "scalar.csv")
    fields = pd.read_csv(root / "axes.csv")
    assert len(scalar) == 20 and len(fields) == 160
    assert fields.groupby(["case", "axis"]).day.nunique().eq(8).all()
    assert fields.groupby("axis").size().to_dict() == {"half": 16, "x": 72, "y": 72}
    assert fields.iou.dropna().between(0, 1).all()
    assert np.isfinite(fields[["pressure_rmse_MPa", "mobile_rmse"]]).all().all()
    a = pd.read_csv(root / "manage.csv")
    b = pd.read_csv(root / "investment.csv")
    k = ["earth", "layout", "quota", "seed", "stress"]
    for d in (a, b):
        assert d.groupby(k).rule.nunique().eq(11).all()
        assert not d.duplicated(k + ["rule"]).any()
        assert (d.brine_m3 >= 0).all()
    for rule in ["steady", "extract50", "extract100"]:
        def profile(d):
            return d[d.rule == rule].set_index(k).sort_index()[["cross", "kgA", "kgB", "brine_m3", "maxpressure"]]
        np.testing.assert_allclose(profile(a), profile(b), atol=1e-8)
    info = pd.read_csv(root / "information.csv")
    assert info.groupby(["earth", "layout", "quota", "stress"])["info"].nunique().eq(4).all()
    assert (info[info["info"] == "steady"].cross == info[info["info"] == "steady"].baseline).all()

if __name__ == "__main__":
    check("followup")
    print("Paired scenarios, grid counts and repeated controls verified.")
