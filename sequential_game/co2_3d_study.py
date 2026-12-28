"""Five-cohort 3D numerical study. All arrays are z,y,x. See CO2_3D_STUDY.md."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.fft import dctn, idctn, dstn, idstn

from co2_xyz_solver import (CO2XYZConfig, CO2XYZSolver, initial_state,
                            hydrostatic_pressure_field, MD_TO_M2)
from co2_xz_solver import CO2XZSolver, CO2XZConfig, initial_state as init2
from spe10_geologies import load_spe10_components
from run_co2_xyz_verification import _hydrostatic_check, _parity_check, _buoyancy_check

COHORTS = ("friendly", "intermediate", "challenging", "tarbert", "upper_ness")
KEYS = ("kx_mD", "ky_mD", "kz_mD", "phi")
DAY = 86400.
LENGTH = (480., 240., 48.)  # x,y,z feet
RATE = 4e-7
MODES = {"medium": (8, 1.), "section": (8, 1.), "coarse": (4, 1.),
         "half_dt": (8, .5), "fine": (12, 1.), "quarter_dt": (8, .25),
         "fixed_fine": (12, 1.), "fine_half_dt": (12, .5)}


def geology(name, rep, spe):
    """Return a common 24^3 parent and source provenance."""
    idx = COHORTS.index(name)
    if idx >= 3:
        z = (5, 48)[idx-3]
        y = 4 + 32 * rep
        if y + 24 > 220:
            raise ValueError("SPE10 window exceeds bounds")
        cut = np.s_[z:z+24, y:y+24, 18:42]
        return [spe[k][cut] for k in KEYS], dict(start_zyx=[z, y, 18], width=24)
    seed = 31000 + 100 * idx + rep
    rng = np.random.default_rng(seed)

    def field():
        a = gaussian_filter(rng.normal(size=(24,)*3), (1, 3, 3))
        return (a - a.mean()) / a.std()

    trend = field()
    base, sigma, vertical = [(750, .35, .45), (120, 1., .12), (12, 1.5, .03)][idx]
    kx = base * np.exp(sigma * trend)
    ky = kx * np.exp(.35 * field())
    kz = kx * vertical * np.exp(.4 * field())
    if name == "challenging":
        kx[:, :20, 11:13] *= .001
        kz[9:11, 3:, :] *= .002
    phi = np.clip(.20 - idx * .025 + .025 * trend + .01 * field(), .05, .35)
    return [kx, ky, kz, phi], dict(seed=seed)


def upscale(parent, n):
    """Harmonic along each flow direction then parallel arithmetic averaging."""
    b = 24 // n
    arrays = []
    for a, axis in zip(parent, (5, 3, 1, None)):
        v = a.reshape(n, b, n, b, n, b)
        if axis is not None:
            v = 1 / (1 / v).mean(axis, keepdims=True)
        arrays.append(v.mean((1, 3, 5)))
    return arrays


def sources(n, section=False):
    # Symmetric support about fixed physical coordinates on all three grids.
    for x0 in (n//4, 3*n//4):
        for z in (3*n//4-1, 3*n//4):
            for x in (x0-1, x0):
                if section:
                    yield z, x, RATE/4
                else:
                    for y in (n//2-1, n//2):
                        yield z, y, x, RATE/8


def fixed_sources(n):
    """Project a uniform box 1/4 of each domain length onto cell volumes."""
    edge = np.arange(n+1) / n

    def weights(center):
        return 4*np.maximum(0, np.minimum(edge[1:], center+.125) -
                            np.maximum(edge[:-1], center-.125))

    for center in (.25, .75):
        w = np.einsum("i,j,k->ijk", weights(.75), weights(.5), weights(center))
        for z, y, x in np.argwhere(w > 0):
            yield int(z), int(y), int(x), RATE*w[z, y, x]


def transport_reference():
    """Upwind pulse carried a quarter cell, with no boundary contact."""
    solver = CO2XYZSolver()
    c = np.zeros((2, 2, 7))
    c[:, :, 3] = 1.
    pv = .2*solver.cell_volume
    errors = []
    for sign in (-1, 1):
        qx = np.full((2, 2, 6), sign*.25*pv)
        mass = solver._dissolved_transport(c, 1., .2, qx, np.zeros((2, 1, 7)),
                                           np.zeros((1, 2, 7)), 1.)
        exact = .75*c + .25*np.roll(c, sign, axis=2)
        errors.append(abs(mass/pv-exact).max())
    return dict(check="bidirectional dissolved pulse", max_error=float(max(errors)),
                status="PASS" if max(errors) < 1e-12 else "FAIL")


def pressure_reference():
    """Compare one single-phase implicit step to a separate spectral solution."""
    shape = (5, 7, 9)
    cfg = CO2XYZConfig(dx_ft=10, dy_ft=13, dz_ft=3)
    solver = CO2XYZSolver(cfg)
    zero = np.zeros(shape)
    q = zero.copy()
    q[2, 3, 4] = RATE
    dt = 600.
    cap = .2 * cfg.total_compressibility_pa_inv * solver.cell_volume / dt
    k = (3., 30., 300.)
    fields = [np.full(shape, v) for v in k[::-1]] + [zero + .2]
    x, y, z, phi = solver._validate_fields(*fields)
    faces = solver._face_coefficients(x, y, z, *solver._mobilities(zero, zero)[1:])
    direct = solver._pressure(zero, phi, *faces, q, dt, 0)
    vals = []
    for fixed in (False, True):
        eig = zero.copy()
        for axis, (size, md, feet) in enumerate(zip(shape, k, (3, 13, 10))):
            t = md * MD_TO_M2 * solver.cell_volume / ((.3048*feet)**2 * cfg.mu_brine_pa_s)
            freq = (np.arange(size) + int(fixed)) * np.pi / size
            eig += (2*t*(1-np.cos(freq))).reshape(tuple(size if i == axis else 1 for i in range(3)))
        fwd, inv = (dstn, idstn) if fixed else (dctn, idctn)
        vals.append(inv(fwd(q, norm="ortho") / (cap + eig), norm="ortho"))
    closed, fixed = vals
    err = abs(direct-closed).max()
    # Independent analytical storage identity in a closed box.
    mean_error = abs(direct.mean() - q.mean()/cap)
    contrast = direct[2, 3, 5] - direct[2, 3, 4]
    vertical = direct[3, 3, 4] - direct[2, 3, 4]
    ok = err < 1e-5 and mean_error < 1e-5 and contrast > vertical and fixed.max() < closed.max()
    return dict(check="anisotropic brine pressure, spectral vs finite volume",
                status="PASS" if ok else "FAIL", max_error_Pa=float(err),
                mean_storage_error_Pa=float(mean_error), closed_peak_Pa=float(closed.max()),
                fixed_face_peak_Pa=float(fixed.max()))


def save(path, **values):
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **values)
    tmp.replace(path)


def solve(parent, mode, folder, days, meta):
    n, step = MODES[mode]
    section = mode == "section"
    dx, dy, dz = [v/n for v in LENGTH]
    cfg = CO2XYZConfig(dx_ft=dx, dy_ft=dy, dz_ft=dz, max_dt_s=step*DAY)
    fields = upscale(parent, n)
    ref = hydrostatic_pressure_field((n,)*3, cfg)
    wells = list(fixed_sources(n) if mode == "fixed_fine" else sources(n, section))
    if section:
        fields = [fields[i].mean(axis=1) for i in (0, 2, 3)]
        solver = CO2XZSolver(CO2XZConfig(dx_ft=dx, dy_ft=LENGTH[1], dz_ft=dz,
                                        max_dt_s=step*DAY))
        ref = ref[:, 0, :]
        state = init2(ref.shape)
    else:
        solver = CO2XYZSolver(cfg)
        state = initial_state(ref.shape)
        save(folder/f"rock_{n}.npz", **dict(zip(KEYS, fields)), dx_ft=dx, dy_ft=dy,
             dz_ft=dz, x_ft=(np.arange(n)+.5)*dx, y_ft=(np.arange(n)+.5)*dy,
             z_ft=(np.arange(n)+.5)*dz, wells=np.array(list(sources(n))), p_init_pa=ref)
    state["p_pa"] = ref.copy()
    phi = fields[-1]
    pv = phi.sum() * dx * (LENGTH[1] if section else dy) * dz * .3048**3
    rows, dp, gas = [], [], []
    for stage in range(1, 9):
        state, diag, _ = solver.advance(*fields, state, wells if stage <= 6 else [], days*DAY)
        mass = solver.component_masses(state, phi)
        planned = 2 * RATE * min(stage, 6) * days * DAY * cfg.rho_co2_kg_m3
        error = abs(mass["total_co2_kg"]-planned) / planned
        p = (state["p_pa"]-ref)/1e6
        sg = state["sg_mobile"]
        total = sg + state["sg_trapped"]
        expected = planned / (cfg.rho_co2_kg_m3 * pv * cfg.total_compressibility_pa_inv) / 1e6
        mean_p = np.average(p, weights=phi)
        p_err = abs(mean_p-expected)
        valid = (all(np.isfinite(a).all() for a in state.values()) and
                 sg.min() >= -1e-10 and state["sg_trapped"].min() >= -1e-10 and
                 total.max() <= 1-cfg.swc+1e-9 and state["c_dissolved_kg_m3"].min() >= -1e-10
                 and (state["sg_max"] >= total-1e-9).all())
        if not valid:
            raise ValueError(f"invalid physical state at stage {stage}")
        dp.append(p)
        gas.append(sg)
        rows.append(dict(**meta, mode=mode, n=n, dt_days=step, stage=stage,
                         days=stage*days, phase="inject" if stage <= 6 else "shut-in",
                         peak_MPa=p.max(), mean_MPa=mean_p, analytical_mean_MPa=expected,
                         storage_error_MPa=p_err, peak_mobile=sg.max(),
                         plume_pv_fraction=phi[sg >= .01].sum()/phi.sum(),
                         injected_kg=planned, **mass, relative_mass_error=error,
                         steps=diag["steps"], bounds_ok=bool(valid),
                         checks_pass=bool(error < 1e-7 and p_err < 1e-5)))
    save(folder/f"{mode}.npz", buildup_MPa=dp, mobile=gas, sources=np.array(wells), **state)
    return rows

def report(out, df):
    import matplotlib.pyplot as plt
    # Compare same rock and time only. Never impute missing pairs.
    cols = ["cohort", "rep", "stage"]
    pairs = [("coarse", "medium"), ("medium", "fine"), ("medium", "fixed_fine"),
             ("fine", "fixed_fine"), ("medium", "half_dt"), ("half_dt", "quarter_dt"),
             ("fine", "fine_half_dt"), ("section", "medium")]
    diffs = []
    for a, b in pairs:
        u, v = [df[df["mode"] == k].set_index(cols) for k in (a, b)]
        m = u.index.intersection(v.index)
        if not len(m):
            continue
        d = pd.DataFrame(index=m)
        d["comparison"] = a + "_minus_" + b
        for key in ["peak_MPa", "peak_mobile", "plume_pv_fraction", "dissolved_kg"]:
            d[key] = u.loc[m, key] - v.loc[m, key]
        diffs.append(d.reset_index())
    if diffs:
        pd.concat(diffs).to_csv(out/"paired_deltas.csv", index=False)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for name in COHORTS:
        h = df[(df.cohort == name) & (df["mode"] == "fine")]
        if h.empty:
            continue
        for ax, key, label in zip(axes.flat, ["peak_MPa", "peak_mobile", "dissolved_kg",
                                             "relative_mass_error"],
                                 ["Peak buildup (MPa)", "Peak mobile saturation",
                                  "Dissolved CO₂ (kg)", "Relative mass error"]):
            g = h.groupby("days")[key]
            ax.plot(g.mean().index, g.mean(), marker=".", label=name)
            ax.fill_between(g.mean().index, g.min(), g.max(), alpha=.12)
            ax.set(xlabel="Days", ylabel=label)
            ax.axvline(h.days.max()*.75, color="black", ls=":")
    if axes[0, 0].lines:
        axes[0, 0].legend(fontsize=8)
    fig.savefig(out/"history.png", dpi=155)
    plt.close(fig)
    for name in COHORTS:
        folder = out/f"{name}_0"
        if not (folder/"fine.csv").is_file():
            continue
        with np.load(folder/"rock_12.npz") as r, np.load(folder/"fine.npz") as f:
            k = np.log10(r["kx_mD"])
            sg, p = f["mobile"][5], f["buildup_MPa"][5]
            fig = plt.figure(figsize=(13, 7), layout="constrained")
            for i, (a, title) in enumerate([(k, "log10 Kx (mD)"), (p, "Buildup (MPa)"),
                                           (sg, "Mobile saturation")]):
                ax = fig.add_subplot(2, 3, i+1, projection="3d")
                z, y, x = np.indices(a.shape)
                mask = a >= np.percentile(a, 85) if i < 2 else a > 0
                ax.scatter(r["x_ft"][x[mask]], r["y_ft"][y[mask]], r["z_ft"][z[mask]],
                           c=a[mask], cmap="viridis", vmin=a.min(), vmax=a.max(), s=12)
                ax.set(xlim=(0, 480), ylim=(0, 240), zlim=(48, 0), xlabel="x ft",
                       ylabel="y ft", zlabel="depth ft",
                       title=title + (" (top 15%)" if i < 2 else " (>0)"))
                ax = fig.add_subplot(2, 3, i+4)
                im = ax.imshow(a[:, 6, :], extent=[0, 480, 48, 0], aspect="auto",
                               vmin=a.min(), vmax=a.max())
                fig.colorbar(im, ax=ax, shrink=.68)
                ax.set(xlabel="x (ft)", ylabel="Depth (ft)", title="y = 130 ft")
            fig.suptitle(name + " | replicate 0 | end of injection")
            fig.savefig(out/f"{name}_sections.png", dpi=135)
            plt.close(fig)


def run(spe_dir, out, reps=3, days=30., hours=1.75):
    start = time.monotonic()
    if not 1 <= reps <= 7 or days <= 0 or hours <= 0:
        raise ValueError("Require 1–7 replicates and positive days and hours")
    out.mkdir(parents=True, exist_ok=True)
    spe = load_spe10_components(str(spe_dir))
    digest = hashlib.sha256()
    for key in KEYS:
        digest.update(spe[key].tobytes())
    for file in sorted(Path(__file__).parent.glob("*.py")):
        if file.name in SOURCE:
            digest.update(file.read_bytes())
    identity = dict(hash=digest.hexdigest(), days=days, reps=reps, rate_per_well=RATE,
                    modes=MODES, shape_zyx=[24]*3, extent_xyz_ft=LENGTH)
    manifest = out/"manifest.json"
    encoded = json.dumps(identity, sort_keys=True, indent=2)
    if manifest.exists() and manifest.read_text() != encoded:
        raise ValueError("Different code, SPE10 or settings. Use a fresh output folder.")
    manifest.write_text(encoded)
    checks = [_hydrostatic_check(out), _parity_check(out), _buoyancy_check(out), pressure_reference(), transport_reference()]
    (out/"reference_checks.json").write_text(json.dumps(checks, indent=2))
    print(checks[-1], flush=True)
    planned = reps*len(COHORTS)*len(MODES)
    done, failures, records, blocks = 0, [], [], []
    exhausted = False
    for rep in range(reps):
        for name in COHORTS:
            parent, info = geology(name, rep, spe)
            folder = out/f"{name}_{rep}"
            folder.mkdir(exist_ok=True)
            blocks.append(dict(cohort=name, rep=rep, **info))
            for mode in MODES:
                path = folder/f"{mode}.csv"
                if path.exists() and (folder/f"{mode}.npz").exists():
                    df = pd.read_csv(path)
                    if list(df.stage) != list(range(1, 9)) or not (df["mode"] == mode).all():
                        raise ValueError(f"Bad checkpoint {path}")
                else:
                    if time.monotonic()-start >= hours*3600:
                        exhausted = True
                        continue
                    tick = time.monotonic()
                    try:
                        df = pd.DataFrame(solve(parent, mode, folder, days,
                                                dict(cohort=name, rep=rep)))
                    except (RuntimeError, FloatingPointError, ValueError) as e:
                        failures.append(dict(case=folder.name, mode=mode, error=str(e)))
                        print(failures[-1], flush=True)
                        continue
                    df["runtime_s"] = time.monotonic()-tick
                    tmp = path.with_suffix(".tmp")
                    df.to_csv(tmp, index=False)
                    tmp.replace(path)
                    print(f"{done+1}/{planned} {folder.name} {mode} {df.runtime_s.iloc[0]:.2f}s",
                          flush=True)
                records.append(df)
                done += 1
    (out/"geology.json").write_text(json.dumps(blocks, indent=2))
    metrics = pd.concat(records, ignore_index=True) if records else pd.DataFrame()
    metrics.to_csv(out/"stage_metrics.csv", index=False)
    status = dict(planned=planned, completed=done, complete=done == planned, failures=failures,
                  budget_stop=exhausted, elapsed_s=time.monotonic()-start,
                  numerical_checks_pass=done == planned and bool(metrics.checks_pass.all())
                  and all(c["status"] == "PASS" for c in checks))
    (out/"status.json").write_text(json.dumps(status, indent=2))
    if records:
        report(out, metrics)
    print(status, flush=True)
    return metrics


SOURCE = ("co2_xyz_solver.py", "co2_xz_solver.py", "spe10_geologies.py",
          "run_co2_xyz_pilot.py", "run_co2_xyz_verification.py", "co2_3d_study.py")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("spe_dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--days", type=float, default=30.)
    ap.add_argument("--hours", type=float, default=1.75)
    run(**vars(ap.parse_args()))

