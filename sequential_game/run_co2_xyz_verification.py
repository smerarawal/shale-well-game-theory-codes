"""Comprehensive numerical-verification pilot for the experimental 3D CO2 model.

Runs small physical-invariant checks, a 2D parity comparison, and six-stage
synthetic geology cases. It writes CSV/JSON reports and diagnostic figures.
Passing these checks is necessary but is not field validation.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from co2_xyz_solver import (CO2XYZConfig, CO2XYZSolver,
                            hydrostatic_pressure_field, initial_state)
from co2_xz_solver import CO2XZConfig, CO2XZSolver, initial_state as initial_state_xz
from run_co2_xyz_pilot import _default_wells, _synthetic_geology


def _write_csv(path, rows):
    if not rows:
        return
    # Each check reports a different set of diagnostics. Preserve the union of
    # those columns; DictWriter otherwise rejects later rows with extra keys.
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def _check(name, passed, **metrics):
    return {"check": name, "status": "PASS" if passed else "FAIL", **metrics}


def _hydrostatic_check(out_dir):
    shape = (8, 4, 8)
    cfg = CO2XYZConfig(dx_ft=20, dy_ft=20, dz_ft=2, max_dt_s=86400)
    solver = CO2XYZSolver(cfg)
    kx = np.full(shape, 500.0); ky = np.full(shape, 250.0)
    kz = np.full(shape, 50.0); phi = np.full(shape, 0.20)
    state = initial_state(shape)
    state["p_pa"][:] = hydrostatic_pressure_field(shape, cfg)
    before = state["p_pa"].copy()
    state, diag, _ = solver.advance(kx, ky, kz, phi, state, [], 3 * 86400.0)
    drift = float(np.max(np.abs(state["p_pa"] - before)))
    return _check("brine hydrostatic stability", drift <= 1.0,
                  max_pressure_drift_Pa=drift, pressure_range_Pa=float(np.ptp(before)),
                  total_co2_kg=diag["total_co2_kg"])


def _parity_check(out_dir):
    nz, nx = 7, 9
    dx_ft, dy_ft, dz_ft = 20.0, 10.0, 2.0
    rng = np.random.default_rng(20261210)
    kx2 = 100.0 + 500.0 * rng.random((nz, nx))
    kz2 = 10.0 + 80.0 * rng.random((nz, nx))
    phi2 = 0.16 + 0.08 * rng.random((nz, nx))
    cfg2 = CO2XZConfig(dx_ft=dx_ft, dy_ft=dy_ft, dz_ft=dz_ft, max_dt_s=43200)
    cfg3 = CO2XYZConfig(dx_ft=dx_ft, dy_ft=dy_ft, dz_ft=dz_ft, max_dt_s=43200)
    solver2, solver3 = CO2XZSolver(cfg2), CO2XYZSolver(cfg3)
    kx3, kz3, phi3 = kx2[:, None, :], kz2[:, None, :], phi2[:, None, :]
    ky3 = np.full_like(kx3, 250.0)
    s2, s3 = initial_state_xz((nz, nx)), initial_state((nz, 1, nx))
    p0 = hydrostatic_pressure_field((nz, 1, nx), cfg3)
    s2["p_pa"] = p0[:, 0, :].copy()
    s3["p_pa"] = p0.copy()
    wells2 = [(nz // 2, nx // 3, 2e-7), (nz // 2, 2 * nx // 3, 2e-7)]
    wells3 = [(z, 0, x, q) for z, x, q in wells2]
    duration = 4 * 86400.0
    s2, d2, _ = solver2.advance(kx2, kz2, phi2, s2, wells2, duration)
    s3, d3, _ = solver3.advance(kx3, ky3, kz3, phi3, s3, wells3, duration)
    p_err = float(np.max(np.abs(s2["p_pa"] - s3["p_pa"][:, 0, :])))
    sg_err = float(np.max(np.abs(s2["sg_mobile"] - s3["sg_mobile"][:, 0, :])))
    return _check("3D one-cell-y versus existing 2D solver", p_err <= 1.0 and sg_err <= 1e-8,
                  max_pressure_difference_Pa=p_err, max_mobile_saturation_difference=sg_err,
                  pmax_2d_MPa=d2["pmax_pa"] / 1e6, pmax_3d_MPa=d3["pmax_pa"] / 1e6)


def _buoyancy_check(out_dir):
    shape = (10, 4, 10)
    cfg = CO2XYZConfig(dx_ft=20, dy_ft=20, dz_ft=2, max_dt_s=21600)
    solver = CO2XYZSolver(cfg)
    kx = np.full(shape, 300.0); ky = np.full(shape, 300.0)
    kz = np.full(shape, 2000.0); phi = np.full(shape, 0.20)
    seed = np.zeros(shape); seed[7, 2, 5] = 0.20
    base = initial_state(shape, gas_seed=seed)
    base["p_pa"] = hydrostatic_pressure_field(shape, cfg)
    # Use the module helper to preserve the depth convention (z=0 is shallow).
    from co2_xyz_solver import gas_vertical_centroid_m
    initial_centroid = gas_vertical_centroid_m(base, phi, cfg.dz_ft)
    snapshots_out = []
    duration = 10 * 86400.0
    sg = base
    sg, _, snapshots = solver.advance(kx, ky, kz, phi, sg, [], duration,
                                      gravity_sign=1, save_snapshots=True)
    times_days = []
    for snap in snapshots:
        snapshots_out.append(gas_vertical_centroid_m(snap, phi, cfg.dz_ft))
        times_days.append(snap["time_s"] / 86400.0)
    final_centroid = gas_vertical_centroid_m(sg, phi, cfg.dz_ft)
    zero_gravity_state = {k: (v.copy() if isinstance(v, np.ndarray) else v)
                          for k, v in base.items()}
    zero_gravity_state["p_pa"].fill(0.0)
    control, _, _ = solver.advance(kx, ky, kz, phi, zero_gravity_state, [], duration, gravity_sign=0)
    control_centroid = gas_vertical_centroid_m(control, phi, cfg.dz_ft)
    delta = final_centroid - initial_centroid
    control_delta = control_centroid - initial_centroid
    _check_result = _check("buoyant rise and zero-gravity control",
                           delta < -0.015 and abs(control_delta) < 0.02,
                           initial_centroid_m=initial_centroid, final_centroid_m=final_centroid,
                           centroid_change_m=delta, zero_gravity_centroid_change_m=control_delta)
    np.savez_compressed(out_dir / "buoyancy_centroid.npz",
                        centroid_m=np.asarray(snapshots_out),
                        time_days=np.asarray(times_days))
    return _check_result


def _time_step_check():
    shape = (8, 4, 8)
    fields = {"kx_mD": np.full(shape, 400.0), "ky_mD": np.full(shape, 250.0),
              "kz_mD": np.full(shape, 50.0), "phi": np.full(shape, 0.20)}
    wells = [(4, 1, 2, 2e-7), (4, 2, 5, 2e-7)]
    states = []
    for max_dt in (86400.0, 43200.0):
        cfg = CO2XYZConfig(max_dt_s=max_dt)
        solver = CO2XYZSolver(cfg)
        s = initial_state(shape)
        s["p_pa"] = hydrostatic_pressure_field(shape, cfg)
        s, d, _ = solver.advance(fields["kx_mD"], fields["ky_mD"], fields["kz_mD"],
                                 fields["phi"], s, wells, 5 * 86400.0)
        states.append((s, d))
    p_diff = float(np.max(np.abs(states[0][0]["p_pa"] - states[1][0]["p_pa"])))
    sg_diff = float(np.max(np.abs(states[0][0]["sg_mobile"] - states[1][0]["sg_mobile"])))
    return {"check": "one-day versus half-day timestep sensitivity", "status": "INFO",
            "max_pressure_difference_Pa": p_diff,
            "max_mobile_saturation_difference": sg_diff,
            "coarse_steps": states[0][1]["steps"], "fine_steps": states[1][1]["steps"],
            "status_note": "reported for review; no universal tolerance imposed"}


def _make_figures(out_dir, stage_rows, final_states, initial_pressures):
    import matplotlib.pyplot as plt

    names = list(final_states)
    pressure_excess = {n: final_states[n]["p_pa"] - initial_pressures[n] for n in names}
    pmin = min(float(np.min(pressure_excess[n])) for n in names) / 1e6
    pmax = max(float(np.max(pressure_excess[n])) for n in names) / 1e6
    sgmax = max(float(np.max(final_states[n]["sg_mobile"])) for n in names)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for name in names:
        rows = [r for r in stage_rows if r["geology"] == name]
        axes[0].plot([r["elapsed_days"] for r in rows], [r["max_overpressure_MPa"] for r in rows], marker="o", label=name)
        axes[1].plot([r["elapsed_days"] for r in rows], [100*r["plume_fraction_sg_ge_0p01"] for r in rows], marker="o", label=name)
        axes[2].semilogy([r["elapsed_days"] for r in rows],
                         [max(r["relative_mass_residual"] , 1e-18) for r in rows], marker="o", label=name)
    axes[0].set(title="Stage-end maximum overpressure", xlabel="Elapsed days", ylabel="MPa above hydrostatic start")
    axes[1].set(title="Cells above mobile Sg = 0.01", xlabel="Elapsed days", ylabel="Percent of grid")
    axes[2].set(title="Mass residual / stage injection", xlabel="Elapsed days", ylabel="Relative residual")
    for ax in axes:
        ax.grid(True, alpha=0.25); ax.legend(fontsize=8)
    fig.savefig(out_dir / "synthetic_stage_metrics.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(2, len(names), figsize=(5 * len(names), 7), constrained_layout=True)
    for j, name in enumerate(names):
        state = final_states[name]
        overpressure_xz = np.max(pressure_excess[name], axis=1) / 1e6
        im = axes[0, j].imshow(overpressure_xz, origin="upper", cmap="magma",
                               vmin=pmin, vmax=pmax)
        axes[0, j].set_title(f"{name}: max overpressure across y (MPa)")
        fig.colorbar(im, ax=axes[0, j], shrink=.75)
        gas_xz = np.max(state["sg_mobile"], axis=1)
        im = axes[1, j].imshow(gas_xz, origin="upper", cmap="viridis",
                               vmin=0, vmax=sgmax)
        axes[1, j].set_title(f"{name}: maximum mobile gas across y")
        fig.colorbar(im, ax=axes[1, j], shrink=.75)
    for ax in axes.ravel():
        ax.set_xlabel("x cell"); ax.set_ylabel("z cell (shallow at top)")
    fig.savefig(out_dir / "synthetic_final_xz_slices.png", dpi=170)
    plt.close(fig)

    data = np.load(out_dir / "buoyancy_centroid.npz")
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    ax.plot(data["time_days"], data["centroid_m"] / 0.3048, color="black")
    ax.set(title="Buoyant migration in homogeneous 3D block", xlabel="Days", ylabel="Gas centroid depth (ft; smaller is shallower)")
    ax.grid(True, alpha=.25)
    fig.savefig(out_dir / "buoyancy_centroid.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("co2_3d_verification"))
    parser.add_argument("--shape", nargs=3, type=int, default=(12, 16, 16), metavar=("NZ", "NY", "NX"))
    parser.add_argument("--stages", type=int, default=6)
    parser.add_argument("--days-per-stage", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=241001)
    args = parser.parse_args()
    if any(v < 2 for v in args.shape) or args.stages < 1 or args.days_per_stage <= 0:
        parser.error("all synthetic grid dimensions must be >=2, stages >=1, and stage duration >0")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    checks = [_hydrostatic_check(args.output_dir), _parity_check(args.output_dir),
              _buoyancy_check(args.output_dir), _time_step_check()]
    stage_rows, final_states, initial_pressures = [], {}, {}
    for i, kind in enumerate(("homogeneous", "layered", "channelized")):
        fields = _synthetic_geology(kind, tuple(args.shape), args.seed + i)
        wells = _default_wells(tuple(args.shape), 4e-7)
        solver = CO2XYZSolver(CO2XYZConfig())
        state = initial_state(tuple(args.shape))
        pressure_initial = hydrostatic_pressure_field(tuple(args.shape), solver.cfg)
        state["p_pa"] = pressure_initial.copy()
        start_mass = solver.component_masses(state, fields["phi"])["total_co2_kg"]
        for stage in range(args.stages):
            state, diag, _ = solver.advance(
                fields["kx_mD"], fields["ky_mD"], fields["kz_mD"], fields["phi"],
                state, wells, args.days_per_stage * 86400.0)
            sw = 1.0 - state["sg_mobile"] - state["sg_trapped"]
            finite_ok = all(np.all(np.isfinite(state[key])) for key in
                            ("p_pa", "sg_mobile", "sg_trapped", "sg_max", "c_dissolved_kg_m3"))
            bounds_ok = (finite_ok
                         and float(np.min(state["sg_mobile"])) >= -1e-10
                         and float(np.min(state["sg_trapped"])) >= -1e-10
                         and float(np.min(sw)) >= solver.cfg.swc - 1e-8
                         and float(np.max(state["sg_mobile"] + state["sg_trapped"])) <= 1-solver.cfg.swc+1e-8)
            relative = abs(diag["mass_balance_residual_kg"]) / max(diag["injected_co2_kg_stage"], 1e-30)
            stage_rows.append({"geology": kind, "stage": stage + 1,
                "elapsed_days": (stage + 1) * args.days_per_stage,
                "pmax_MPa": diag["pmax_pa"] / 1e6,
                "max_overpressure_MPa": float(np.max(state["p_pa"] - pressure_initial)) / 1e6,
                "pmax_stage_increase_MPa": diag["pmax_increase_pa"] / 1e6,
                "max_sg_mobile": diag["max_sg_mobile"], "max_sg_trapped": diag["max_sg_trapped"],
                "plume_fraction_sg_ge_0p01": diag["plume_cell_fraction_sg_ge_0p01"],
                "injected_stage_kg": diag["injected_co2_kg_stage"],
                "mass_balance_residual_kg": diag["mass_balance_residual_kg"],
                "relative_mass_residual": relative, "finite_and_saturation_bounds_pass": bounds_ok,
                "solver_steps": diag["steps"]})
            if relative > 1e-8 or not bounds_ok:
                checks.append(_check(f"{kind} stage {stage+1}: mass and saturation", False,
                                     relative_mass_residual=relative, saturation_bounds_pass=bounds_ok))
        end_mass = solver.component_masses(state, fields["phi"])["total_co2_kg"]
        expected = start_mass + args.stages * args.days_per_stage * 86400 * 2 * 4e-7 * solver.cfg.rho_co2_kg_m3
        rel_total = abs(end_mass - expected) / max(expected, 1e-30)
        checks.append(_check(f"{kind}: full-rollout mass and saturation bounds", rel_total <= 1e-8
                             and all(r["finite_and_saturation_bounds_pass"] for r in stage_rows if r["geology"] == kind),
                             total_relative_mass_error=rel_total,
                             final_min_brine_saturation=float(np.min(1-state["sg_mobile"]-state["sg_trapped"]))))
        final_states[kind], initial_pressures[kind] = state, pressure_initial
        np.savez_compressed(args.output_dir / f"final_{kind}.npz", **state,
                            p_init_pa=pressure_initial, phi=fields["phi"])
        print(f"{kind}: completed {args.stages} stages; final pmax={stage_rows[-1]['pmax_MPa']:.4f} MPa")

    _write_csv(args.output_dir / "stage_metrics.csv", stage_rows)
    _write_csv(args.output_dir / "verification_checks.csv", checks)
    _make_figures(args.output_dir, stage_rows, final_states, initial_pressures)
    summary = {
        "status": "PRELIMINARY_CHECKS_PASS" if all(c["status"] != "FAIL" for c in checks) else "CHECKS_NEED_REVIEW",
        "checks": checks,
        "scope": "synthetic and numerical verification only; no real 3D geology was evaluated",
        "pressure_initialization": "brine hydrostatic field with zero gauge pressure at shallow top-cell datum; stage metric also reports overpressure above this field",
        "important_limit": "Passing does not validate field physics or pressure-cap safety; expert review and real-model comparison remain necessary.",
        "outputs": ["verification_checks.csv", "stage_metrics.csv", "synthetic_stage_metrics.png",
                    "synthetic_final_xz_slices.png", "buoyancy_centroid.png", "final_*.npz"],
    }
    (args.output_dir / "verification_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"status": summary["status"], "checks": checks}, indent=2), flush=True)
    print(f"Results: {args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
