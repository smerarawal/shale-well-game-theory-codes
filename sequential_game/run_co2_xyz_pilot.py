"""Run a small experimental 3D CO2/brine pilot on synthetic or real geology.

This driver is for solver development only. Results are not field predictions.
Real input is an NPZ containing finite positive Kx/Ky/Kz (mD) and porosity
arrays with common [z,y,x] shape. Optional scalar grid spacings are dx_ft,
dy_ft, dz_ft. Wells must be supplied as z,y,x,rate_m3_s entries.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from co2_xyz_solver import (CO2XYZConfig, CO2XYZSolver, hydrostatic_pressure_field,
                            initial_state)


def _parse_well(value: str):
    parts = [p.strip() for p in value.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("well must be z,y,x,rate_m3_s")
    try:
        z, y, x = (int(v) for v in parts[:3])
        rate = float(parts[3])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    if rate <= 0:
        raise argparse.ArgumentTypeError("well rate must be positive")
    return z, y, x, rate


def _synthetic_geology(kind, shape, seed):
    """Return explicit, reproducible synthetic [z,y,x] rock property fields."""
    nz, ny, nx = shape
    rng = np.random.default_rng(seed)
    if kind == "homogeneous":
        phi = np.full(shape, 0.20)
        kx = np.full(shape, 500.0)
        ky = np.full(shape, 250.0)
        kz = np.full(shape, 50.0)
    elif kind == "layered":
        phi = np.clip(0.20 + 0.015 * rng.standard_normal(shape), 0.12, 0.28)
        layer = (np.arange(nz)[:, None, None] // max(1, nz // 4)) % 2
        multiplier = np.where(layer == 0, 1.0, 0.05)
        multiplier = np.broadcast_to(multiplier, shape)
        kx = 500.0 * multiplier
        ky = 250.0 * multiplier
        kz = 50.0 * multiplier
    elif kind == "channelized":
        phi = np.clip(0.20 + 0.015 * rng.standard_normal(shape), 0.12, 0.28)
        # Two connected, laterally meandering high-K paths in each depth layer.
        kx = np.full(shape, 20.0)
        ky = np.full(shape, 10.0)
        kz = np.full(shape, 1.0)
        halfwidth = max(1, ny // 10)
        xs = np.arange(nx)
        for z in range(nz):
            shift = int(rng.integers(0, max(ny, 1)))
            ypath = (shift + np.rint((ny - 1) * (0.5 + 0.25 * np.sin(xs * 2 * np.pi / max(nx, 2)))).astype(int)) % ny
            for x, yc in enumerate(ypath):
                ys = np.arange(ny)
                mask = np.minimum((ys - yc) % ny, (yc - ys) % ny) <= halfwidth
                kx[z, mask, x] = 1500.0
                ky[z, mask, x] = 900.0
                kz[z, mask, x] = 100.0
        # A thin low-permeability baffle in a subset of layers adds connectivity contrast.
        if nz >= 4:
            kx[nz // 2, :, :] *= 0.1
            ky[nz // 2, :, :] *= 0.1
            kz[nz // 2, :, :] *= 0.1
    else:
        raise ValueError(f"unknown synthetic geology {kind}")
    return {"kx_mD": kx, "ky_mD": ky, "kz_mD": kz, "phi": phi}


def _default_wells(shape, rate):
    nz, ny, nx = shape
    return [(nz // 2, ny // 3, nx // 3, rate),
            (nz // 2, (2 * ny) // 3, (2 * nx) // 3, rate)]


def _hash_fields(fields):
    digest = hashlib.sha256()
    for name in ("kx_mD", "ky_mD", "kz_mD", "phi"):
        arr = np.ascontiguousarray(fields[name])
        digest.update(name.encode("utf-8"))
        digest.update(str(arr.shape).encode("ascii"))
        digest.update(arr.tobytes())
    return digest.hexdigest()


def _load_real(path):
    with np.load(path, allow_pickle=False) as data:
        required = ("kx_mD", "ky_mD", "kz_mD", "phi")
        missing = [k for k in required if k not in data.files]
        if missing:
            raise ValueError(f"real 3D NPZ is missing arrays {missing}; found {data.files}")
        fields = {k: np.asarray(data[k], dtype=np.float64) for k in required}
        spacings = {}
        for key in ("dx_ft", "dy_ft", "dz_ft"):
            if key in data.files:
                spacings[key] = float(np.asarray(data[key]).item())
        p_init_pa = np.asarray(data["p_init_pa"], dtype=np.float64) if "p_init_pa" in data.files else None
    shapes = {v.shape for v in fields.values()}
    if len(shapes) != 1 or len(next(iter(shapes))) != 3:
        raise ValueError("real geology arrays must share one [z,y,x] 3D shape")
    if p_init_pa is not None and (p_init_pa.shape != fields["phi"].shape or np.any(~np.isfinite(p_init_pa))):
        raise ValueError("optional p_init_pa must be a finite [z,y,x] pressure field in Pa")
    return fields, spacings, p_init_pa


def _plot_case(out_dir, state, phi, pressure_reference_pa):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib unavailable; skipped figures")
        return
    zmid = state["p_pa"].shape[0] // 2
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4), constrained_layout=True)
    excess = state["p_pa"] - pressure_reference_pa
    im0 = ax[0].imshow(excess[zmid] / 1e6, origin="upper", cmap="magma", vmin=0)
    ax[0].set_title("Overpressure above start (MPa), middle z")
    fig.colorbar(im0, ax=ax[0], shrink=0.75)
    im1 = ax[1].imshow(state["sg_mobile"][zmid], origin="upper", vmin=0, cmap="viridis")
    ax[1].set_title("Mobile gas saturation, middle z")
    fig.colorbar(im1, ax=ax[1], shrink=0.75)
    im2 = ax[2].imshow(np.max(state["sg_mobile"], axis=1), origin="upper", cmap="viridis", vmin=0)
    ax[2].set_title("Mobile gas, maximum over y (z-x projection)")
    fig.colorbar(im2, ax=ax[2], shrink=0.75)
    for i, a in enumerate(ax):
        a.set_xlabel("x cell")
        a.set_ylabel("z cell" if i == 2 else "y cell")
    ax[2].set_ylabel("z cell (shallow at top)")
    fig.savefig(out_dir / "final_state_slices.png", dpi=160)
    plt.close(fig)


def _run_case(name, fields, spacings, wells, args, output_dir, input_hash, source,
              p_init_pa=None):
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = CO2XYZConfig(
        dx_ft=spacings.get("dx_ft", args.dx_ft),
        dy_ft=spacings.get("dy_ft", args.dy_ft),
        dz_ft=spacings.get("dz_ft", args.dz_ft),
        max_dt_s=args.max_dt_days * 86400.0,
    )
    solver = CO2XYZSolver(cfg)
    shape = fields["phi"].shape
    state = initial_state(shape)
    if p_init_pa is None:
        pressure_reference_pa = hydrostatic_pressure_field(shape, cfg)
        pressure_initialization = "brine hydrostatic profile; zero gauge at shallow top-cell datum"
    else:
        pressure_reference_pa = np.asarray(p_init_pa, dtype=np.float64).copy()
        if pressure_reference_pa.shape != shape or np.any(~np.isfinite(pressure_reference_pa)):
            raise ValueError("p_init_pa must be a finite pressure field matching the geology shape")
        pressure_initialization = "user-supplied p_init_pa from real-model NPZ"
    state["p_pa"] = pressure_reference_pa.copy()
    rows = []
    for stage in range(args.stages):
        state, diag, _ = solver.advance(
            fields["kx_mD"], fields["ky_mD"], fields["kz_mD"], fields["phi"],
            state, wells, args.days_per_stage * 86400.0,
        )
        rows.append({
            "geology": name, "stage": stage + 1,
            "elapsed_days": (stage + 1) * args.days_per_stage,
            "pmax_MPa": diag["pmax_pa"] / 1e6,
            "max_overpressure_MPa": float(np.max(state["p_pa"] - pressure_reference_pa)) / 1e6,
            "pmax_stage_increase_MPa": diag["pmax_increase_pa"] / 1e6,
            "pressure_initialization": pressure_initialization,
            "max_sg_mobile": diag["max_sg_mobile"],
            "max_sg_trapped": diag["max_sg_trapped"],
            "plume_fraction_sg_ge_0p01": diag["plume_cell_fraction_sg_ge_0p01"],
            "injected_stage_kg": diag["injected_co2_kg_stage"],
            "total_co2_kg": diag["total_co2_kg"],
            "mass_balance_residual_kg": diag["mass_balance_residual_kg"],
            "max_step_mass_residual_kg": diag["max_step_mass_residual_kg"],
            "solver_steps": diag["steps"],
        })
        print(f"{name}: stage {stage+1}/{args.stages}; pmax={rows[-1]['pmax_MPa']:.5f} MPa; "
              f"mass residual={diag['mass_balance_residual_kg']:.6g} kg", flush=True)

    with (output_dir / "stage_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(output_dir / "final_state.npz", **state,
                        p_init_pa=pressure_reference_pa,
                        kx_mD=fields["kx_mD"], ky_mD=fields["ky_mD"],
                        kz_mD=fields["kz_mD"], phi=fields["phi"])
    _plot_case(output_dir, state, fields["phi"], pressure_reference_pa)
    manifest = {
        "status": "experimental_unvalidated_solver_output",
        "source": source, "geology": name, "input_sha256_fields": input_hash,
        "shape_zyx": list(shape), "grid_spacings_ft": {
            "dx_ft": cfg.dx_ft, "dy_ft": cfg.dy_ft, "dz_ft": cfg.dz_ft},
        "wells_zyx_rate_m3_s": [list(w) for w in wells],
        "pressure_initialization": pressure_initialization,
        "pressure_datum_warning": "zero shallow datum is gauge pressure, not calibrated absolute reservoir pressure",
        "stages": args.stages, "days_per_stage": args.days_per_stage,
        "model_assumptions": ["closed boundaries", "constant phase properties",
            "no capillary pressure", "simplified Land trapping", "local kinetic dissolution",
            "point-cell injection sources", "not field calibrated"],
        "interpretation_limit": "Do not use as field forecasts, safety gates, or surrogate training labels before physics review and invariant validation.",
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("synthetic", "real", "both"), default="synthetic")
    parser.add_argument("--input", type=Path, help="Real 3D static model NPZ; required for real/both")
    parser.add_argument("--output-dir", type=Path, default=Path("co2_3d_pilot"))
    parser.add_argument("--shape", nargs=3, type=int, metavar=("NZ", "NY", "NX"), default=(12, 16, 16))
    parser.add_argument("--days-per-stage", type=float, default=30.0)
    parser.add_argument("--stages", type=int, default=6)
    parser.add_argument("--max-dt-days", type=float, default=1.0)
    parser.add_argument("--rate-m3-s", type=float, default=4e-7)
    parser.add_argument("--seed", type=int, default=241001)
    parser.add_argument("--dx-ft", type=float, default=20.0)
    parser.add_argument("--dy-ft", type=float, default=20.0)
    parser.add_argument("--dz-ft", type=float, default=2.0)
    parser.add_argument("--well", type=_parse_well, action="append", default=None,
                        help="Real-model well as z,y,x,rate_m3_s; repeat for each injector")
    args = parser.parse_args()
    if args.mode in ("real", "both") and (args.input is None or not args.input.is_file()):
        parser.error("--input must point to a real 3D geology NPZ for mode real or both")
    if any(v < 2 for v in args.shape) or args.stages < 1 or args.days_per_stage <= 0:
        parser.error("grid dimensions must be >=2, stages >=1, and stage duration >0")
    if args.mode in ("synthetic", "both"):
        for i, kind in enumerate(("homogeneous", "layered", "channelized")):
            fields = _synthetic_geology(kind, tuple(args.shape), args.seed + i)
            wells = _default_wells(tuple(args.shape), args.rate_m3_s)
            _run_case(kind, fields, {}, wells, args, args.output_dir / "synthetic" / kind,
                      _hash_fields(fields), f"synthetic:{kind}:seed={args.seed+i}")
    if args.mode in ("real", "both"):
        fields, spacings, p_init_pa = _load_real(args.input)
        wells = args.well or []
        if not wells:
            parser.error("real mode requires at least one --well z,y,x,rate_m3_s")
        for z, y, x, _ in wells:
            if not (0 <= z < fields["phi"].shape[0] and 0 <= y < fields["phi"].shape[1]
                    and 0 <= x < fields["phi"].shape[2]):
                parser.error(f"well {(z,y,x)} is outside geology shape {fields['phi'].shape}")
        _run_case(args.input.stem, fields, spacings, wells, args,
                  args.output_dir / "real" / args.input.stem,
                  hashlib.sha256(args.input.read_bytes()).hexdigest(), str(args.input),
                  p_init_pa=p_init_pa)
    print(f"Completed. Results: {args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
