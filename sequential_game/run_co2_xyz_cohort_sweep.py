"""Run matched 3D CO2 pilots across Friendly/Intermediate/Challenging/Tarbert/Upper Ness.

Expected input layout: INPUT_ROOT/<cohort>/<realization>.npz. Every NPZ must
contain Kx, Ky, Kz, and porosity on a genuine [z,y,x] 3D Cartesian grid. This
driver rejects the current 2D x-z files rather than pretending they are 3D.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from run_co2_xyz_pilot import _load_real, _parse_well, _run_case


COHORTS = ("friendly", "intermediate", "challenging", "tarbert", "upper_ness")


def _write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _read_wells(path, cli_wells):
    if cli_wells:
        return cli_wells
    with np.load(path, allow_pickle=False) as data:
        if "wells_zyx_rate_m3_s" not in data.files:
            raise ValueError(
                f"{path} needs wells_zyx_rate_m3_s array (N,4) or shared --well arguments")
        wells = np.asarray(data["wells_zyx_rate_m3_s"], dtype=np.float64)
    if wells.ndim != 2 or wells.shape[1] != 4 or np.any(~np.isfinite(wells)):
        raise ValueError(f"{path}: wells_zyx_rate_m3_s must be a finite (N,4) array")
    if np.any(wells[:, :3] != np.floor(wells[:, :3])) or np.any(wells[:, 3] <= 0):
        raise ValueError(f"{path}: well indices must be integers and rates positive")
    return [(int(z), int(y), int(x), float(q)) for z, y, x, q in wells]


def _aggregate(stage_rows):
    summary = []
    for cohort in COHORTS:
        group = [r for r in stage_rows if r["cohort"] == cohort]
        stages = sorted({int(r["stage"]) for r in group})
        for stage in stages:
            rows = [r for r in group if int(r["stage"]) == stage]
            row = {"cohort": cohort, "stage": stage,
                   "elapsed_days": float(rows[0]["elapsed_days"]),
                   "n_geologies": len(rows)}
            for metric in ("max_overpressure_MPa", "pmax_MPa", "max_sg_mobile",
                           "plume_fraction_sg_ge_0p01", "total_co2_kg"):
                values = np.asarray([float(r[metric]) for r in rows])
                row[f"{metric}_mean"] = float(values.mean())
                row[f"{metric}_std_across_geologies"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            row["max_relative_mass_residual"] = max(float(r["relative_mass_residual"])
                                                     for r in rows)
            summary.append(row)
    return summary


def _plot_results(out_dir, stage_rows, summary_rows, representative_maps):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib unavailable; CSV/JSON outputs were still written")
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for cohort in COHORTS:
        rows = [r for r in summary_rows if r["cohort"] == cohort]
        if not rows:
            continue
        x = np.asarray([r["elapsed_days"] for r in rows])
        for ax, metric, title, ylabel in (
            (axes[0], "max_overpressure_MPa", "Cohort mean maximum overpressure", "MPa above initial field"),
            (axes[1], "plume_fraction_sg_ge_0p01", "Cohort mean plume cell fraction", "Fraction of grid"),
        ):
            mean = np.asarray([r[f"{metric}_mean"] for r in rows])
            std = np.asarray([r[f"{metric}_std_across_geologies"] for r in rows])
            ax.plot(x, mean, marker="o", label=cohort)
            ax.fill_between(x, mean - std, mean + std, alpha=0.15)
            ax.set(title=title, xlabel="Elapsed days", ylabel=ylabel)
            ax.grid(True, alpha=0.25)
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    fig.savefig(out_dir / "cohort_stage_means.png", dpi=170)
    plt.close(fig)

    final_stage = max(int(r["stage"]) for r in stage_rows)
    vals = [[float(r["max_overpressure_MPa"]) for r in stage_rows
             if r["cohort"] == c and int(r["stage"]) == final_stage] for c in COHORTS]
    fig, ax = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    ax.boxplot(vals, tick_labels=[c.replace("_", " ") for c in COHORTS], showmeans=True)
    ax.set(title=f"Stage {final_stage} overpressure across geology realizations",
           ylabel="MPa above initial pressure field")
    ax.grid(True, axis="y", alpha=0.25)
    fig.savefig(out_dir / "stage6_overpressure_by_cohort.png", dpi=170)
    plt.close(fig)

    pscale = max(float(np.max(v["overpressure_xz_MPa"])) for v in representative_maps.values())
    sscale = max(float(np.max(v["mobile_sg_xz"])) for v in representative_maps.values())
    fig, axes = plt.subplots(2, len(COHORTS), figsize=(4 * len(COHORTS), 7), constrained_layout=True)
    for j, cohort in enumerate(COHORTS):
        maps = representative_maps[cohort]
        im = axes[0, j].imshow(maps["overpressure_xz_MPa"], origin="upper", cmap="magma", vmin=0, vmax=pscale)
        axes[0, j].set_title(f"{cohort}: max overpressure")
        fig.colorbar(im, ax=axes[0, j], shrink=.72)
        im = axes[1, j].imshow(maps["mobile_sg_xz"], origin="upper", cmap="viridis", vmin=0, vmax=sscale)
        axes[1, j].set_title(f"{cohort}: max mobile gas")
        fig.colorbar(im, ax=axes[1, j], shrink=.72)
    for ax in axes.ravel():
        ax.set_xlabel("x cell")
        ax.set_ylabel("z cell (shallow at top)")
    fig.savefig(out_dir / "representative_geology_maps.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True,
                        help="Root with friendly/intermediate/challenging/tarbert/upper_ness subfolders")
    parser.add_argument("--output-dir", type=Path, default=Path("co2_3d_cohort_sweep"))
    parser.add_argument("--days-per-stage", type=float, default=30.0)
    parser.add_argument("--stages", type=int, default=6)
    parser.add_argument("--max-dt-days", type=float, default=1.0)
    parser.add_argument("--dx-ft", type=float, default=20.0)
    parser.add_argument("--dy-ft", type=float, default=20.0)
    parser.add_argument("--dz-ft", type=float, default=2.0)
    parser.add_argument("--well", type=_parse_well, action="append", default=None,
                        help="Shared injector z,y,x,rate_m3_s; repeat; overrides wells stored in NPZ")
    args = parser.parse_args()
    if not args.input_root.is_dir():
        parser.error(f"input root does not exist: {args.input_root}")
    if args.stages < 1 or args.days_per_stage <= 0:
        parser.error("stages and days_per_stage must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    files_by_cohort = {}
    for cohort in COHORTS:
        folder = args.input_root / cohort
        files_by_cohort[cohort] = sorted(folder.rglob("*.npz")) if folder.is_dir() else []
    missing = [c for c, files in files_by_cohort.items() if not files]
    if missing:
        raise FileNotFoundError(
            f"Need at least one genuine 3D NPZ under each cohort folder; missing {missing}. "
            f"Expected {args.input_root}/<cohort>/<realization>.npz")

    run_args = SimpleNamespace(days_per_stage=args.days_per_stage, stages=args.stages,
        max_dt_days=args.max_dt_days, dx_ft=args.dx_ft, dy_ft=args.dy_ft, dz_ft=args.dz_ft)
    all_rows, representative_maps, inputs = [], {}, []
    for cohort in COHORTS:
        for idx, path in enumerate(files_by_cohort[cohort]):
            fields, spacings, p_init = _load_real(path)
            wells = _read_wells(path, args.well)
            nz, ny, nx = fields["phi"].shape
            for z, y, x, rate in wells:
                if not (0 <= z < nz and 0 <= y < ny and 0 <= x < nx) or rate <= 0:
                    raise ValueError(f"well {(z,y,x,rate)} is invalid for {path} shape {(nz,ny,nx)}")
            name = path.stem
            out_case = args.output_dir / cohort / name
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            _run_case(name, fields, spacings, wells, run_args, out_case, digest, str(path),
                      p_init_pa=p_init)
            with (out_case / "stage_metrics.csv").open(newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    row["cohort"] = cohort
                    row["realization"] = path.stem
                    relative = abs(float(row["mass_balance_residual_kg"])) / max(float(row["injected_stage_kg"]), 1e-30)
                    row["relative_mass_residual"] = relative
                    all_rows.append(row)
            if cohort not in representative_maps:
                with np.load(out_case / "final_state.npz", allow_pickle=False) as data:
                    pex = data["p_pa"] - data["p_init_pa"]
                    representative_maps[cohort] = {
                        "overpressure_xz_MPa": np.max(pex, axis=1) / 1e6,
                        "mobile_sg_xz": np.max(data["sg_mobile"], axis=1),
                        "representative_file": str(path),
                    }
            inputs.append({"cohort": cohort, "realization": path.stem,
                           "input_path": str(path), "sha256": digest,
                           "shape_zyx": list(fields["phi"].shape), "well_count": len(wells)})
            print(f"Completed {cohort}/{name} ({idx+1}/{len(files_by_cohort[cohort])})", flush=True)

    summary_rows = _aggregate(all_rows)
    _write_csv(args.output_dir / "stage_metrics_all_geologies.csv", all_rows)
    _write_csv(args.output_dir / "cohort_summary_by_stage.csv", summary_rows)
    _plot_results(args.output_dir, all_rows, summary_rows, representative_maps)
    manifest = {
        "status": "experimental_real_3d_cohort_sweep",
        "cohorts": {c: len(files_by_cohort[c]) for c in COHORTS},
        "inputs": inputs, "stages": args.stages, "days_per_stage": args.days_per_stage,
        "boundary_conditions": "closed/no-flow external boundaries",
        "important_limit": "This is not field validation; model setup, pressure datum, active cells, grid upscaling, and well completion assumptions need review.",
        "outputs": ["stage_metrics_all_geologies.csv", "cohort_summary_by_stage.csv",
                    "cohort_stage_means.png", "stage6_overpressure_by_cohort.png",
                    "representative_geology_maps.png", "<cohort>/<realization>/run_manifest.json"],
    }
    (args.output_dir / "sweep_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Cohort sweep complete: {args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
