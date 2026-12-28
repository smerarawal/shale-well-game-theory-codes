# Phase 4C | External well controls and Upper Ness convergence

## Upper Ness

Axial well segments previously split at grid-cell faces. The experimental fixed-spacing option divides a completion in physical feet and distributes each connection over its grid-cell intersections. It conserves source weights and sums the same well indices when a native grid cell is subdivided into children with the same rock properties. This still represents an averaged connection with one pressure and rate per segment. The legacy option remains the default.

The table compares 24³ and nested 48³ on Upper Ness replicate 2 at the end of injection. The peak gas saturation difference is computed over each grid's stage-six maximum. The 12 ft spacing places each well interval in one connection for these actions.

| Axial segmentation | Plume IoU | Native-cell plume IoU | Peak mobile saturation difference |
|---|---:|---:|---:|
| Grid cell | 0.665 | 0.859 | 0.0519 |
| 4 ft | 0.803 | 0.932 | 0.0371 |
| 6 ft | 0.837 | 0.974 | 0.0419 |
| 12 ft | 0.872 | 1.000 | 0.0112 |

The 12 ft setting passes the original scalar checks on this profile, including the 0.02 peak saturation limit. Its fine-field plume agreement exceeds 0.90 at stages 1 and 3 and falls to 0.872 and 0.834 at stages 6 and 8. The 4 ft setting also improves Tarbert's stage-six plume IoU from 0.738 to 0.872. The 6 and 12 ft sweep used Upper Ness alone, and the chosen values are exploratory. **Bulk surrogate training stays on hold.** Keep the original plume criterion for release and use native-cell overlap to diagnose how much error comes from subcell plume shape.

## External controlled wells

JutulDarcy 0.2.38 ran both 45-day, 8³ cases locally on Apple Silicon Julia 1.11.9. Each case uses two controlled injectors with one perforation each. The same permeability, porosity, depth datum, well index, rate schedule, BHP cap, gravity, density, viscosity and Corey curves enter both solvers. Rock compressibility accounts for storage. The match uses immiscible fluids and disables dissolution and practical residual trapping to isolate the well and flow comparison. JutulDarcy uses its own implicit multiphase and control solver with one numerical well cell per injector. The profile-convergence tests above use the project's separate dissolution and trapping models. [JutulDarcy well setup](https://sintefmath.github.io/JutulDarcy.jl/v0.2.38/examples/wells_intro)

| Metric across 45 daily reports | Homogeneous | Upper Ness 2, upscaled |
|---|---:|---:|
| Maximum pressure RMSE | 15.0 Pa | 28.1 Pa |
| Maximum gas saturation RMSE | 1.12 × 10⁻⁶ | 5.19 × 10⁻⁷ |
| Maximum BHP difference while both wells are flowing | 25 Pa | 54 Pa |
| Control mode agreement | 90/90 | 90/90 |
| Smallest plume IoU at gas saturation 0.01 | 1.000 | 1.000 |

The largest difference in final injected mass was 0.1305 kg for homogeneous well A, relative to about 920 kg delivered. Rates are integrated over three-hour external report steps. The comparison labels wells as rate-controlled, pressure-controlled or shut in. A flowing well is checked against its BHP and rate limits. When shut in, JutulDarcy reports the well's shut-in pressure and the project's controller retains its cap as the control value. These two diagnostic outputs can differ after shut-in and are excluded from the flowing BHP error. The benchmark establishes controlled-well agreement at the matched coarse resolution. The pressure- and saturation-field results do not establish spatial convergence on the 24³ and 48³ heterogeneous grids.

## Run locally

Use the existing Python environment and the extracted SPE10 property files. From sequential_game, set the paths below and install the pinned external simulator in a local Julia environment.

    data="$CO2_INPUT/spe10model2"
    out="$CO2_RUNS/p4c_external"
    baseline="$CO2_RUNS/p4c_plume"
    julia --project="$out/julia_env" -e 'using Pkg; Pkg.add(PackageSpec(name="JutulDarcy", version="0.2.38"))'
    python phase4c_completion.py "$data" "$baseline" "$out/completion"
    python phase4c_completion_sweep.py "$data" "$out/spacing"
    python phase4c_jutul.py build "$out/jutul" --data "$data"
    julia --project="$out/julia_env" phase4c_jutul.jl "$out/jutul"
    python phase4c_jutul.py compare "$out/jutul"
    python -m pytest -q test_phase4c_completion.py test_phase4c_plume.py test_phase4c.py test_phase4b.py test_phase4.py test_co2_xyz_wells.py test_co2_3d_study.py test_co2_xz_solver.py verified_workflow/test_adaptive_policy.py

The baseline directory contains the native 24³ and nested 48³ outputs from the prior plume follow-up. The local regression suite passed 75 tests.
