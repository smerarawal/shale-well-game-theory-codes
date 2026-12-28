# Phase 4C | Plume transport follow-up

## Solver changes

The experimental solver can use one set of pressure-dependent, phase-upwind transmissibilities for both the pressure assembly and transport. An active-set iteration checks the resulting local volume residual against storage and injection before advancing saturation. The two-phase flux includes hydrostatic head for each fluid. The legacy pressure solve assembled lagged arithmetic face mobility and then used upwind mobility for transport.

The optional Land scanning rule increases the trapped fraction along a retreat curve and honors previous trapping. It avoids assigning the full residual target immediately on the first small retreat. The target and scanning curve assume a positive Land coefficient. Legacy settings remain available and are the defaults for existing workflows. The follow-up uses the new options explicitly and compares them individually on the difficult cases. The isolated changes were insufficient to recover spatial agreement on those cases.

## Independent flowing multiphase benchmark

A separate one-dimensional implementation eliminates pressure from the incompressible closed-column Darcy equations. The gas flows upward and brine downward with zero total flux. The reference simultaneously integrates gas transport, dissolved advection and diffusion, and finite-rate transfer with SciPy DOP853. Its reference equations import no production-solver numerics. The matched XYZ runs use the same fluids and kinetics, near-zero residual trapping and the usual small compressibility. The test includes uniform and layered permeability, 24 and 48 vertical cells, two step sizes and outputs at 2, 7 and 14 days.

At 1.5-hour steps, the largest gas saturation RMSE for the corrected solver was 0.00448. Maximum dissolved-share error was 0.0315 percentage points and maximum relative carbon balance error was below 4×10⁻¹⁵. At six-hour steps these maximum errors were 0.00818 and 0.1143 percentage points. On the 24-cell configurations, the legacy solver returned results with larger errors. The legacy solver exceeded saturation bounds on all four 48-cell configurations. Those failures are retained in the CSV. The benchmark verifies flow and dissolution on a column with independent equations and integration. An external 3D reservoir-deck comparison with controlled wells is still open.

## 3D plume convergence

The follow-up ran 22 paired profiles across all five cohorts plus two nested 48³ references for the Phase 4C failure cases. The 48³ grid subdivides the native SPE10 cells without shifting the geology boundaries. All runs use the same study footprint and effective diffusivity as Phase 4C. Native-restricted saturation is a gas-pore-volume-preserving average. Its overlap is an additional reporting-scale diagnostic. The original field gate uses the two piecewise-constant fields on their common partition and was kept for the acceptance decision.

| 24³ versus nested 48³ | Tarbert 0 | Upper Ness 2 |
|---|---:|---:|
| End-of-injection plume intersection over union | 0.738 | 0.665 |
| Same comparison on native 24³ reporting cells | 0.923 | 0.859 |
| End-of-injection dissolved-share difference | 0.063 pp | 1.216 pp |
| Peak mobile saturation difference | 0.0287 | 0.0519 |

Both cases exceed the 0.02 peak-saturation tolerance, and both fail the 0.90 original spatial gate. The native-restricted comparison shows that some error is subcell location or threshold sensitivity, especially in Tarbert. Upper Ness also has peak and footprint disagreement after accounting for the reporting scale. The study points to resolving flow and near-well mixing on nested grids before releasing training labels. **Bulk surrogate training remains on hold.**

## Reproduce

From sequential_game in the project environment with SPE10 inputs and the Phase 4 output, run

    data="$CO2_INPUT/spe10model2"
    prior="$CO2_RUNS/phase4_output/p4games"
    out="$CO2_RUNS/p4c_plume"
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
    python phase4c_plume.py "$data" "$prior" "$out"
    python phase4c_nested_plume.py "$data" "$out"
    python phase4c_flowing_reference.py "$out"
    python -m pytest -q test_phase4c_plume.py test_phase4c.py test_phase4b.py test_phase4.py test_co2_xyz_wells.py test_co2_3d_study.py test_co2_xz_solver.py verified_workflow/test_adaptive_policy.py

The local suite passed 71 tests. The results archive includes all profile fields and the convergence and benchmark tables.
