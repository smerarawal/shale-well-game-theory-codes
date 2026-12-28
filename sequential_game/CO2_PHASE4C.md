# Phase 4C

## Study design

The study uses the same 15 parent maps as Phase 4B, three per cohort, and the same six 30-day injection stages followed by 60 days of shut-in. Each operator can stay out or choose among 12 completion, site and schedule combinations. The exact 12³ and 16³ games evaluate all 169 profiles under the central economics and use the existing 20 ft minimum spacing. Open games apply injector control and spacing. Screened games also require the maximum grid pressure buildup at the eight stage ends to stay at or below 0.35 MPa. Injector control separately enforces a 0.35 MPa bottom-hole buildup limit. These are study thresholds.

The 24³ runs replay the 47 unique Phase 4B recommendation pairs. This is the native resolution of the parent geology. The two identified failure cases also run at 32³, which rediscretizes the same parent model without adding geological observations. All primary simulations use the full 120 × 60 × 12 ft box with widths applied transverse to the completion. The two targeted cases also use half that footprint and three additional width multipliers, daily and half-day time steps and zero and 10⁻⁹ m²/s diffusivity. The additional width scan uses daily steps and nonzero diffusion. Footprint dimensions and diffusivity are study assumptions.

The scalar thresholds carry over from Phase 4B. Require matching pressure classification, ≤0.01 MPa peak pressure difference, ≤2% delivered-mass difference, ≤5 percentage points dissolved-share difference after injection and shut-in and ≤0.02 peak mobile saturation difference. The spatial screen adds pressure buildup RMSE ≤0.01 MPa, mobile and trapped saturation RMSE ≤0.02 each, aqueous concentration RMSE ≤1.5 kg/m³ and plume intersection over union ≥0.90 at each saved stage (1, 3, 6, 8). Plume means total gas saturation ≥0.01. Spatial fields are compared as piecewise constant finite-volume fields on the common physical partition of both grids. The limits are for a research study. A passing profile is eligible for method development under the stated comparison and does not qualify an unseen geology.

## Aqueous diffusion

The solver now transports dissolved CO₂ by an optional conservative finite-volume diffusion update with closed boundaries. Face conductance uses the harmonic average of water volume, the effective diffusivity and center-to-center distance. The update subcycles conservatively to keep the explicit diffusion update stable. The default diffusivity of zero preserves existing scenarios. Phase 4C uses 10⁻⁹ m²/s. It does not calibrate this value for SPE10 or a field site.

The matched NIST FiPy benchmark transfers an initial cosine concentration through still brine with impermeable ends. It includes constant porosity and a porosity jump using equal meshes and a common final time. Maximum concentration differences across all 12 runs are 0.02365 kg/m³. The maximum absolute analytic error at 48 cells and time step 0.00025 is 0.000100 kg/m³ for the uniform case. The independent reference is an external finite-volume PDE solver. [NIST FiPy documentation](https://pages.nist.gov/fipy/en/stable/)

The coupled zero-flow test uses independently integrated equations for mobile gas, diffusion and aqueous concentration. At 24 cells, reducing the maximum step from one day to a quarter day reduces dissolved-share error from 0.1807 to 0.0449 percentage points. Reference and project model share the same kinetic law. The tests verify the transport term and its coupling to dissolution under matched conditions. A flowing multiphase reservoir simulator comparison remains outstanding.

## Reproduce

Run from sequential_game after installing the requirements and making the Phase 4 results and extracted SPE10 inputs available. The old Phase 4 results can be read directly. Recompute into a fresh Phase 4 directory if regenerating those results with the updated solver, since the existing manifests intentionally pin source hashes.

    python -m pip install -r requirements-phase4c.txt
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
    data="$CO2_INPUT/spe10model2"
    prior="$CO2_RUNS/phase4_output/p4games"
    out="$CO2_RUNS/p4c"
    python phase4c_study.py "$data" "$prior" "$out/profiles" --workers 6
    python phase4c_benchmark.py "$out"
    python phase4c_targeted.py "$data" "$out"
    python phase4c_footprint_scan.py "$data" "$out"
    python phase4c_analysis.py "$prior" "$out"
    python -m pytest -q test_phase4c.py test_phase4b.py test_phase4.py test_co2_xyz_wells.py test_co2_3d_study.py test_co2_xz_solver.py verified_workflow/test_adaptive_policy.py

JSON checkpoints save one complete profile at a time. Resume with the same inputs and settings. The results archive includes the scalar and spatial checks, complete fine-grid game payoffs and maximum feasible unilateral gains, the two failure diagnostics, benchmark tables and raw fields for the grid comparison. Read label_config.json for the training decision and scalar.csv for profile-level eligibility. The 24³/32³ grids are comparison resolutions, with training approval withheld pending stronger spatial convergence and geological validation.

## Local results

The main run completed 5,159 joint profiles in 20.3 minutes using six local workers. The targeted follow-ups add two 32³ profiles and 12 footprint-scan profiles. All 67 selected regression tests passed.

| Grid pair | Scalar pass | Screen agreement | Combined scalar and spatial pass |
|---|---:|---:|---:|
| 12³ and 16³ | 45/47 | 47/47 | 9/47 |
| 12³ and 24³ | 25/47 | 41/47 | 7/47 |
| 16³ and 24³ | 29/47 | 41/47 | 7/47 |

The worst 16³-to-24³ differences were 0.04665 MPa in peak pressure, 1.74% in delivered mass, 8.97 percentage points in end-of-injection dissolved share and 0.214 in peak mobile saturation. This gives a concrete hold on bulk 3D training labels despite the closer agreement between 12³ and 16³.

At full width and daily steps, Tarbert replicate 0 had a 16³-to-24³ dissolved-share difference of 1.74 percentage points and a peak mobile saturation difference of 0.013. It passed the scalar checks against 32³ at 24³, while stage-six plume overlap was only 0.648. Upper Ness replicate 2 had a 16³-to-24³ peak mobile saturation difference of 0.182, and halving the step left it at 0.182 to three decimals. The 24³-to-32³ pressure difference there was 0.0138 MPa and stage-six plume overlap was 0.514. The additional width trials failed the spatial screen for both maps. This sensitivity points to grid resolution and the well representation. It does not identify a physically calibrated footprint.

| Game | Identical 12³ and 16³ sets | Original 8³ choices still retained at 16³ |
|---|---:|---:|
| Open Nash | 13/15 maps | 10/16 choices |
| Screened Nash | 14/15 maps | 11/16 choices |
| Open planner | 14/15 maps | 18/25 choices |
| Screened planner | 12/15 maps | 18/25 choices |

Every game had at least one pure Nash equilibrium. The game check covers both grids exhaustively in the original action menu, with the full fixed footprint and diffusion. The 24³ reference covers selected profile replays. Exact game results at 24³ and the expanded Phase 4B menu are outside this comparison. The screen checks model pressure buildup at stage ends and makes no field safety claim.
