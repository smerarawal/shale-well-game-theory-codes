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
