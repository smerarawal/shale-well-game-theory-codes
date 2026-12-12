# CO2 surrogate path from 2D x-z to 3D

## Current evidence

The present dataset and solver are 2D x-z slices coarsened to 24 x 24 cells.
In the uploaded three-seed comparison, CCS-GNN has the strongest balanced
neural-only result at the sixth rollout stage: mean pressure RMSE about 244 kPa,
mean absolute pmax error about 649 kPa, plume IoU about 0.89 at mobile gas
saturation 0.01, and p95 predicted stage mass-balance error about 137 kg. CCS
has lower mass-balance error (about 112 kg), while plain GNN is competitive on
pressure. These averages hide substantially harder cases in the challenging
synthetic cohort. The results establish a useful 2D baseline; they do not
validate a 3D model or establish game-payoff accuracy.

## 3D port status (10 December 2026)

- A first research-code port now exists at `co2_xyz_solver.py`. It uses
  `[z,y,x]` arrays, anisotropic `Kx/Ky/Kz`, 3D face transmissibilities,
  gravity-aware phase fluxes, point-cell injection sources, and the same
  simplified trapping/dissolution model as the x-z pilot.
- This is implementation progress, not validation. No 3D CO2 geology input is
  currently attached in the project evidence; the available multiwell data is
  a 2D x-z dataset. Do not extrude that slice and call it a 3D geology.
- Do not generate surrogate training labels from this port until its equations
  and numerical behavior have been reviewed and it passes the checks below.
- `run_co2_xyz_cohort_sweep.py` now supports a matched sweep over the five
  project labels (Friendly, Intermediate, Challenging, Tarbert, Upper Ness),
  with multiple independent 3D NPZ realizations per cohort and cohort plots.
  The required five-cohort 3D input bundle has not been supplied yet.
- It is a closed-boundary, constant-density/viscosity experimental model. It
  does not yet model capillary pressure, pressure-dependent properties,
  geomechanics, well indices/completions, or calibrated field physics. Its
  pressure output is not evidence of a field-safe pressure forecast.

### First synthetic verification results (11 December 2026)

The first Kaggle verification run reported preliminary passes for the small
numerical checks: hydrostatic drift was 2.1e-10 Pa; one-cell-y 3D/2D pressure
difference was 1.4e-7 Pa and mobile-saturation difference 3.1e-17; gas centroid
moved 0.316 m shallower over 10 days with gravity and did not move in the
zero-gravity control; the one-day/half-day run differed by 0.55 Pa in pressure
and 1.37e-4 in mobile saturation. Six-stage synthetic rollouts had relative
mass errors around 1e-15 and respected saturation bounds.

That run exposed an initial-condition and figure issue in the rollout cases:
they began at uniform zero pressure, so the evolving pressure included the
startup hydrostatic gradient. The plotted central-y plume slice also missed
the injector cells. The latest runner initializes brine hydrostatically,
reports overpressure above that initial field, and plots a max-over-y plume
projection. These corrected rollout outputs still need to be rerun and
reviewed. The previous mass, parity, and buoyancy checks remain useful as
limited numerical evidence, not as field validation.

## Recommended 3D phases

### Phase 1: specify the physical model and geometry

- Define the target grid, cell dimensions, well locations/completions, pressure
  reference, boundary conditions, and whether the game uses leases in separate
  horizontal regions.
- Keep x and y horizontal and z vertical. Preserve anisotropic Kx, Ky, and Kz;
  do not infer 3D behavior by extruding a 2D x-z slice.
- Decide a coarse SPE10 representation before data generation. The native
  60 x 220 x 85 grid is roughly 1.12 million cells, so begin with a cropped and
  coarsened 3D test block and document the upscaling for each permeability
  direction.

### Phase 2: extend and validate the solver

- Review and refine the current 3D finite-volume pressure prototype, which has
  x, y, and z face transmissibilities, anisotropic permeability, point-well
  source terms, and closed external boundaries. Add other boundary or
  completion models only after the target static model and game rules are set.
- Include vertical gravity consistently in phase fluxes. Carry the CO2 state
  variables needed for Markov rollouts: pressure, mobile gas, trapped gas,
  historical maximum gas saturation, and dissolved CO2.
- Verify closed-domain mass conservation, hydrostatic equilibrium, buoyant rise
  in a homogeneous column, a one-dimensional limiting case, well/source
  accounting, and grid/time-step refinement. Compare a 3D model with a
  one-cell-wide y slice against the existing 2D solver where assumptions match.
- Have a reservoir-physics reviewer validate the flux, trapping, dissolution,
  and boundary formulations before generating the large training set.

**Current status:** several small synthetic numerical checks passed, but the
corrected hydrostatic-initialized rollout has not yet been rerun. Keep the
solver experimental until the corrected run, refinement study, and physics
review are complete.

### Phase 3: build a small 3D trajectory dataset

- Start with homogeneous and layered synthetic blocks, then connected and
  disconnected channel cases, then cropped Tarbert and Upper Ness blocks.
- Split by independent geology realization, not by transition rows, to prevent
  the same rock field leaking across train and test.
- Track solver mass residuals, phase saturation bounds, buoyant segregation,
  plume extent, and pressure peaks for each sample before training.

**Required input decision:** use a real 3D static model (with units, grid
orientation, and Kx/Ky/Kz) if available. Otherwise begin with explicitly
synthetic homogeneous/layered/channelized 3D realizations and report results as
synthetic-model evidence only. The existing 2D dataset cannot answer 3D well
interference or arbitrary well-placement questions.

### Phase 4: train and compare 3D surrogates

- Begin with 3D CCS/U-Net and a 3D permeability-aware GNN; compare CCS-GNN only
  after both components have reliable 3D baselines.
- Train one-step and full six-stage rollout variants, preserve the CO2 pressure
  prior as a separate ablation, and evaluate pressure, pmax, mobile/trapped gas,
  dissolved CO2, plume overlap at multiple cutoffs, mass balance, and inference
  time against the 3D solver.
- Re-select the architecture in 3D. The 2D winner may not remain the winner
  because lateral connectivity and 3D well interference add new structure.

## Optional 2D ablation, separate from the 3D transition

Drop GNN-LSTM. Compare CCS and CCS-GNN with three seeds using six-stage
pushforward training, first without a plume loss and then with a modest soft-Dice
loss. Report threshold sensitivity at mobile-gas cutoffs 0.005, 0.01, and 0.02,
plus precision/recall, plume-area error, pressure/pmax, mass balance, and
per-geology results. Tune the plume-loss weight on validation data and reserve
the test split for final reporting.
