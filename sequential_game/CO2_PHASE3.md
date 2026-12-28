# Phase 3 — CO₂ well completions, interference and dissolution

This study follows CO2_3D_STUDY.md. Use the new CO2_PHASE3_WELLS_KAGGLE.ipynb
to run Phase 3 on CPU with only the **smerarawal/spe10model2** input. No previous
simulation data, credentials, network or neural checkpoints are used. Save the
co2_phase3_results.zip output. For resume attach the extracted phase3_final folder
to a fresh session. Keep a single prior folder and use the same code and settings.
Each completed case is written atomically. Budget enough time to save results
before the session ends.

From sequential_game on a local machine with NumPy, SciPy, pandas and Matplotlib:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_co2_phase3.py /path/to/spe10model2 /path/to/phase3_final --workers 4
    python report_co2_phase3.py /path/to/phase3_final
    python -m pytest -q test_co2_xyz_wells.py test_co2_3d_study.py test_co2_xz_solver.py verified_workflow/test_adaptive_policy.py
    python build_phase3_notebook.py

Rerun the first command with the same paths to resume. Code and SPE10 content
are checked against manifest.json. Use a different output folder for changes.
Always rebuild the notebook after source edits. The older notebook embeds its
original solver and is intentionally left unchanged for reproducibility.

## What changed

The original solver takes prescribed positive cell sources. That path and its
default dissolution rule remain available. With WellControl, construct a fresh
controller for each solver, rock, initial brine datum and well configuration.
Use no prescribed sources at the same time. Pass neither a controller nor sources
for shut-in. All completion coordinates are local feet in (x,y,z) order, depth
positive down. Field arrays are [z,y,x]. Each open segment uses the actual
intersection length with a layer. A well on a transverse face requires an
explicit support footprint to avoid ambiguous ownership.

The anisotropic Peaceman equivalent radius and directional index follow the
[PFLOTRAN well formulation](https://www.documentation.pflotran.org/theory_guide/well.html)
for axis-aligned intervals. We multiply the index by lagged total phase mobility.
All segments of a well see one unknown pressure at the midpoint plus the CO₂
hydrostatic head. The reported BHP buildup is relative to initial brine pressure
at that midpoint. It differs from the maximum reservoir-cell buildup.

For a frozen-mobility step with reservoir matrix A and connection distribution S,
we solve A p = rhs + S q using one sparse factorisation. Connection pressures
are S-transpose times p. With conductance J, each connection accepts

    q = J max(0, well pressure at the cell − connection pressure).

A small active-set solve enforces nonnegative connection rates and the requested
total for each well as an upper bound. A well reaches its requested rate below
the limit or operates at its limit with curtailed or zero flow. Negative rates
and crossflow through the wellbore are excluded. Rejected CFL trials are
recomputed. Only accepted timesteps enter the realised injection ledger.
Peak BHP is the maximum applied buildup among accepted steps, including a
binding limit with zero flow. This is an IMPES approximation with no wellbore
storage, friction, thermal model or calibrated skin. It is not a field controller.

## Experiment

The same 15 parent rocks, gravity, closed boundaries and 180 injection days
plus 60 shut-in days are used across 35 settings per rock. A requests 4e-7 m³/s
at (140,110) ft across depths 30–42 ft. Vertical B is at (340,110) ft at the
same depths or 36–42 ft for the short interval. Horizontal B is open along x
from 290 to 390 ft at y=110 ft and depth 35 ft. Controlled wells use radius
0.1 m, zero skin and a deliberately binding 0.35 MPa BHP buildup limit per
well. The limit is a synthetic stress test, unrelated to the historical 5 MPa
stage-end cell screen. No pipeline constraint is applied. Comparing A alone
with A alongside B isolates hydraulic interference under this schedule.

- fixed_shrinking_capacity and fixed_shrinking_mobile reproduce the two prescribed
  injection locations from Phase 2 with eight source cells per injector. Their
  physical footprint shrinks as the grid is refined.
- fixed_capacity and fixed_mobile instead project the same physical source box
  on each grid. The two source variants coincide at 4³ and 8³. fixed_off turns
  off dissolution at 8³. These prescribed runs use no BHP limit.
- vertical and mixed compare two vertical wells with vertical A plus horizontal B.
  At 8³ solo removes B, vertical_short shortens B, mixed_half halves the maximum
  timestep from one day and mixed_capacity uses the original dissolution law.
- mixed_box is an experimental spatial regularisation. For each axial segment it
  distributes injection by transverse overlap using widths from a 120 × 60 × 12 ft
  box, retaining the true open length along the well. Pressure and mobility use
  the same weights. WI is summed over weighted effective lengths with the support
  dimensions in the equivalent radius. It changes effective injectivity as well
  as spatial averaging. These dimensions are a sensitivity choice, not measured
  drainage radii. The box is deliberately wide relative to the well.
- Non-frozen grid tests use 4³, 8³ and 12³ after upscaling each parent anew.
  fixed_frozen, mixed_frozen and mixed_box_frozen use nested 4³, 8³ and 16³
  grids with identical piecewise-constant rock properties inherited from 4³.
  This removes changes in upscaling but discards fine geological detail.

## Dissolution

The original transfer is min(mobile mass, remaining capacity × (1-exp(-k dt))).
The brine capacity accessible to a trace of mobile gas increases with cell size.
The alternative caps transfer at the remaining capacity and consumes a fraction
1-exp(-k dt × unsaturated fraction) of available mobile mass. The unsaturated
fraction is unmet capacity divided by total cell brine capacity, or zero with
no capacity. Both laws retain the same experimental k=2e-7 per second and
solubility 30 kg/m³ of brine. The rate constant has a different interpretation
under each rule. Neither rule has a calibrated interface area, thermodynamics
or a validated trapped-gas dissolution process. Numerical stability is not a
criterion for choosing a physically correct kinetic law.

## Reading the files

stages.csv contains grid buildup, mass partition, pressure storage error and
realised injection for every stage. wells.csv includes the six active stages,
control durations and segment volumes in ascending coordinate order.
grid_deltas.csv subtracts finer from coarser results on identical rocks.
refinement.csv gives mean and maximum absolute differences and the number of
rocks with smaller or larger differences, using a 1e-10 tie tolerance.
Check both stages 6 and 8. A decrease is a diagnostic, not a convergence proof.
The regular 8-to-12 refinement ratio differs from 4-to-8. Give the nested
controls priority for interpreting grid effects. The comparison of rates under
BHP control also changes the mass supplied, so inspect dissolved fractions and
delivered mass alongside dissolved kg. The dashboard shows descriptive
averages and ranges. The 15 rocks include correlated SPE10 windows.

## Local results

The four-worker Mac run completed 525 cases and 4,200 stage rows in 355.6 s.
The largest relative cumulative mass discrepancy was 9.06e-15 and the largest
mean pressure storage discrepancy was 4.07e-10 MPa. All 40 targeted tests
passed, including an independent optimisation check on 20 small allocation
problems. The standalone notebook was tested by restoring 524 cases and
recomputing one missing case. The stage, well, refinement and interference
tables matched. The prescribed shrinking-source capacity path reproduced
Phase 2 peak pressure, mobile saturation peak and dissolved mass across all
three grids. These checks concern implementation and reproducibility.

At day 180, on the 8³ grid, A alone delivered 4,043.52 kg per case. Adding
vertical B reduced A's delivery by a mean of 804.00 kg (19.88%) and between
300.29 and 1,491.67 kg over the 15 paired rocks. The largest controlled BHP
buildup was 0.35 MPa. This is hydraulic interference in a synthetic closed
domain, without any shared pipeline curtailment.

The original shrinking-source 8³ to 12³ mean absolute dissolved mass change
was 1,153.12 kg. Changing only the transfer law reduced that to 686.75 kg.
The new transfer law with fixed prescribed support yielded 122.05 kg.
With fixed prescribed support at 8³ the original law dissolved a mean 99.987%
and the alternative 65.70%. The alternatives describe different kinetics.
The apparent stability of near-total dissolution alone does not validate it.

For mixed completions on the unchanged 4³ rock, mean absolute differences
between 8³ and 16³ at day 180 were as follows.

| Quantity | Cell connections | Fixed footprint |
|---|---:|---:|
| Dissolved mass (kg) | 1139.44 | 168.86 |
| Dissolved share (percentage points) | 18.51 | 3.24 |
| Peak mobile saturation | 0.07840 | 0.00688 |
| Peak grid buildup (MPa) | 0.00148 | 0.00169 |
| Delivered mass (kg) | 55.56 | 57.32 |

The dissolved mass gap fell by 85.2% between source representations. At day
240 the corresponding gaps were 1,111.03 and 171.58 kg. Within the fixed
footprint runs, the dissolved mass gap decreased on refinement for 11/15
rocks, but the peak saturation gap increased for 9/15. Pressure and throughput
were slightly more sensitive on average than with cell connections. Keep
both options for research. Resolve near-well support and compare partitioning
against a finer independent reference before adopting a training-label model.
