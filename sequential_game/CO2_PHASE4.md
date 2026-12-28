# Phase 4 — 3D well placement and injection games

The research question is whether operators competing for shared capacity and
pressure headroom choose the same wells and schedules as a coordinator, and
how those answers depend on the numerical and economic assumptions.

## Reproduce

Start from the phase 4 branch in sequential_game. Use Python 3.12, SciPy,
NumPy, pandas and Matplotlib. The input directory contains both extracted
SPE10MODEL2_PERM.INC and SPE10MODEL2_PHI.INC. Example shell commands follow.

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
    python phase4_games.py "$CO2_INPUT/spe10model2" "$CO2_RUNS/phase4_output/p4games" --workers 5
    python phase4_refinement.py "$CO2_INPUT/spe10model2" "$CO2_RUNS/phase4_output/p4physics" --workers 3
    python phase4_report.py "$CO2_RUNS/phase4_output"
    python -m pytest -q test_phase4.py test_co2_xyz_wells.py test_co2_3d_study.py test_co2_xz_solver.py verified_workflow/test_adaptive_policy.py
    python build_phase4_notebook.py

The first two commands can run concurrently. Run the third after both finish.
Use a fresh folder for different code or settings. Individual profiles and
physics cases are checkpointed by atomic JSON writes. Rerun the same commands
for resume. Check manifest hashes before reusing results. QUICK is a reduced
base-game run with one rock per cohort. It omits alternative payoff tables.

For Kaggle, import CO2_PHASE4_PLACEMENT_CONTROL_KAGGLE.ipynb. Attach only
smerarawal/spe10model2, use CPU and Run All with internet off. No neural
weights or prior Phase 3 outputs are needed. Optionally attach a single
extracted phase4_output folder from the same version and mode to resume in a
fresh session. The notebook uses two workers and runs the studies sequentially.
Save co2_phase4_results.zip. Rebuild the notebook after changing any source.

## Decision model

Two players simultaneously choose no well or one of two exclusive pads ×
three completions × two precommitted schedules. The Cartesian product has
13 × 13 = 169 profiles. The solver updates injection as pressure evolves.
There is no strategic replanning during a rollout. Pure-strategy equilibrium
over these finite schedules is distinct from a multi-year Markov equilibrium.

- A inner/outer coordinates are (185,110)/(85,65) ft. B has (295,130)/(395,175).
  Vertical intervals are 30–42 or 36–42 ft deep. The alternative is a 100 ft
  x-directed interval centred at the pad at depth 35 ft. Spacing is the shortest
  plan-view distance between traces. Staying out has no well cost or injection.
- Full requests 4e-7 m³/s each stage. Ramp multipliers are .5, .5, .75, .75, 1, 1.
  Shared capacity is 6e-7 m³/s. Requests are scaled proportionately when
  oversubscribed. Unused dispatch following pressure curtailment is not reassigned.
  Six 30-day injection stages are followed by 60 days of shut-in.
- The Phase 3 well solver limits midpoint BHP buildup to 0.35 MPa at accepted
  timesteps. The separate grid screen compares the maximum of eight stage-end
  cell buildup peaks with 0.35 MPa above initial hydrostatic pressure. Matching
  thresholds are illustrative. They refer to different physical quantities.
  Internal grid peaks between observations and field safety are not certified.
- Open uses 20 ft spacing (all 169 qualify). Screen adds the stage-end constraint.
  Spacing alone requires 100 ft. Wide alone requires 150 ft and was added as
  an exploratory sensitivity after inspecting the 100 ft results. These tests
  reuse the same physical trajectories. Shared constraints restrict both
  incumbent profiles and unilateral deviations.
- Each payoff in synthetic units equals (credit − 0.12) × delivered tonnes
  − booking cost × requested tonnes − capital multiplier × (drill + access)
  − 0.08 fixed closure cost for a drilled well. Drill costs are 0.55 vertical,
  0.50 short or 0.85 horizontal. Outer access adds 0.04. Booking is modelled
  as a resource cost rather than a transfer rebated to the operators. Central
  parameters (credit, capital multiplier, booking) are (1,1,.08). Alternatives
  are (1,1,0), (1,1,.20) and (.45,1.5,.08). None are market estimates.
- A pure equilibrium has no feasible unilateral improvement exceeding 1e-9.
  A planner maximises summed operator payoffs among the same feasible profiles.
  All ties are retained. Best and worst gaps compare planner welfare with
  equilibrium welfare. Missing gaps indicate no pure equilibrium. Gains from
  sequentially reoptimising schedules, then completions, then sites or entry
  depend on this order.

## Design and uncertainty

Base uses the 8³ grid, standard well connections and mobile-limited kinetics
from CO2_PHASE3.md. The same 15 parent rocks are evaluated at 4³. On replicate
zero from each of five cohorts, also evaluate the Phase 3 fixed footprint and
the original capacity-limited dissolution rule separately at 8³. That gives
40 full menus, 6,760 profiles and 640 analyses from four economic cases and
four rules. These analyses reuse profiles and are not independent observations.
Each parent is independently upscaled at each game resolution. See CO2_3D_STUDY.md
for generation, SPE10 windows and boundaries. Numbered cases correspond to
deterministic replicate indices. SPE10 windows are from the same benchmark.

The geology-known games let operators condition choices on each map. For a
common decision before learning the geology, average each player's payoffs
within each cohort and then weight friendly, intermediate, challenging,
Tarbert and Upper Ness by (1,1,1,1,1), (1,1,3,1,3) or (3,1,1,1,1), normalised.
The screen in this problem must hold in every map. The information value
is the weighted map-specific optimum minus the best common payoff. These
weights are sensitivity cases, not estimated probabilities.

The separate numerical study uses Phase 3 mixed coordinates, no binding
pipeline, one rock per cohort, fixed 4³ geology replicated on 4³, 8³ and
16³ grids, and seven variants. Cell uses individual connections. Half-width
and box use transverse support dimensions from 60 × 30 × 6 and 120 × 60 × 12 ft.
Slower, faster and off use the full box with 0.5, 2 and 0 times the 2e-7/s
coefficient. Half-day halves the maximum timestep for the full box. Model
assumptions are changed one at a time relative to box. This suite measures
numerical sensitivity, not error against field observations.

## Local run

All 6,760 profiles and 105 numerical cases finished. The game runner logged
821 seconds with five workers and the parallel numerical study logged 463
seconds with three. These are local timings. The maximum relative mass error
was 1.51e-14. Maximum mean pressure storage error was 4.12e-10 MPa. The maximum
applied BHP buildup was 0.35 MPa. Fifty tests passed. A notebook replay from
a copy missing one game and one physics checkpoint regenerated every CSV
to matching values. This is a local test, not a Kaggle timing measurement.

**Central open game.** All 15 maps had pure equilibria, 16 profiles in total.
Five profiles across four maps (three challenging and one Tarbert) exceeded
the grid screen. Enforcing the screen left at least one feasible equilibrium
in every map. Neither claim is a probability of field failure. The 100 ft
rule removed 20 options but left equilibrium and planner sets unchanged.
The exploratory 150 ft rule left 125 choices and changed both sets on 12 maps.

The coordinator's mean advantage over the best equilibrium was 0.090245 units
(mean planner value 3.434117). With equal weights over tied solutions within
each map, mean requests declined from 8,087 to 6,874 kg while delivered mass
declined from 5,902 to 5,883 kg. Both players requested full rates at every
central open equilibrium. No horizontal well appeared in those equilibrium
or planner sets. This depends on the menu, credit and drill premium.
Holding sites and completions fixed first recovered 0.084870 units via
schedule changes. Completion changes added 0.005375. The final site/entry
step added zero. Site choice still varies with geology. Removing booking
cost lowered the mean gap to 0.00375 and made a planner profile stable on
10/15 maps, compared with 0/15 centrally. The result is sensitive to whether
unused requests actually incur costs.

**Numerical robustness.** Exact open central pure sets matched 8/15 between
4³ and 8³. Planner sets matched 9/15. Against the base game the fixed footprint
matched each set in 4/5 maps and the older dissolution law in 5/5. This
small subset does not establish invariance. On the separate frozen-rock
suite at day 180, mean absolute 8³-to-16³ dissolved mass changes were 1217.82 kg
(cell), 344.08 kg (half-width) and 167.42 kg (box). Half-day gave 172.49 kg.
With the full footprint on 16³, slowing and doubling the kinetic coefficient
moved the mean dissolved share from 64.93% to 45.83% and 80.36% respectively.
A wider footprint regularises mass but changes near-well physics. There is
no calibrated dissolution law or established decision-level grid convergence.
Prioritise finer-grid replay of deviations and independent transport validation.

## Output guide

- p4games/profiles.csv and per-profile JSON files contain mass, pressure,
  curtailment and the full eight-stage ledgers. p4games/games.csv retains
  equilibrium and planner sets, counts, welfare and deviation gains.
- central_profiles.csv, solution_sets.csv and coordination_decomposition.csv
  connect individual deviations to physical outcomes. The decomposition has
  one row per best equilibrium. Average within each map before averaging maps.
- robustness.csv compares exact sets and overlaps. planner_transfer.csv scores
  alternative planner choices under the base model. uncertainty.csv reports
  common plans and information values.
- p4physics/physics.csv contains numerical histories. differences.csv reports
  signed coarse minus fine and sensitivity.csv reports mean absolute changes.
  placement.png and refinement.png show maps, welfare gaps and numerical trends.
