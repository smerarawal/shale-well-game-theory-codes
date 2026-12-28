# Phase 4B | Resolution, placement and dissolution

## Scope

We replayed central Phase 4 recommendations on the same 15 parent maps, three per cohort. These are paired sensitivity tests on previously studied maps. The study covers six 30-day injection periods and 60 days of shut-in. All results refer to the experimental simulator. The pressure screen uses the maximum grid buildup sampled at the eight period ends. The injector separately limits bottom-hole buildup at solver steps. Both thresholds are 0.35 MPa. Neither measures absolute pressure or establishes field safety.

Each operator could stay out or choose a pad, completion and schedule. We kept every tied open and screened recommendation, then replayed all 12 alternatives per operator with the other action fixed. A screened deviation must also meet the grid screen. Gain is the best feasible unilateral improvement, with zero for staying put. Infeasible incumbents have undefined gain and regret. We certify the planner optimum over the original 169 choices by simulating all contenders and checking that even full pipeline allocation cannot make any omitted pair tie the best feasible welfare. This uses positive delivered-mass credit and fixed requested-rate charges. We do not enumerate the full fine-grid Nash sets.

The 24³ parent is remapped by physical cell overlap, harmonic along each permeability direction and arithmetic transversely. Porosity uses volume weighting. The 16³ grid is non-nested. Refinement can change well-cell alignment as well as rock properties. The accelerated sparse factorization reuses symbolic structure only. Use separate processes because the solver binding changes temporarily.

## Local results

There were 4,132 new profile simulations, comprising 1,029 at 12³ and 1,021 at 16³ with default connections, 282 alternative footprints and 1,800 extra placement pairs. We also used 2,535 original base profiles. The 47 unique map and action combinations represent 82 recommendations counting repeated roles, rules and ties. All 3,936 fine-grid unilateral deviation records were evaluated, sharing simulations where applicable. The full regression suite listed below passed 62 tests.

| Original 8³ recommendation | 12³ feasible | 12³ retained | 16³ feasible | 16³ retained |
|---|---:|---:|---:|---:|
| Open Nash, 16 | 16 | 10 | 16 | 10 |
| Screened Nash, 16 | 13 | 11 | 12 | 10 |
| Open planner, 25 | 25 | 17 | 25 | 17 |
| Screened planner, 25 | 24 | 17 | 23 | 17 |

Retained means still Nash for equilibrium rows or still globally optimal for planner rows. Matching counts need not represent identical profiles. At 16³, four screened equilibria violate the screen and two others admit a profitable feasible deviation. The largest open unilateral gain on an old Nash profile was 0.08194 payoff units. Worst open planner regret was 0.05114. These losses rule out treating 8³ choices as definitive.

### Training labels

Exploratory tolerances chosen for this study require agreement on the screen, ≤0.01 MPa peak difference, ≤2% delivered mass difference relative to the finer grid, ≤5 percentage points of dissolved share at both day 180 and day 240, and ≤0.02 peak mobile saturation difference at day 180. Each row compares the same 47 default-menu recommendations. Fixed footprints use only the two transverse widths of the stated box. These modify drainage and injection, so adopting one changes the model.

| 12³ versus 16³ | All checks | Screen agreement | Worst peak MPa difference | Worst mass % | Worst day 180 dissolved pp | Worst mobile difference |
|---|---:|---:|---:|---:|---:|---:|
| Cell | 2/47 | 45/47 | 0.00205 | 1.60 | 15.39 | 0.11445 |
| 60 × 30 × 6 ft | 17/47 | 47/47 | 0.01078 | 1.42 | 14.85 | 0.06584 |
| 120 × 60 × 12 ft | 45/47 | 47/47 | 0.00894 | 1.26 | 6.44 | 0.02094 |

Full support failed on Tarbert replicate 0 (inner short ramp versus inner vertical full, 6.44 pp dissolution and 0.02090 saturation) and Upper Ness replicate 2 (reverse choices, 0.02094 saturation). Against 16³, 8³ passed 0/47 with cell support and 28/47 with full support. The full box is worth testing at 12³ for screening. No grid yet qualifies for general training labels. Compare 16³ against 24³, justify the physical support, repeat deviations with that support and test spatial fields and unseen maps before training. Scalar matches cannot validate plume geometry.

### Menu effects

Across 15 maps × five price/cost cases × three rules, each menu was solved 225 times. Adding the third pad changed the central open Nash set on 3/15 maps and the central planner set on none. Under central screening neither set changed. With discounted laterals and wide screening the changes reached 14/15 Nash sets and 11/15 planner sets. A third-pad premium erased all menu effects in that scenario. These results show interaction between geometry and costs at 8³. The new menu has not been verified on finer grids.

## Expanded games

At 8³ each operator gains a third exclusive pad at (145,166) or (335,74) ft, with a 34–46 ft deep vertical or a 100 ft y-directed lateral at depth 35 ft. Each has full and ramp schedules. All 289 combinations were simulated per map. Plan-view completion spacing is 20 ft for open and screen and 150 ft for wide screen. The economic analysis reuses the same physics.

Synthetic payoff is (price − 0.12) × delivered tonnes − 0.08 × requested tonnes − capital − access − 0.08 closure, with zero for staying out. Price is 1. Capital is 0.50 short, 0.55 vertical, 0.58 deep and 0.85 lateral. Access is 0 inner, 0.04 outer and 0.02 third. Separate sensitivities lower price to 0.70, add 0.25 third access, discount lateral capital by 45%, or raise B's capital by 50%. Compare each expanded game to the original menu at identical prices and spacing. Changes across cases are conditional on these illustrative costs.

## Dissolution

Independent DOP853 integration tracks dissolved mass D per pore volume and remaining gas M = initial gas − D. Available capacity is 30(1 − M/650) − D, truncated at zero. The capacity law scales with that deficit and the mobile law with gas mass times fractional deficit. We compare both against zero-flow XYZ runs at initial gas saturations 0.002, 0.04 and 0.10 after 1, 30 and 180 days. Worst absolute errors in percentage points of initial gas follow.

| Maximum step (days) | Mobile | Capacity |
|---|---:|---:|
| 1 | 0.23469 | 0.01569 |
| 0.5 | 0.11655 | 0.00783 |
| 0.25 | 0.05808 | 0.00391 |

This verifies time integration under shared assumptions. It cannot identify which kinetic law is physical. For a separate transport check we integrated the fixed-top, impermeable-base diffusion solution in [Wen et al., §3.1, Π = 0](https://arxiv.org/pdf/1801.02537). Across five dimensionless times from 0.001 to 0.3, the independent finite-volume slab's largest normalized uptake error fell from 0.02064 at 8 cells to 0.000558 at 64. XYZ's saturated top layer transferred zero dissolved mass into fresh still brine in one day. XYZ lacks molecular diffusion. This diagnostic has different boundary conditions from the slab and cannot be scored as a matched field benchmark. The slab prototype does not change the production solver. A matched multiphase simulator comparison remains open.

## Reproduce

From sequential_game with Python 3.12 and extracted SPE10 Model 2 permeability and porosity files, use completed Phase 4 games including the raw base checkpoints and games.csv. See [Phase 4](CO2_PHASE4.md) for generation. Use a new output directory if changing the source, parent maps or baseline. Run in order.

    python -m pip install -r requirements-phase4b.txt
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
    prior="$CO2_RUNS/phase4_output/p4games"
    out="$CO2_RUNS/p4b"
    python phase4b_replay.py "$CO2_INPUT/spe10model2" "$prior" "$out/replay" --workers 5
    python phase4b_extra.py "$CO2_INPUT/spe10model2" "$prior" "$out" --workers 5
    python phase4b_dissolution.py "$out"
    python phase4b_analysis.py "$prior" "$out"
    python -m pytest -q test_phase4b.py test_phase4.py test_co2_xyz_wells.py test_co2_3d_study.py test_co2_xz_solver.py verified_workflow/test_adaptive_policy.py

The replay and extra scripts checkpoint individual profiles. Resume with the same commands. The analysis reads all required deviations and refuses uncertified planner comparisons. See decisions.csv, deviations.csv, simulated.csv, grid.csv, expanded.csv, kinetics.csv and diffusion.csv.
