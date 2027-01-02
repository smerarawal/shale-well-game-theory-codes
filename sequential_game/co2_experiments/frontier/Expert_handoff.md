# 3D CO₂ surrogate and solver review

## Decision requested

Should an action-conditioned surrogate rank proposals for solver verification, and what numerical checks should precede reinforcement learning? The central issue is the difference between small average prediction errors and much larger local errors at the pressure limit. RL remains on hold. Every selected proposal must still undergo a solver check.

## Completed GPU study

Upgrade_results.zip reports 3,337 seconds on one Tesla T4. Seven variants, three seeds each, 21 checkpoints and 12,544 stage records including ensembles. The expanded model trained on 49 trajectories from 19 maps. Separate groups of four calibration and four test maps supplied 16 trajectories each. Six earlier maps were kept for diagnostics. The test included one Upper Ness map and no fresh Tarbert map. Four profiles per map and eight stages per profile yield 128 ensemble snapshots per variant.

| Variant | Mean field RMSE in MPa | Worst peak underprediction in MPa | Mean cumulative mass error | Plume IoU |
|---|---:|---:|---:|---:|
| Original | 0.01135 | 0.2873 | 3.21% | 0.404 |
| Expanded | 0.01087 | 0.2740 | 2.55% | 0.499 |
| Plume | 0.01065 | 0.3107 | 2.82% | 0.555 |
| Pressure | 0.00842 | 0.2557 | 1.92% | 0.370 |
| Joint | 0.00971 | 0.2794 | 1.78% | 0.467 |
| Dilated | 0.00949 | 0.2649 | 2.33% | 0.467 |
| Rollout | 0.00954 | 0.2784 | 2.34% | 0.414 |

IoU uses a 1% gas saturation contour and excludes empty unions. Denominators differ by model. On the same 94 snapshots with a nonempty reference plume, original, plume, pressure and joint scored 0.460, 0.561, 0.397 and 0.501 respectively. The pressure arm combines three changes. No single change has been isolated as the cause.

### Screening and decisions

At the 0.350 MPa monthly formation screen, 12 of 16 fresh profiles were feasible. Joint made no raw false-safe classifications but rejected every action on challenging 16, where four actions were feasible. Its global upper buffer was 0.18274 MPa from Tarbert 1. This rejected all 12 feasible profiles. All four previously examined Tarbert 5 profiles remained raw false safes. The earlier Upper Ness 1 raw errors were absent for Joint.

Every ordering required seven calls because each test map had either four feasible actions or none. Joint ranking lost 0.034 kg compared with the best feasible injection, versus 37.666 kg for fixed order. This difference arose almost entirely on challenging 16. At 0.349 MPa fixed order required seven calls versus eight for Joint ranking. The data do not establish a speed advantage.

Joint fault-pressure MAE was 0.00736 MPa versus 0.00961 for original. Joint predicted two of 48 simulated crossings late with no misses or false crossings. These are comparisons with four synthetic probes under 19 repeated stress settings. They do not measure earthquake prediction quality.

## Follow-up CPU experiment

The shared physical setup is described below. The new 360-day runs extend injection to nine 30-day stages followed by three shut-in stages. We generated 48 trajectories on 12 new maps. Four maps each are assigned to training, calibration and testing. The original 49 training and 24 diagnostic trajectories remain separate. All 12 new maps contain both feasible and infeasible options at the chosen screen. Synthetic barrier multipliers are exploratory. New Tarbert blocks use zero-based y starts 68 and 196 and have width 24. The fresh test includes no new Upper Ness map. The new layouts are unique coordinates, not a test of spatially buffered sites. The numerical outcomes below have been inspected, so further tuning will need another untouched evaluation.

For each map, the closed-volume scale is pore volume times total compressibility times 350,000 Pa. Divide by nine months and apply the pipeline ceiling. Profiles 0, 1 and 2 target 115%, 68% and 98.5% of that storage volume, respectively, at the same newly drawn sites. Profile 3 repeats the profile 2 request at the original inner pads. Both operators change locations together. Their planned split changes in three equal time blocks from 60/40 to 50/50 to 40/60.

| New test geology | Feasible out of four | Peak on new sites, profile 2 | Peak on known sites, profile 3 |
|---|---:|---:|---:|
| Challenging 19 | 3 | 0.347247 MPa | 0.346075 MPa |
| Challenging 22 | 1 | 0.351287 MPa | 0.351840 MPa |
| Intermediate 19 | 3 | 0.344791 MPa | 0.344811 MPa |
| Tarbert 6 | 1 | 0.350144 MPa | 0.351539 MPa |

Eight of sixteen test options pass. The high request exceeds the screen by only 22 to 107 Pa on these maps. Increasing the screen by 1,000 Pa changes the feasible count to 13 and makes this high request feasible everywhere. This sensitivity matters more than a claim that one policy is best. The well controller still uses its original limit in this replay. The sensitivity sweep changes only the formation-screen classification.

A heuristic using planned bulk buildup plus the larger initial well pressure drop required seven reference calls and achieved effectively optimal mass at 0.350 MPa. Lowest requested mass first required four calls and lost about 3,530 kg against an aggregate optimum of 19,414 kg. Fixed profile order used eight calls and lost the same mass. These are stored trajectory lookups. Only comparisons at matched decision quality demonstrate computational benefit.

## Pending GPU comparisons

Compare a joint baseline trained on 49 short trajectories, then four variants trained on 65 trajectories. The latter cross shared or separate decoder paths with absence or presence of an explicit localized pressure residual. The correction uses a rate divided by Peaceman well index and initial brine mobility, then enforces the global pressure mean. The approximation ignores changing local mobility. Compare global and two-neighbor one-sided margins using geology contrast and anisotropy. Four calibration maps cannot certify 90% coverage. Report rejected feasible options alongside false-safe choices. The two-neighbor experiment may have very poor tail coverage.

## Highest priority questions

1. Are differences of tens of Pa meaningful given spatial and temporal discretization and completion averaging? Which grid, time step and pressure datum comparisons should define an indeterminate band?
2. Should we screen monthly cell peaks, pressure away from the completion, substep maxima, bottom-hole buildup or several quantities together? Which field information is required to justify any absolute pressure threshold?
3. Would a mobility-dependent well index, connection-wise pressure prediction or a residual flux formulation be preferable to this learned local correction?
4. How should we sample additional projects, correlated SPE10 blocks and operating schedules to evaluate rare pressure errors and the value of solver ranking? Please specify a decision loss and evidence threshold before further optimization.

## Physical setup and original 240-day schedules

The project uses closed 480 × 240 × 48 ft blocks with 48 × 24 × 48 cells (x, y, z), anisotropic permeability in mD, pressure buildup relative to hydrostatic pressure, and constant-property immiscible gas and brine. The implementation omits dissolution, residual trapping and capillary pressure in this experiment. The grid repeats values of 24³ parents along x and z. Refinement does not create new geology. Synthetic random fields and SPE10 Model 2 subvolumes are distinct evidence sources.

Two operators inject for six 30-day stages followed by two 30-day shut-in stages. A is completed at 30–42 ft and B at 36–42 ft in local coordinates. Matched inner and outer layouts each use two assignments of full versus ramped requests. Full flow is 4 × 10⁻⁷ reservoir m³/s per well with a shared pipe limited to 1.5 times that rate. Ramp fractions are 0.5, 0.5, 0.75, 0.75, 1, 1. The controller limits well buildup to 0.35 MPa. The separate numerical screening criterion uses monthly maximum formation buildup at the same nominal value. These are inherited exploratory settings. The completion uses transverse averaging with a 120 × 60 ft horizontal support and 12 ft connection spacing. Storage and pressure conservation in this model cannot establish the correctness of a physical pressure limit.

## Questions for a reservoir simulation specialist

1. Which quantity and temporal resolution should define feasibility for this numerical study? Should we additionally record maximum substep pressure, well pressure, and pressure away from completed cells? What would be a defensible tolerance for near-limit comparisons?
2. Is the completion averaging support too large relative to this domain? Which support and grid refinement tests would isolate discretization effects from injectivity differences? Should the network condition on transmissibilities or connection indices instead of the current rate over horizontal permeability proxy?
3. Which plume errors affect placement or fault exposure? Please recommend saturation contours and physically interpretable alternatives such as mass outside a region, vertical migration, and distance to faults. Which quantities need independent simulator comparisons?
4. Are the shut-in behavior and immiscible approximations adequate for the specific 240-day comparison? Which additional physics could change the relative ranking of controls?

## Questions for a surrogate or uncertainty specialist

1. How should we allocate new solver runs between new geology, mixed inner/outer pad arrangements and near-limit controls? Which new cases would discriminate between learned and fixed ordering?
2. What sample size, spatial separation and conditional tests would support map-level uncertainty claims? Consider the common SPE10 parent and stress that some cohorts have very few independent blocks.
3. How should we penalize an unnecessary solver call versus a missed feasible alternative or a poor mass ranking? Please propose a stopping rule and decision metrics before testing on additional untouched maps.

Please mark recommendations as physical constraints, published evidence with citations, or exploratory sensitivity choices. No new field-calibrated values are assumed.
