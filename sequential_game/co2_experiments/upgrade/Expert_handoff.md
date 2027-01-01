# Review request for the 3D CO₂ surrogate

## Decision to review

Can we use this model to order proposals for a numerical solver, and what additional evidence would you require before a learned policy uses it? We have deferred reinforcement learning. The intended fallback checks every selected proposal with the numerical solver. We have no field safety claim.

## Physical setup

The project uses closed 480 × 240 × 48 ft blocks with 48 × 24 × 48 cells (x, y, z), anisotropic permeability in mD, pressure buildup relative to hydrostatic pressure, and constant-property immiscible gas and brine. The implementation omits dissolution, residual trapping and capillary pressure in this experiment. The grid repeats values of 24³ parents along x and z. Refinement does not create new geology. Synthetic random fields and SPE10 Model 2 subvolumes are distinct evidence sources.

Two operators inject for six 30-day stages followed by two 30-day shut-in stages. A is completed at 30–42 ft and B at 36–42 ft in local coordinates. Matched inner and outer layouts each use two assignments of full versus ramped requests. Full flow is 4 × 10⁻⁷ reservoir m³/s per well with a shared pipe limited to 1.5 times that rate. Ramp fractions are 0.5, 0.5, 0.75, 0.75, 1, 1. The controller limits well buildup to 0.35 MPa. The separate numerical screening criterion uses monthly maximum formation buildup at the same nominal value. These are inherited exploratory settings. The completion uses transverse averaging with a 120 × 60 ft horizontal support and 12 ft connection spacing. Storage and pressure conservation in this model cannot establish the correctness of a physical pressure limit.

## Evidence prompting this review

The previous Action ensemble used 33 training trajectories and 24 diagnostic trajectories on six previously examined maps. It averaged about 2.7% cumulative mass error and about 0.41 plume IoU at 1% gas saturation. It marked six over-limit profiles as acceptable (Tarbert 5 and Upper Ness 1). Two raw chosen actions exceeded the monthly formation screen. The surrogate ordering required 10 reference checks versus 9 for fixed order out of 24 possible. Both verified approaches found feasible profiles whenever present. Tiny pressure differences can change the classification. On challenging 11, two profiles exceeded the screen by approximately 17 and 35 Pa.

## New prospective comparison

The expanded fit uses 49 trajectories on 19 maps. Four maps (16 trajectories) set a maximum one-sided residual buffer. Another four maps (16 trajectories) are withheld from fitting and calibration. Six previous maps remain diagnostic. Three seeds per variant measure optimizer variability, not geology uncertainty. The test includes one Upper Ness block and no new Tarbert block. SPE10 blocks share a parent and should not be counted as independent field samples. The 90th-percentile loss and the four-map buffer do not certify 90% coverage.

The variants compare data volume, multiscale overlap, local rate and permeability features with per-well delivery and upper peak supervision, combined loss, dilation, and two-stage backpropagation. The model predicts eight monthly states recursively with a bounded, mass-normalized saturation output and storage-constrained pressure mean. The pressure feature is a learned proxy, not a Peaceman well equation. All hyperparameters are exploratory.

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
