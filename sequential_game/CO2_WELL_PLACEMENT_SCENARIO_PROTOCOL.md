# CO₂ well-placement scenario study protocol

## Purpose and claim boundary

This is a **synthetic planning benchmark**, not a field siting recommendation. It is designed to replace hidden pilot defaults with a frozen, auditable scenario ledger. Synthetic “rights,” access, pipeline, and cost values are scenario rules only; they do not imply actual ownership, permits, infrastructure, or project economics. Keep well-control optimization out of this phase: each placement arm uses the same fixed injection rule so the site effect is identifiable.

The current physics engine is a 2D vertical x–z, closed-boundary research solver. It starts with pressure change at zero, reports stage-end pressure fields, and is not calibrated to a specific reservoir. Results should be described as solver-based scenario comparisons on the named geology inputs. Do not call a buildup threshold an absolute pressure limit or a stage-end check an instantaneous safety certification.

## Study question

Across held-out geologies and randomized candidate-site layouts, how do feasible placement, spatial restrictions, well count, spacing, commissioning delay, shared-pipeline rules, and lifecycle-cost scenarios change stored mass, pressure exposure, operator incentives, and the gap between decentralized and coordinated placement?

## Frozen design

1. **Geologies:** use all five existing cohorts (friendly, intermediate, challenging, Tarbert, Upper Ness), report every cohort separately, and show the pooled unweighted mean only as a balanced benchmark. It is not a probability-weighted estimate. Preserve whole geology IDs in one split. Add an explicitly labeled stress-weight sensitivity only after the per-cohort table; never call invented weights geological probabilities.
2. **Candidate sites:** generate candidate coordinates from a seeded spatial design on the existing x–z grids. Apply declared synthetic exclusion/access masks, split the grid into operator planning units, and save every mask, coordinate, seed, and feasibility reason. These masks stand in for ownership/access constraints in this benchmark; they are not legal maps.
3. **Placement arms:** compare a fixed reference layout with randomized feasible alternatives and an optimizer-selected placement. Keep the injection schedule fixed in all arms. A separate follow-up can optimize controls after the placement effect is measured.
4. **Constraints:** use scenario levels for minimum spacing, maximum wells per operator and total, and commissioning lead time. Record both requested and feasible placements. Candidate coordinates use physical dx/dz distances, not cell count alone.
5. **Pipeline:** evaluate a small, predeclared set of capacity fractions and allocation rules (proportional, fixed-equal, CEA, CEL). Log requested, allocated, and actually injected mass by operator. Treat these as abstract shared-pipeline rules, not as a hydraulic pipeline model.
6. **Economics:** report physical outcomes separately from economics. Since there is no calibrated currency basis, use normalized scenario units and sweep drilling, tie-in/access, operating, transport, and closure cost multipliers. Do not report dollar NPV. Include discounting only as a labeled scenario setting. A closure liability can be charged as a scenario terminal cost; it does not simulate post-injection physics.
7. **Pressure:** report maximum stage-end pressure buildup, distance to the declared scenario threshold, threshold exceedance count by stage/geology, and the operator well locations producing each peak. Mark that within-stage maxima and absolute pressure are unavailable until the solver/datum are extended and independently checked.
8. **Monitoring:** excluded from placement choices in this phase. No observation likelihood, sensor-noise model, Bayesian update, or value-of-information result is claimed.
9. **Surrogate:** generate solver-labeled trajectories across randomized sites only as a data-collection artifact. Any surrogate evaluation must split by both complete geology IDs and held-out spatial site blocks; no random row split. Keep this separate from the exact-solver placement result.

## Required metrics

### Physical and operational

- total and per-operator injected/accepted mass (kg), pipeline utilization, curtailment, and mass-balance residual;
- stage-end pressure buildup maximum (MPa), cap margin (MPa), exceedance indicator/count, and pressure by stage;
- placement feasibility rate and rejection reasons (rights/access mask, spacing, well-count, boundary exclusion);
- well-to-well physical distance, access-cost index, and commissioning delay;
- plume/mobile/trapped/dissolved inventory only where the solver exposes a validated bookkeeping field. Do not infer leakage or permanent containment from this closed-boundary model.

### Economic and strategic

- per-operator normalized net payoff with a full ledger: storage credit, drilling/tie-in, operating, access, transport, pressure-damage, and closure-cost components;
- total resource welfare excluding transfers, plus any transfer ledger separately;
- pure Nash equilibria, cap-feasible equilibria under the stated stage-end rule, equilibrium count, best/worst equilibrium welfare, and coordinated feasible optimum;
- welfare regret of each equilibrium versus the coordinated optimum; price of anarchy only where denominator/sign conventions are valid;
- across-geology distribution: median, interquartile range, 5th/95th percentiles, and worst-case values. Report geology as the statistical unit, not action profiles.

### Uncertainty and comparisons

- paired differences by geology and randomized site replicate, with confidence intervals over geology IDs;
- sensitivity tables for the synthetic scenario parameters; no single “winner” if rankings reverse across plausible settings;
- split manifests and hashes for data/config/code, candidate menus, masks, and results;
- runtime, exact solver calls, profile count, resumable case status, and any incomplete strata.

## Scenario table to freeze before the full run

Use a compact fractional-factorial design rather than the full Cartesian product. The benchmark's starting levels are **illustrative synthetic settings** and must remain visibly labeled that way in the notebook and figures:

| Factor | Low | Central | High | Meaning |
|---|---:|---:|---:|---|
| Synthetic access exclusion | 15% | 25% | 40% | Fraction of otherwise eligible cells masked from use; a scenario mask, not a lease map. |
| Minimum wellhead spacing | 1× | 2× | 4× | Multiplier of the dataset's horizontal cell width; the 2D model still uses a point completion. |
| Wells per operator | 1 | 1 | 2 | Maximum installed injectors; candidate menus must keep profile counts manageable. |
| Commissioning delay | 0 | 1 | 2 stages | Delay before a newly placed well begins the fixed-rate schedule. |
| Shared pipeline capacity | 50% | 75% | 100% | Fraction of all operators' simultaneous full-rate requests; source/pipeline abstraction only. |
| Pressure-buildup scenario threshold | 1 MPa | 3 MPa | 5 MPa | A sensitivity threshold in the model's zero-datum buildup metric; not a regulatory or absolute-pressure limit. |
| Drilling + tie-in cost | 0 | 0.25 | 1.0 | Multiple of one well's nominal one-stage storage-credit unit. |
| Operating cost | 0 | 0.10 | 0.25 | Multiple of one well's nominal one-stage storage-credit unit per active stage. |
| Closure liability | 0 | 0.25 | 1.0 | Multiple of one well's drilling-cost unit, charged at the terminal stage only. No post-closure flow physics is implied. |

Keep the solver-configured injection rate fixed across placement arms and disclose its source. Because the current historical rate is a dataset setting, not a verified field rate, include a rate-scale sensitivity (0.5×, 1×, 2× of that base) only after checking numerical stability and the solver's injection envelope. The pressure threshold sweep tests sensitivity, not safety compliance. Use seeded common random candidate menus for every paired comparison and keep `N_SCENARIOS` small enough for the runtime budget; record the exact fractional-factorial rows in the manifest.

Do not silently reuse the historical 5 MPa cap, `1e-7 m³/s` rate, zero drilling cost, or one-cell spacing as real-world defaults.

## Run sequence

1. Input audit and solver smoke run on one geology; verify units, finite fields, spacing conversion, per-stage mass, and mass balance.
2. Screening sweep on a small, fixed list of whole geology IDs and randomized candidate menus; inspect runtime and verify all metrics.
3. Freeze scenario levels, random seeds, geologies, and site-block holdouts.
4. Full placement-only matched run across all five cohorts, checkpointing each geology × layout × scenario case.
5. Summarize by geology/cohort and scenario. Package CSVs, JSON manifests, figures, run status, and exact source hashes.
6. Only then design the separate rate-control experiment.

## Figures

Produce (1) example geology plus legal/access scenario masks and candidate sites; (2) feasible-site and rejected-site counts by scenario; (3) paired storage-versus-pressure placement frontiers; (4) pressure-margin distributions by geology cohort; (5) operator payoff and welfare-regret distributions; (6) scenario sensitivity/tornado plot for normalized payoff and pressure; and (7) a completeness/runtime dashboard. Every figure must state that site masks, weights, costs, and operational restrictions are synthetic scenarios.

## What must not be claimed

- real rights, lease availability, road access, pipeline routing, regulatory compliance, or a best real-world well site;
- expected project value under a geological prior when only balanced or stress weights were used;
- absolute pressure or during-stage compliance from a zero-datum, stage-end-only pressure measure;
- closure safety, leakage, or long-term containment from a closed-boundary model with terminal cost only;
- Bayesian monitoring value without a calibrated observation and missing-data model;
- surrogate generalization to new locations without complete held-out spatial blocks and geologies.
