# CO2 well placement: inputs to make the study defensible

This document distinguishes values already present in the prototype from facts that need project data or expert review. The JSON beside this guide is a fill-in case file. Blank or `null` fields are intentionally unresolved. Do not treat prototype defaults as field recommendations.

## Current prototype scope

The placement runner uses 2D x-z geology fields, a single shared-pipeline mass capacity, a one-stage game, and solver-evaluated candidate profiles. It currently assigns two fixed candidate cells per operator and an “out” action. Each selected site injects at one configured full rate. Its pressure state starts at zero, so solver pressure values are pressure change relative to that zero datum, not a site’s absolute formation pressure. The default 5 MPa cap, 50 ft spacing, rate, pressure-damage coefficient, and cohort sampling are exploratory code choices, not approved engineering assumptions.

There is no site-specific map, mineral/lease boundary, pipeline network, surface-access model, calibrated economic model, monitoring likelihood, or verified closure simulator in this runner. The model can expose these inputs and compare explicit scenarios; it cannot supply their real values.

## Inputs and evidence needed

| Input | Needed evidence | What it changes |
|---|---|---|
| Geology maps and weights | Map source/version, coordinate reference, units, permeability/porosity provenance, and a documented probability or scenario-weight rationale | Which geology outcomes dominate the reported expected value. If weights are not defensible, report each cohort separately and an unweighted scenario average, not a probability claim. |
| Candidate locations | Grid-to-map transform; site coordinates; rights/lease status; access and exclusion zones; orientation; allowed operator/site ownership | The feasible action set. Synthetic grid cells cannot establish legal or practical availability. |
| Spacing, count, access | Rule source, measured spacing convention (wellhead or subsurface), total/per-operator well limits, road/pad constraints | Which joint placements are feasible. |
| Rates and shared capacity | Per-well and total rate limits; source supply; pipeline capacity; tie-in and allocation rules; source for each limit | Delivered rates and strategic competition. The model’s proportional dispatch is one scenario rule, not a universal pipeline policy. |
| Costs and lifecycle | Currency/year; drilling, tie-in, operating, monitoring, transport, commissioning, closure, plugging, and liability costs; discount rate | Private operator payoffs and social welfare. Current prototype has a drilling-cost hook and pipeline tariffs, but no calibrated cost schedule or complete lifecycle ledger. |
| Pressure constraint | Applicable limit and authority; absolute pressure or pressure buildup; datum; monitoring/control point; whether the requirement is instantaneous, time-averaged, or stage-end | Feasibility and pressure damage. The existing solver starts `p_pa` at zero and reports stage-end values; this is buildup-like. An absolute limit requires a documented initial pressure datum. |
| Monitoring and learning | Sensor locations/types; schedule; noise distribution; missingness/failure; cost; which parties see readings; likelihood model and calibration data | Whether beliefs can update and whether monitoring has value. Without an observation likelihood, the study must not claim Bayesian learning or value of information. |
| Surrogate training/evaluation | Solver-labelled randomized site menus and trajectories; split by whole geology and by location; frozen test IDs; model/checkpoint hashes | Whether surrogate performance generalizes to new geology and new sites rather than familiar maps or fixed candidate cells. |
| Operation and closure | Injection horizon, shut-in/monitoring duration, post-injection pressure/plume criteria, closure costs, abandonment rules | Long-term placement value and liability. The current placement runner is not a through-closure study. |

## Study design once the case file is populated

1. Freeze the map, coordinate convention, feasible site list, legal/spacing constraints, operating limits, and scenario weights before optimization.
2. Generate candidate menus with a recorded random seed from legally feasible locations. Save every menu and its site IDs. Split training/validation/test by whole geology and hold out entire site IDs or spatial blocks for the location generalization test.
3. Evaluate placement profiles with the full solver on randomized training menus. Fit/tune any surrogate only on training/validation. Report test results once on held-out geologies and held-out locations.
4. Report outcomes by geology cohort and by location split. Aggregate into an expected value only where a documented weight vector exists. Include sensitivity over plausible weights and operational/economic ranges.
5. Do not call the placement exercise a multi-stage Markov placement/control game until commissioning, persistent wells, rates by stage, shut-in, monitoring, and closure are simulated over the full horizon.

## What can be concluded before project inputs arrive

The existing prototype is useful for code-path and assumption sensitivity experiments. It can show how a chosen menu, shared-capacity rule, and chosen pressure penalty affect equilibria in the simplified model. It cannot identify the real best site, establish a regulatory-safe pressure cap, estimate project economics, or support a probabilistic ranking without the missing data above.
