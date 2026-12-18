# CO₂ placement-only synthetic scenario audit

## Kaggle run

Open `CO2_WELL_PLACEMENT_SCENARIO_AUDIT_KAGGLE.ipynb`, attach the existing five-cohort CO₂ geology dataset, enable Internet for the Git clone, and use CPU. No surrogate checkpoint or GPU is required. The notebook expects `dataset_config.json` plus `test/{friendly,intermediate,challenging,tarbert,upper_ness}.npz`; the known `co2_multiwell_v1` input is a likely match if it contains those files. If Kaggle finds more than one matching input, set `DATA_DIR_OVERRIDE` in the setup cell to the intended dataset path.

The six-hour profile samples four whole held-out geologies per cohort, one seeded randomized site layout per geology, six balanced scenario rows, and six 30-day stages: up to 120 geology × layout × scenario cases. A five-hour case-boundary solver budget leaves about an hour for Kaggle startup, plots, and ZIP packaging. This is a screening run, not enough by itself for rare-event guarantees. Each completed case appends to CSV outputs and `completed_cases.jsonl`; to resume after a kernel stop, attach the previous output as a Kaggle dataset and set `RESUME_FROM` to its mounted result folder.

## Synthetic choices and metrics

The scenario matrix varies access-exclusion fraction, horizontal spacing, per-operator well limit, commissioning delay, shared capacity/dispatch, pressure-buildup threshold, rate scale, normalized drilling/access/operating/transport/closure cost, and pressure-damage weight. The fixed rate within each scenario is applied identically across all placements, so this is placement-only; no rate-control strategy is optimized.

The run records randomized site coordinates and accessibility scores, legal profile counts, pressure and accepted-mass trajectories per stage, pipeline use, mass-balance residuals, normalized payoff components, ordinary and stage-end-threshold-feasible Nash counts, coordinator optimum, and coordinator-minus-best-Nash welfare gap. The notebook makes pressure–mass, cohort-regret, and scenario-sensitivity figures.

## Claims and limits

- Cohort results are reported separately. The pooled unweighted mean is only a balanced benchmark, not a geological probability estimate.
- “Operator blocks,” access scores, cost multipliers, and thresholds are generated scenario variables, not actual land rights, access, commercial costs, or regulatory limits.
- Pressure is zero-datum buildup and only stage-end maxima are available. This is not absolute-pressure or during-stage compliance.
- Closure is represented as a terminal normalized cost; post-injection pressure, plume evolution, leakage, monitoring, and liability evolution are not simulated.
- A well is a point source in a 2D x–z grid; orientation, trajectory, multilayer completion, and real site infrastructure are absent.
- No Bayesian learning or value-of-information result is produced. The randomized solver outcomes can inform a later surrogate dataset, but this run does not train or certify a placement surrogate.
- The closure and economic metrics are normalized scenario units. Do not translate them into currency or project NPV.

See `CO2_WELL_PLACEMENT_SCENARIO_PROTOCOL.md` for the research question, metric definitions, and claim rules.
