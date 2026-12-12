# Solver-verified CO₂ rate decisions

Open `CO2_VERIFIED_DECISIONS_KAGGLE.ipynb` with one T4. Attach notebook outputs containing `co2_multiwell_v1` and the three full-unroll-six CCS-GNN baseline checkpoints from `hybrids-surrogate-run`. The notebook embeds its trainer and solver source. It runs without a GitHub clone.

At each stage:

1. Convert requested rates to dispatched rates under the scenario capacity.
2. Use the three-seed CCS-GNN ensemble to rank the nine joint actions.
3. Verify the three highest-ranked actions with the full simulator. Compare the solver's stage-end maximum grid-cell pressure against the scenario cap.
4. If none passes, run the solver on the remaining actions. Pick the highest solver score among feasible checked actions, with lower solver pressure and action ID as tie-breaks.
5. Advance from the selected action's solver state. If every action exceeds the cap, report the reason and stop the trajectory.

The notebook calls the solver only for the actions it checks. Outputs are `decision_summary.csv`, `decision_rollouts.csv`, and `decision_trace.jsonl`. The detailed trace includes surrogate peaks, requests, dispatched rates, solver results, and explicit fallback or stop reasons. Solver errors abort evaluation. The stage cap is an exploratory grid-pressure cutoff and the policy uses greedy one-stage scores.

`CO2_PRESSURE_REFINEMENT_KAGGLE.ipynb` is the separate retrospective pressure benchmark. It additionally needs the saved tail-collection ZIP or notebook output. It compares 4, 8 and 16 fixed-mobility pressure steps and extrapolation using unchanged archived action labels. Current control decisions use the full solver's pressure and score. Using the pressure refinement for screening or ranking would be a separate comparison. Use independent solver verification for deviations and continuation values in equilibrium studies.

The Python modules alongside the notebooks expose the decision rule and experiments for inspection. The notebook bundles their versions together with the matching trainer and solver. Local use of the modules requires the parent `sequential_game` directory on the Python import path.

## Multi-operator matched retest

Use CO2_MULTI_OPERATOR_WELL_GEOLOGY_RETEST_KAGGLE.ipynb on a T4 with the multiwell dataset and the baseline checkpoint output. It crosses 2/4/8 operators, one or two wells per operator up to eight wells, spread and clustered layouts, and matched geologies. Full-menu reference checks run from the same states as real Top-3 verification. The notebook reports solver calls, elapsed time, shortlist regret, pressure misses, and separate one-stage Nash agreement. The binary action menu keeps eight-operator enumeration to 256 profiles per state.

### Pressure tie-break and game verification

Run `CO2_PRESSURE_GAME_INTEGRATION_KAGGLE.ipynb` with `co2_multiwell_v1`, the three full-unroll-six baseline checkpoints, and one Kaggle GPU. The notebook embeds its code and needs no network and no training. The default run pairs up to 24 states from three pressure-enriched geologies, two layouts, and 4/8 operators.

The physics correction reorders equal-throughput actions in the first 12 neural candidates. Both Top 3 methods require multiphase verification. The full menu provides the feasible-score and one-stage pure Nash reference. The same solver-verified neural trajectory provides stage starts for both methods. Outputs include paired pressure headroom, regret, measured latency, and complete binary unilateral-deviation checks from proposed equilibria. The setup does not evaluate separate multi-stage policies.

From the analysis workspace, `weekly_figures.py PATH_TO_DOWNLOADS` rebuilds the vector figure pack using the saved research archives in Downloads and the consolidated game archives in `output`. It requires pandas and ReportLab.

### Wider physics candidate pools

`CO2_PRESSURE_POOL_SWEEP_KAGGLE.ipynb` repeats the 12 eight-operator states from the original integration run. It compares neural Top 3 with physics tie-break pools of 12, 32, 64 and 256, using one full-menu reference per state. It reports changes relative to the 12-candidate arm and writes `co2_pressure_pool_sweep.zip`. Use the same dataset and baseline checkpoint inputs.

### Final pressure policy validation

`CO2_FINAL_PRESSURE_VALIDATION_KAGGLE.ipynb` compares neural Top 3, the frozen pool-32 policy and the pool-256 audit over 24 paired eight-operator states on six pressure-enriched test geologies. The earlier pool sweep geologies and the prior targeted game and scaling exclusions are excluded. Attach the same two inputs as for the pool sweep. The notebook checks the dataset configuration and checkpoint hashes, records decision and coverage targets before evaluation, and writes `co2_final_pressure_validation.zip` with the verdict, per-geology and equilibrium summaries, paired outcomes and figure.

### Adaptive solver engagement audit

`CO2_ADAPTIVE_SOLVER_TRIGGERS_KAGGLE.ipynb` calibrates a solver-call rule on validation geologies and evaluates it once on held-out test geologies. It needs the same `co2_multiwell_v1` dataset and the complete three-seed `co2_multiwell_full_unroll6_baseline` output used above. It embeds the matching decision, pressure calibration, action-menu and retest source; no GitHub clone or training run is required.

The policy is surrogate-first. If calibrated bounds show an action is feasible and no unchecked action can improve its payoff, it selects that action with zero solver calls. Otherwise, it checks the action with the greatest possible payoff, then checks another only if that action could still change feasibility or improve the incumbent. The normal first-pass budget is 15% of the menu (at least two checks); after that it escalates only remaining decision-relevant candidates. If an optional hard total budget is reached, the result is marked uncertified and must not be acted on. An unfamiliar geology or weak calibration disables interval-based pruning, but does not automatically force a full-menu pass. The score upper bound is planned injection mass because the current feasible payoff is mass and above-cap pressure only subtracts damage. Objective differences up to 1e-7 kg and pressure differences up to 1 Pa count as ties.

The notebook fits one-sided, geology-level conformal residual multipliers from 10 validation geologies per cohort, then requests up to 10 separate test geologies per cohort across 2/4/8 operators, one/two wells per operator where the eight-well limit permits, two layouts, and two stages. The actual held-out count is reduced consistently across cohorts if exclusions leave fewer eligible geologies in any cohort. A complete validation phase is reused only when its dataset/checkpoint hashes and solver scenario match the current run; otherwise it is recomputed. At each tested state the full solver evaluates the menu for an oracle; the adaptive call count and time are replayed from those same measured solver calls. It checks validation/test geology disjointness and emits calibration margins, interval coverage by cohort, trigger counts, state results, action menus, a held-out verdict and a ZIP bundle.

The predefined guarded-use gate requires at least 90% fully covered test geologies overall and within each cohort, zero actions incorrectly certified infeasible, zero missed superior feasible actions, at least 99% near-optimal and certified states, at least 30% adaptive solver-call reduction, and no hard-budget exhaustion. A failed gate keeps the policy in evaluation while calibration or the validity domain is improved. This is a finite-menu, two-stage test of the current in-house solver and dataset; empirical coverage does not certify a real reservoir or longer-horizon safety.

The latest Kaggle log measured 94 minutes for validation calibration. At the current five-cohort, nine-geology held-out scale, budget roughly 3–4 hours for the test phase and 4.5–5.5 hours for a clean run. The runtime is an estimate and varies with solver steps and Kaggle hardware. A same-session rerun reuses matching calibration files and skips Phase 1. The reproducible notebook builder is `build_adaptive_solver_notebook.mjs`; unit checks are in `test_adaptive_policy.py`.
