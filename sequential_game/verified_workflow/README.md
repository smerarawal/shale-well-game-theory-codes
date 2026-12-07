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
