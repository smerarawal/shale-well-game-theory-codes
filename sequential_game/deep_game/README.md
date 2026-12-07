# CO₂ game-first experiments

Run CO2_DEEP_GAME_EXPERIMENTS_KAGGLE.ipynb on CPU with the saved original 259-case results ZIP (or the raw all_case_results.json) and the Kaggle co2_multiwell_v1 output. No GitHub checkout or checkpoint input is required in Kaggle. Configure cohorts, geologies, and solve budget in the first cell. These experiments fix well locations.

- The archive analysis enumerates every initial action profile, applies deterministic cyclic and simultaneous updates with inertia, and computes exact basin sizes. It also contrasts ordinary Nash, joint cap feasible Nash, and the coordinator maximum over the robust feasible set.
- The dynamic analysis uses the full CO₂ solver to score every physical transition, checks exact selected continuations in the three-stage game, and tests restricted deviations in six-stage feedback policies. The six-stage menu has two rates per player. The coordinator is a two-stage horizon benchmark. The 5 MPa cap and damage coefficients are exploratory scenario values.
- A marginal pressure charge compares harm at the joint action with harm when the given operator requests no injection. The charge changes private payoffs and is tracked as a transfer. The base resource-cost ledger is preserved.
- The notebook writes a policy summary and detailed results per geology and dispatch rule. Independent game and placement experiments can build on this package in later steps.

For local module imports, add the parent sequential_game directory and this directory to Python's import path. The notebook embeds the exact source copies it uses.

## Pressure-binding fixed-site comparison

CO2_PRESSURE_BINDING_GAME_KAGGLE.ipynb reads the saved tail-collection archive for two fixed stress layouts and the corresponding rock maps. It runs exact three-stage two-operator equilibria with and without marginal pressure transfers, and the capped centralized welfare optimum. It writes scenario settings, the stage-one menu, exact deviation audits and a compact policy table. It requires only the tail collection archive, on CPU. The rates, pressure threshold, and charges are exploratory; the coordinator's deviation audit permits changes that can breach the cap.

## Paired placement and control

CO2_PAIRED_WELL_PLACEMENT_KAGGLE.ipynb is a CPU run using only the tail collection ZIP or its completed notebook output. It compares four site and rate menus on the same two pressure-binding geologies and writes solver profiles, capped welfare and mass, cap-feasible Nash outcomes, and the placement/control interaction. RUN_TWO_STAGE optionally checks whether the stage-one selected placement keeps its advantage over two stages with optimized rates.
