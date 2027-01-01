# Parallel CPU experiments

Unzip the outer bundle on your computer. Import the notebooks individually in Kaggle. Upload CPU_suite_input.zip once as a private dataset. Attach that same dataset to each notebook. Extracted cpu_suite.npz also works. There is no need for the GPU output, raw SPE10 or another repository. CPU only. For C and D enable internet to install CVXOPT 1.3.3 if missing. The solver runs locally in each notebook.

| Notebook | Purpose | Output |
| --- | --- | --- |
| CO2_A | Monthly 3D screening, gauge failures and investment | A_results.zip |
| CO2_B | Rock connectivity, mass and pressure audit, archived independent comparison | B_results.zip |
| CO2_C | Randomized locations and schedules with paired and single-well counterfactuals | C_results.zip |
| CO2_D | Pressure-constrained brine extraction, timing, rates and closure | D_results.zip |

Completed A and B results are included under completed. C and D are independent. Each stops after a soft four-hour budget at a stage boundary. For continuation attach the last matching results ZIP or extracted folder in addition to the input. Use one prior run per notebook. Resume reuses monthly state. Inspect status.json, stages.csv and failures.csv. Solver failures need investigation before claiming full coverage. A completed case has eight stages for C or twelve for D. C uses 18 profiles. D uses 24. A partial run is descriptive only.

The simulator omits dissolution and residual trapping. Pressure is buildup relative to hydrostatic pressure. Faults are synthetic point probes with inherited illustrative stress parameters. Numerical crossings are not earthquake probabilities. Fault-side and distributed networks differ in both gauge count and location. The exposure screen does not operate the wells. The new producer assumes single-phase brine and stops a case at gas contact. No field claim, disposal economics, or validated production-well design.

## Rebuilding the input
From the earlier experiments workspace run build_cpu_input.py in a subdirectory. Its parent must contain action_data.npz, axes, trajectories and training_extra. The archived JutulDarcy and project fields are expected under p4c_external/jutul in the grandparent. The shared dataset is derived from these files. The Git repository contains the notebooks and builder only.
