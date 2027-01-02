# 3D surrogate follow-up

Use CO2_3D_Frontier.ipynb and Frontier_input.zip on one T4. See the opening notebook cell for experimental design, restart behavior and output interpretation. No network access required. Expert_handoff.md distinguishes completed observations from planned training.

For CPU reproduction put the frontier directory in the existing immiscible experiment workspace. See the previous upgrade README for the dry solver setup. Keep the original upgrade/upgrade_data.npz and raw SPE10 inputs. With the same Python environment and PYTHONPATH, run python frontier/generate.py for worker arguments 0 through 5. Each writes complete trajectories atomically. Use a fresh fields directory if changing the setup. Run python frontier/pack.py after all workers finish. Rebuilt arrays may have a different byte digest across software versions. Audit new data independently before updating the notebook digest. The original bundle checks its exact input at startup.

The published code excludes generated fields and model weights. To recreate CPU baseline CSVs, run check_reports.py from this directory with the notebook beside it and frontier_data.npz extracted here, then run summarize.py. The exact-label check validates the analysis implementation. Only policies independent of predictions are included in baselines.csv.
