# 3D surrogate ablations

Import CO2_3D_Upgrade.ipynb on a single T4. The only required dataset contains Upgrade_input.zip or its extracted upgrade_data.npz. The notebook needs no network access. A previous Upgrade_results.zip can be attached for restart with identical data and code. Save the output archive between sessions. Reuse is per completed seed. It does not recover unsaved Kaggle scratch storage.

## Rebuilding the labels

Use the project experiment workspace with trajectory_batch.py, rectangular_engine.py, input/ containing SPE10 Model 2, the previous parallel/cpu_suite.npz, and the matching vertical/vertical_240d_code solver sources. The CPU suite file is also in CPU_suite_input.zip. Run dry_run.py without arguments first to generate the solver variant with trapping disabled. Put dry_code then vertical/vertical_240d_code on PYTHONPATH. From that workspace, place these files in upgrade/ and run the following commands using the project Python environment.

```sh
python upgrade/generate.py 0
python upgrade/generate.py 1
python upgrade/generate.py 2
python upgrade/pack.py
```

The three workers can run concurrently. Each worker covers four maps and reuses matching saved trajectories. Generate in a fresh fields directory after any physical model changes. No private data or generated labels are in Git. The Kaggle notebook contains the model definitions and all evaluation code.

## Evaluation

Compare original to expanded for data volume, then expanded to plume and pressure. The pressure arm combines three changes so it cannot identify which one helps individually. Compare joint to dilated and rollout. The latter changes optimizer step frequency too. Compare decisions across the same four profiles within each geology. The test is too small for a safety claim. Diagnostic maps must not be pooled with fresh maps.

Read summary.csv, geology_screen.csv, unverified.csv, replay.csv and monitoring.csv. Use day.csv to inspect drift. The ensemble rows in predictions.csv have seed -1. Monitoring metrics describe pressure proxies. The learned model does not simulate earthquake occurrence. A saved solver trajectory counts as one replay call. The comparison does not measure speedup against a live simulator.
