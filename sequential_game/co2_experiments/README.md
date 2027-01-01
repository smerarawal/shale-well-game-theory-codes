# CO₂ numerical and monitoring experiments

These are research scripts for the Phase 4C follow-up. They run in an isolated scratch workspace. Never use untrusted replacement notebooks or scripts because the replay executes the bundled Python sources. Keep checkpoints separate between revisions. The main solver defaults remain unchanged.

Use Python 3.12 with the project's numerical dependencies including NumPy, SciPy, pandas, matplotlib, IPython and a sparse Cholesky backend if available. PyTorch is required for the optional reconstruction test. Run the following from this directory in the activated environment. Supply the directory containing the two extracted SPE10 Model 2 INC files. Omit --spe for seismic-only experiments.

```sh
python prepare.py /path/to/new_workspace --spe /path/to/spe10model2
cd /path/to/new_workspace/runs/experiment
export MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/vertical/vertical_240d_code"
```

## Monitoring

Run feedback.py then pace.py, manage.py, invest.py and information.py as separate Python processes. Run sequentially or use separate output directories as supplied. The network fit from feedback.py is needed by the last three. The older alarm_off.py, margin.py and fresh.py studies disable dissolution only and must run sequentially in that order.

The later runs explicitly disable dissolution and residual trapping. The exploratory bottom-centre sink removes brine from the pressure balance with no gas extraction. Each day checks storage balance and gas breakthrough. This idealized prescribed sink has no well capacity, disposal or minimum pressure constraint. See Birkholzer et al., https://www.sciencedirect.com/science/article/pii/S1750583612000023 for the conceptual basis of targeted pressure management. Withdrawal fractions, stress cases, costs, alarm settings and trigger rules are exploratory. Each crossing is a simulated threshold event. Stress cases reuse the same hydraulic histories.

## Grid comparisons

Run grid_off.py with the initial PYTHONPATH for the dissolution-only comparator. Then run the following to test zero transfer and zero residual trapping. Each numeric argument runs one of three disjoint workers.

```sh
python dry_run.py
export PYTHONPATH="$PWD/dry_code:$PYTHONPATH"
for i in 0 1 2; do python dry_run.py "$i" || exit 1; done
for i in 0 1 2; do python axes.py "$i" || exit 1; done
python dry_audit.py
python compare_followup.py
python gpu_build.py
```

The audit requires the feedback and pace outputs. The follow-up needs all three additional monitoring runs. gpu_build.py produces the paired input and notebook and smoke-tests a single training batch on CPU. Upload Plume_GPU_input.zip to the accompanying CO2_Plume_GPU.ipynb. The model redistributes saturation inside each simulated coarse cell. It cannot predict total injected mass or replace a reservoir solver.

Axes x and y respectively mean 48×24×48 and 24×48×48 in x,y,z order. Half means a half-day maximum step on 48³. Reference runs are daily 48³, not field truth. Report both empty masks separately. The 1% saturation cutoff and 0.90 overlap criterion are inherited experimental diagnostics.

The initial geology and sensitivity scripts are archival. Use the regular solver path for those. atlas.py expects the verification and 3d_full output directories in runs relative to the invocation directory. maps.py and viewer.py use its pilot NPZ files. controlled_checked.py expects the older co2_12ft_plume_results.zip in input. upper_sensitivity.py and report.py use the corresponding locally generated files.

After all runs, use python validate.py to confirm the expected 20 grid profiles, repeated steady controls and matched stress groups. A missing overlap means that neither field exceeded the mask cutoff. Use the raw stage values rather than treating missing cases as perfect matches.

## Monitoring game

In investment.csv, A, B and AB specify who buys the shared alert. The default sink is half of current injected reservoir volume. Suffix 100 means full replacement during triggered withdrawal. In break_even.csv, each operator pays their own monitoring cost and half of system damage and pumping costs. The maximum individual fee is damage_coefficient times the assumed cost per crossing minus volume_coefficient times pumping cost per cubic metre. This equally weights the exploratory scenarios. It is not a field probability or dollar estimate.

In information.csv, the deadline projection extrapolates predicted buildup linearly and keeps the sink on after the first trigger. The friction-only group conditions the stress set on the correct friction coefficient. The known group gives the controller the correct synthetic stress parameters. A zero-crossing outcome in this screen is not a safety certificate.

Run pilot_build.py after axes.py and gpu_build.py to generate Pilot_GPU_input.zip for CO2_3D_Pilot_GPU.ipynb. Its geology-only predictor uses one fixed request schedule with three whole-rock folds. The older plume notebook instead needs coarse simulated fields. Neither evaluates unseen controls.

## 3D model comparison and additional trajectories

Use CO2_3D_Architecture_T4.ipynb with only Pilot_GPU_input.zip from pilot_build.py. The new trajectories are intentionally excluded from model selection. The comparison reuses the pilot folds. Six learned variants × three folds × three initializations give 54 fits. Group by rock before interpreting uncertainty. A seed ensemble is a diagnostic and is not a calibrated safety gate.

With dry_code and the simulation code on PYTHONPATH as above, run the following in the prepared working directory. Each worker owns two parent geologies. Run the three worker commands in parallel if memory allows. Use a fresh directory if any settings or solver code change.

    python trajectory_batch.py 0
    python trajectory_batch.py 1
    python trajectory_batch.py 2
    python trajectory_batch.py audit

CPU_trajectories.zip contains six rock volumes, 24 trajectories, and a manifest of the 192 monthly records. The layout and schedule are crossed in four profiles. Layouts use the existing inner and outer pad coordinates, A vertical and B short. The two requested schedules swap full and ramp across operators. Preserve groups by parent in any future split. These are additional volumes relative to the nine-case pilot, not independent field observations. Keep profile 0 for a matched pilot comparison. A predictor for all profiles must receive well coordinates and requested controls, without using realized injection as a future input. Fields are indexed z, y, x, with pressures in MPa above hydrostatic. All limits and objectives remain exploratory.

## Action-conditioned surrogate and verification replay

Use the same scratch environment as trajectory_batch.py. The fixed pilot_fields.npz comes from pilot_build.py. Keep all six transfer parents in trajectories, entirely separate from training_extra. Retain the preset geometry, solver and schedule settings. The commands below start with the three disjoint CPU jobs, which may also run in parallel.

    for worker in 0 1 2; do python expand_batch.py "$worker" || exit 1; done
    python expand_batch.py audit
    python action_data.py

Attach Action_input.zip alone to CO2_3D_Action_Replay.ipynb. The fixed joint architecture is refitted on the nine original pilot rocks. All 24 transfer profiles are withheld from fitting. The rollout adds six synthetic training volumes with four profiles each. The inner-only training ablation removes outer locations. The blind ablation sees aggregate requested volume and stage but no well positions or operator allocation. This is an exploratory comparison because training data and capacities differ. Use the blind versus action comparison to isolate action inputs. Training settings and loss weights are exploratory. There is no independent certification set.

The network predicts the accepted fraction of planned post-pipeline volume. It allocates predicted cumulative mass with a bounded spatial distribution, predicts a plume mask, and uses the closed-system pressure-storage identity. This conserves predicted mass, which may differ from reference mass. Recurrence feeds back detached predictions. Masks use the original 1% cutoff. Gas volume, rock fields and pressure use z,y,x indexing.

The 0.35 MPa formation screen is inherited from phase4b_analysis.py. It checks monthly maximum buildup, not absolute pressure, continuous-time extrema or field safety. In each replay, residual margins use the other five transfer parents. These overlapping sets give descriptive results only. A verification means looking up one entire saved profile. No live solver is called on Kaggle. Costs exclude labels and calibration. Compare against fixed-order verification as well as exhaustive lookup. Unseen-layout profiles always go to verification under the margin policy. Rankings stop at the first verified feasible proposal and can lose injected mass. Report missed feasible cases and regret alongside calls.

To inspect the historical joint ensemble, run python pilot_screen_replay.py /path/to/Architecture_results.zip --save in the same directory as pilot_fields.npz. The prior-stage replay uses overlapping cross-validation fits and is strictly diagnostic.
