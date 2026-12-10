# CO2 3D pilot: Kaggle run instructions

This is a first experimental solver port. Run the synthetic pilot first. Do not
use its output as a field forecast or as surrogate labels until the solver has
been checked against a reservoir-physics review and the invariant plan in
`CO2_3D_ROADMAP.md`.

## 1. Get the code into Kaggle

After this branch is pushed, a Kaggle notebook with internet enabled can run:

```python
from pathlib import Path
import subprocess, sys

REPO = Path('/kaggle/working/shale-well-game-theory-codes-3d')
if not REPO.exists():
    subprocess.run([
        'git', 'clone', '--depth', '1', '--branch', 'codex/co2-3d-both-runs',
        'https://github.com/smerarawal/shale-well-game-theory-codes.git', str(REPO)
    ], check=True)
CODE = REPO / 'sequential_game'
sys.path.insert(0, str(CODE))
print('3D driver:', CODE / 'run_co2_xyz_pilot.py')
```

If Kaggle cannot reach GitHub, download the repository branch ZIP on a machine
with access, add that ZIP as a Kaggle input, and set `CODE` to the extracted
`sequential_game` folder. The driver and `co2_xyz_solver.py` must be in the
same folder.

## 2. Run the synthetic 3D pilots

This runs homogeneous, layered, and channelized synthetic blocks, each with
two injectors and six 30-day stages on a modest 12 x 16 x 16 grid:

```python
import subprocess

subprocess.run([
    sys.executable, str(CODE / 'run_co2_xyz_pilot.py'),
    '--mode', 'synthetic',
    '--output-dir', '/kaggle/working/co2_3d_synthetic_pilot',
    '--shape', '12', '16', '16',
    '--stages', '6', '--days-per-stage', '30',
    '--seed', '241001',
], check=True)
```

The default total runtime depends on the Kaggle CPU and grid; start with this
small block before increasing the dimensions. The solver uses SciPy sparse
linear algebra when SciPy is available. This is a numerical smoke run, not
proof of physical correctness.

## 2a. Run the comprehensive numerical verification and figures

This is the recommended next run after pulling the latest branch. It runs
hydrostatic stability, one-cell-y parity against the existing x-z solver,
buoyant-rise and zero-gravity controls, a one-day/half-day timestep sensitivity
comparison, and six-stage rollouts in homogeneous, layered, and channelized
synthetic blocks. It writes check tables and figures into one folder.

```python
from IPython.display import FileLink, display
import shutil

subprocess.run([
    sys.executable, str(CODE / 'run_co2_xyz_verification.py'),
    '--output-dir', '/kaggle/working/co2_3d_verification',
    '--shape', '12', '16', '16',
    '--stages', '6', '--days-per-stage', '30',
    '--seed', '241001',
], check=True)

zip_path = shutil.make_archive(
    '/kaggle/working/co2_3d_verification_results',
    'zip', root_dir='/kaggle/working/co2_3d_verification'
)
display(FileLink(zip_path))
```

Read `verification_summary.json` first, then inspect `verification_checks.csv`,
`stage_metrics.csv`, `synthetic_stage_metrics.png`,
`synthetic_final_xz_slices.png`, and `buoyancy_centroid.png`. The one-cell-y
comparison checks the 3D solver against the 2D x-z solver under matching
assumptions. Timestep sensitivity is reported as a number, not judged by a
universal threshold. Passing these small checks is not field validation.

## 3. Prepare a real 3D geology NPZ

Attach a static-model export that contains four numeric arrays with the same
three-dimensional `[z,y,x]` shape:

- `kx_mD`, `ky_mD`, `kz_mD`: directional permeability in mD;
- `phi`: porosity as a fraction between zero and one;
- optional scalar `dx_ft`, `dy_ft`, `dz_ft`: cell dimensions in feet.
- optional `p_init_pa`: finite initial pressure field in Pa with the same
  `[z,y,x]` shape. Without it, the runner initializes a hydrostatic brine
  profile with zero gauge pressure at the shallow top-cell datum.
- optional `wells_zyx_rate_m3_s`: numeric `(n_wells,4)` array with zero-based
  `(z,y,x,rate_m3_s)` entries. This supports per-geology well layouts.

The file must be a genuine 3D geological model. Do not extrude the current 2D
x-z dataset. Record the source model, units, grid orientation, active-cell
handling, and any upscaling used to produce this NPZ. The current driver expects
a regular Cartesian grid and does not handle corner-point geometry, inactive
cells, faults, transmissibility multipliers, or completion/well-index data.

## 3a. Organize true 3D inputs for all five cohorts

Put one or more independent 3D realizations under each cohort folder. A single
file per folder is enough to check that the pipeline runs; it is not enough to
estimate a cohort distribution.

```text
/kaggle/input/co2-3d-cohorts/
  friendly/realization_001.npz
  intermediate/realization_001.npz
  challenging/realization_001.npz
  tarbert/realization_001.npz
  upper_ness/realization_001.npz
```

## 3b. Run the five-cohort 3D sweep

```python
subprocess.run([
    sys.executable, str(CODE / 'run_co2_xyz_cohort_sweep.py'),
    '--input-root', '/kaggle/input/co2-3d-cohorts',
    '--output-dir', '/kaggle/working/co2_3d_all_cohorts',
    '--stages', '6', '--days-per-stage', '30',
], check=True)

zip_path = shutil.make_archive(
    '/kaggle/working/co2_3d_all_cohorts_results',
    'zip', root_dir='/kaggle/working/co2_3d_all_cohorts'
)
display(FileLink(zip_path))
```

The driver requires at least one genuine 3D NPZ in each of Friendly,
Intermediate, Challenging, Tarbert, and Upper Ness. Wells can be stored per NPZ
or supplied identically with repeated `--well z,y,x,rate_m3_s` options. For a
cohort comparison, keep the operating schedule comparable and record any
grid/upscaling differences.

## 4. Run both synthetic and real cases

Replace the input mount and well coordinates with the actual NPZ path and
injector cells. Each `--well` is `z,y,x,rate_m3_s`, with reservoir volumetric
rate; repeat it for every injector. Coordinates are zero-based.

```python
REAL_NPZ = Path('/kaggle/input/your-3d-model/reservoir3d.npz')
assert REAL_NPZ.is_file(), REAL_NPZ

subprocess.run([
    sys.executable, str(CODE / 'run_co2_xyz_pilot.py'),
    '--mode', 'both',
    '--input', str(REAL_NPZ),
    '--well', '6,5,5,4e-7',
    '--well', '6,10,10,4e-7',
    '--output-dir', '/kaggle/working/co2_3d_both_pilot',
    '--shape', '12', '16', '16',
    '--stages', '6', '--days-per-stage', '30',
], check=True)
```

`--shape` only affects the synthetic cases in `both` mode; the real model shape
comes from the arrays. If NPZ grid spacing is absent, pass `--dx-ft`, `--dy-ft`,
and `--dz-ft` with the actual spacings. Choose rates and well cells from the
real study design; the sample values above are placeholders, not calibrated
operating recommendations.

## 5. Results and interpretation

Each case writes `stage_metrics.csv`, `final_state.npz`,
`final_state_slices.png`, and `run_manifest.json`. The CSV reports stage-end
pressure maximum, mobile/trapped saturation, plume fraction, injected CO2, and
mass-balance residual. Synthetic pressure starts in hydrostatic equilibrium;
`max_overpressure_MPa` reports pressure above that initial field. The zero
shallow datum is gauge pressure, not calibrated absolute reservoir pressure.
A stage-end maximum does not bound within-stage pressure peaks. The run
manifest deliberately marks outputs as experimental and records limitations.

After a successful run, zip the output directory before the Kaggle session
ends. Keep synthetic and real outputs separate. The required next checks are
listed in `CO2_3D_ROADMAP.md`; passing a run without a crash is not a solver
validation.
