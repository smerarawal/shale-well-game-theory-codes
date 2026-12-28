# Three-dimensional CO₂ geology and verification

Import CO2_3D_GEOLOGY_VERIFICATION_KAGGLE.ipynb in Kaggle. Attach the dataset
[smerarawal/spe10model2](https://www.kaggle.com/datasets/smerarawal/spe10model2)
with SPE10MODEL2_PERM.INC and SPE10MODEL2_PHI.INC together. Choose CPU, internet off.
Run All. The notebook embeds the six Python sources. No model weights, original
2D training set, credentials or Git clone are needed.

## Local execution

From sequential_game, with Python 3.12, NumPy, SciPy, pandas and Matplotlib installed:

    python co2_3d_study.py /path/to/spe10model2 /path/to/new_output
    python -m pytest -q test_co2_3d_study.py
    python build_3d_study_notebook.py

Rebuild the notebook after changing any embedded source. Run the last two commands
with pytest installed. The notebook also uses IPython. Reusing the output directory
resumes completed cases. For Kaggle, attach the previous extracted co2_3d_study
folder as a saved input in addition to SPE10. Avoid multiple copies. Keep settings
and sources identical. If a local run was interrupted, remove only the incomplete
case's CSV to force recomputation after checking its NPZ. A new experiment needs
a new folder. The 1.75-hour soft stop is polled between cases and excludes
packaging. A forced session termination can lose unexported Kaggle files.

## Design

This is an exploratory closed-box experiment. Dimensions are 480 × 240 × 48 ft
(x,y,z). Arrays use [z,y,x], depth positive downward. The parent is 24³ cells.
The synthetic fields use Gaussian-smoothed log-permeability, correlated porosity
and directional contrasts. Friendly, intermediate and challenging median-scale
horizontal permeabilities are 750, 120 and 12 mD before barriers. Vertical factors
are 0.45, 0.12 and 0.03. The last class has partial barriers. These are explicit
study assumptions. Labels do not impose a ranking of pressure outcomes.

Each SPE10 volume uses the original directional components in the repository's
60 × 220 × 85 interpretation with cell sizes 20 × 10 × 2 ft. Floors are 1e-6 mD
and 0.01 porosity. Tarbert and Upper Ness start at zero-based z=5 and 48,
respectively, x=18, and y=4,36,68 for the three replicates. Each window spans
24 cells per axis. These are disjoint subvolumes of one benchmark and may overlap
prior 2D slice data. They do not provide independent field validation.
Each permeability component is coarsened harmonically along flow then
arithmetically across parallel columns. Porosity is volume averaged.
This approximation can change connectivity. Geometry and source coordinates
are local to the block. See geology.json for seed and origin.

Two sources centred at (120,120,36) and (360,120,36) ft each deliver 4e-7 m³/s
at reservoir conditions for 180 days. Both stop for 60 days. Each stage spans
30 days. The planned mass is 1,347.84 kg per active stage and 8,087.04 kg total
at 650 kg/m³. The two sources share the same domain and do not model completion
or wellbore physics. Hydrostatic brine is initialised at zero gauge pressure at
the shallowest cell centre on each grid. Report buildup above that initial field,
not absolute pressure, bottom-hole pressure or the maximum inside a timestep.

## Paired comparisons

15 parent rocks × 8 modes × 8 stages = 120 runs and 960 stage records.

| Mode | Geometry | Maximum step (day) | Purpose |
|---|---|---:|---|
| coarse | 4³ | 1 | resolution sensitivity |
| medium | 8³ | 1 | shared reference |
| fine | 12³ | 1 | resolution sensitivity |
| half_dt | 8³ | 0.5 | temporal sensitivity |
| quarter_dt | 8³ | 0.25 | temporal sensitivity |
| fine_half_dt | 12³ | 0.5 | time sensitivity at finer resolution |
| fixed_fine | 12³ | 1 | preserve physical injection support |
| section | 8 × 8 x–z | 1 | collapse the medium field over y at full width |

The baseline distributes each well equally over its eight nearest cells.
Their physical volume shrinks with refinement. A second comparison uses a uniform
source box spanning a quarter of each domain length about each well. Integrating
that box over grid cells gives the same discrete rates as baseline on 4³ and 8³,
and different weights on 12³. Compare coarse, medium and fixed_fine for this
controlled test. Compare fixed_fine and fine to isolate the source effect.
The section uses arithmetic averages over y for porosity, Kx and Kz and
retains full width, total rate and x–z source centres. Differences reflect
both averaging and missing out-of-plane flow. They are not a universal 2D bias.

## Evidence and limits

- Reference checks include hydrostatic rest, one-cell-y parity, gravity versus
  zero gravity, and a one-step dissolved pulse translated in both directions.
- Independently diagonalise the anisotropic homogeneous single-phase pressure
  operator on a 5 × 7 × 9 grid using a discrete cosine transform. Compare its
  600-second closed solution to the solver and repeat with a sine transform
  for zero pressure at all exterior faces. The fixed-face case is confined to
  this reference, not the multiphase production solver. The analytical closed
  pressure mean is injected volume divided by pore volume and compressibility.
- Require relative cumulative mass error below 1e-7, mean pressure discrepancy
  below 1e-5 MPa, finite states and physical bounds at stage ends. Inspect the
  pressure, mobile saturation, dissolved mass and plume differences separately.
  A passing numerical status is not evidence of spatial convergence. Point
  maxima can be particularly grid sensitive. External multiphase simulator
  comparison, field calibration and site safety assessment remain outstanding.
- status.json records completion and failures. stage_metrics.csv holds absolute
  values. paired_deltas.csv subtracts the second mode from the first at equal
  stages on the same rock. history.png uses fine grids and min–max bands.
  The five representative section figures use replicate zero after injection.
  The 3D views show high-value cells with axis scaling for visibility.
  NPZs contain grid properties, source rates, stage buildup and mobile saturation,
  and the final state. Reuse rock files only with the appropriate source settings.
  Use this package for sensitivity studies, not surrogate training labels yet.


## Local baseline

The initial full Mac arm64 command-line run took 123.1 seconds through the
numerical checks (plotting and packaging extra). All 120 cases completed, giving
960 stage records. The maximum relative cumulative mass discrepancy was
6.75e-15 and maximum mean-pressure discrepancy was 2.02e-10 MPa. These are
finite-volume bookkeeping checks under the stated assumptions.

Maximum absolute stage-six peak-buildup differences over 15 matched parents:

| Comparison | MPa |
|---|---:|
| 2D section versus medium 3D | 0.088952 |
| coarse versus medium | 0.389316 |
| medium versus fine | 0.126654 |
| medium versus fixed_fine | 0.032742 |
| fine versus fixed_fine | 0.093912 |
| fine versus fine_half_dt | 0.000021 |

All 15 coarse-grid cases had zero mobile saturation at the end of injection,
whereas the 15 fine-grid peak mobile saturations ranged from 0.00433 to 0.08227.
On the fine grid alone, changing source support changed dissolved inventory
by up to 2,737.5 kg. Resolve the well representation and near-well dissolution
sensitivity before interpreting plume comparisons. These are selected synthetic
and benchmark volumes with a single shared schedule, not population estimates.
