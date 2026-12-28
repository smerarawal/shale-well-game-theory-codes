"""Build the offline two-worker Kaggle workflow from the checked-out sources."""
import json
from pathlib import Path

from phase4_engine import SOURCE

root = Path(__file__).resolve().parent
cells = []


def add(text, kind="code"):
    cell = dict(cell_type=kind,metadata={},source=text.strip().splitlines(True))
    if kind=="code":
        cell.update(outputs=[],execution_count=None)
    cells.append(cell)


add("""# 3D placement and injection games

Attach only **smerarawal/spe10model2** with the two extracted INC files. CPU, no internet or model weights. Run All. Optional resume input is an extracted phase4_output folder from this version. Full mode runs 6,760 placement profiles and 105 separate numerical cases. QUICK runs only the first rock per cohort for the base game and the same 105 numerical cases. Keep QUICK unchanged when resuming.""","markdown")
add("""import json, os, shutil, subprocess, sys
from pathlib import Path
import pandas as pd
from IPython.display import display, Image, FileLink

QUICK = False
inputs = Path(os.environ.get("CO2_STUDY_INPUT","/kaggle/input"))
work = Path(os.environ.get("CO2_STUDY_WORK","/kaggle/working"))
code = work/"phase4_code"
code.mkdir(exist_ok=True,parents=True)
out = work/"phase4_output"
roots = {p.parent for p in inputs.rglob("*") if p.name.lower()=="spe10model2_perm.inc"
         and any(f.name.lower()=="spe10model2_phi.inc" for f in p.parent.iterdir())}
if len(roots)!=1:
    raise ValueError(f"Expected one SPE10MODEL2_PERM.INC and SPE10MODEL2_PHI.INC pair. Found {roots}")
spe = roots.pop()
prior = [p for p in inputs.rglob("phase4_output") if p.is_dir()]
if len(prior)>1:
    raise ValueError("Attach at most one saved phase4_output directory")
if prior and not out.exists():
    shutil.copytree(prior[0],out)
out.mkdir(exist_ok=True)
print("Data",spe,"output",out,"Quick mode",QUICK)""")

names = (*SOURCE,"co2_xyz_wells.py","phase4_engine.py","phase4_games.py","phase4_refinement.py",
         "phase4_analysis.py","phase4_report.py")
add("sources = "+json.dumps({f:(root/f).read_text() for f in names},indent=2)+
    "\nfor name, text in sources.items():\n    (code/name).write_text(text)")
add("""env = dict(os.environ, MPLBACKEND="Agg", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
def run(name,*args):
    cmd = [sys.executable,"-u",str(code/name),*map(str,args)]
    with subprocess.Popen(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env) as proc:
        for line in proc.stdout:
            print(line.rstrip(),flush=True)
    if proc.returncode:
        raise RuntimeError(f"{name} stopped. Save the phase4_output folder to resume.")
run("phase4_refinement.py",spe,out/"p4physics","--workers",2)
run("phase4_games.py",spe,out/"p4games","--workers",2,*(["--quick"] if QUICK else []))
run("phase4_report.py",out)
archive = shutil.make_archive(str(work/"co2_phase4_results"),"zip",work,out.name)
print(archive)
display(FileLink(os.path.relpath(archive)))""")
add("""## Interpreting the comparisons

Each operator picks one fixed pad, completion and six-stage schedule, or stays out. The solver enforces a 0.35 MPa midpoint well buildup limit. The separate screen uses a 0.35 MPa stage-end grid threshold. Payoffs are synthetic. A feasible Nash equilibrium permits only deviations that satisfy the shared constraints. Missing equilibrium gaps mean no pure equilibrium was found. Numerical sensitivity uses one separate mixed layout per cohort. Compare the footprint and dissolution assumptions before interpreting plume results.""","markdown")
add("""print(json.loads((out/"summary.json").read_text()))
g = pd.read_csv(out/"p4games/games.csv")
display(g[(g.scenario=="base") & (g.economics=="central")].groupby("rule").agg(
    maps=("rep","size"), has_equilibrium=("best_nash","count"), total_equilibria=("nash","sum"),
    above_screen=("over_screen","sum"), planner_stable=("planner_stable","sum"), mean_gap=("best_gap","mean")))
display(pd.read_csv(out/"p4games/uncertainty.csv"))
display(pd.read_csv(out/"p4physics/sensitivity.csv"))
for path in [out/"p4games/placement.png",out/"p4physics/refinement.png"]:
    display(Image(filename=str(path),width=1050))""")
nb = dict(nbformat=4,nbformat_minor=4,cells=cells,metadata={
    "kernelspec":dict(name="python3",language="python",display_name="Python 3")})
(root/"CO2_PHASE4_PLACEMENT_CONTROL_KAGGLE.ipynb").write_text(json.dumps(nb,indent=1)+"\n")
