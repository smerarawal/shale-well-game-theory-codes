"""Build a standalone CPU notebook for the Phase 3 run."""
import json
from pathlib import Path
from co2_3d_study import SOURCE

root = Path(__file__).resolve().parent
cells = []


def add(src, kind="code"):
    cell = dict(cell_type=kind,metadata={},source=src.strip().splitlines(True))
    if kind=="code":
        cell.update(outputs=[],execution_count=None)
    cells.append(cell)


add("""# CO₂ completion and dissolution study

Attach **smerarawal/spe10model2**. CPU, no Internet or model weights. Run All. Optional resume input is one extracted phase3_final folder from this exact notebook. Three realisations per cohort give 525 eight-stage cases. The synthetic BHP limit and mobile-mass dissolution law are experimental assumptions.""","markdown")
add("""import os, subprocess, sys, shutil, json
from pathlib import Path
import pandas as pd
from IPython.display import display, Image, FileLink
base = Path(os.environ.get("CO2_STUDY_WORK","/kaggle/working"))
inputs = Path(os.environ.get("CO2_STUDY_INPUT","/kaggle/input"))
code = base/"phase3_code"
out = base/"phase3_final"
code.mkdir(exist_ok=True,parents=True)
choices = {p.parent for p in inputs.rglob("*") if p.name.lower()=="spe10model2_perm.inc"
           and any(q.name.lower()=="spe10model2_phi.inc" for q in p.parent.iterdir())}
if len(choices)!=1:
    raise ValueError(f"Attach a single extracted SPE10MODEL2_PERM.INC and SPE10MODEL2_PHI.INC pair. Found {choices}")
spe = choices.pop()
prior = [f.parent for f in inputs.rglob("manifest.json") if f.parent.name==out.name]
if len(prior)>1:
    raise ValueError("Choose one prior saved output")
if prior and not out.exists():
    shutil.copytree(prior[0],out)
print("SPE10",spe,"Output",out)""")
files = (*SOURCE, "co2_xyz_wells.py", "run_co2_phase3.py", "report_co2_phase3.py")
add("sources = "+json.dumps({f:(root/f).read_text() for f in files},indent=2)+
    "\nfor name, text in sources.items():\n    (code/name).write_text(text)")
add("""env = dict(os.environ, MPLBACKEND="Agg", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
cmd = [sys.executable, "-u", str(code/"run_co2_phase3.py"), str(spe), str(out), "--workers", "2"]
with subprocess.Popen(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env) as proc:
    for line in proc.stdout:
        print(line.rstrip(), flush=True)
if proc.returncode:
    raise RuntimeError("Check failed case before resuming")
subprocess.run([sys.executable, str(code/"report_co2_phase3.py"),str(out)],env=env,check=True)
archive = shutil.make_archive(str(base/"co2_phase3_results"),"zip",base,out.name)
print(archive)
display(FileLink(os.path.relpath(archive)))""")
add("""## Reading the comparisons

Each refinement row compares the same rocks at two grid pairs. The smaller and larger counts compare absolute differences across those pairs. A decreasing difference is a sensitivity diagnostic, not proof of convergence. The top charts use the end of injection. The pressure band spans observed minima and maxima. The vertical line marks shut-in. The second chart compares individual cell connections with a finite footprint on the same frozen rock. Shading shows min to max. The pressure cap applies at the well midpoint, not at every grid cell.""","markdown")
add("""print(json.loads((out/"complete.json").read_text()))
s = pd.read_csv(out/"refinement.csv")
display(s[(s.stage==6)&s.field.isin(["peak_MPa","dissolved_kg","peak_mobile"])])
display(pd.read_csv(out/"operator_A.csv"))
display(Image(filename=str(out/"phase3.png"),width=1100))
display(Image(filename=str(out/"completion_refinement.png"),width=1100))""")
nb = dict(nbformat=4,nbformat_minor=4,cells=cells,metadata={
    "kernelspec":dict(name="python3",language="python",display_name="Python 3")})
(root/"CO2_PHASE3_WELLS_KAGGLE.ipynb").write_text(json.dumps(nb,indent=1)+"\n")
