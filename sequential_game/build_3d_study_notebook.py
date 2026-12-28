"""Build the offline Kaggle notebook. Run from any directory."""
from pathlib import Path
import json
from co2_3d_study import SOURCE

root = Path(__file__).resolve().parent
cells = []


def cell(text, kind="code"):
    data = dict(cell_type=kind, metadata={}, source=text.strip().splitlines(True))
    if kind == "code":
        data.update(execution_count=None, outputs=[])
    cells.append(data)


cell("""# 3D geology and numerical verification

Attach **smerarawal/spe10model2**. Use CPU and Run All. No internet, weights or previous 2D data required. An optional earlier output folder containing manifest.json can be attached for resume (extract the ZIP first). Keep the same code and settings.

Three realisations per cohort, six 30-day injection stages and two shut-in stages. Data and figures are written to co2_3d_study_results.zip. These are model checks. They do not establish field safety or agreement with an external multiphase simulator.""", "markdown")

cell("""from pathlib import Path
import os, sys, json, shutil, subprocess
from IPython.display import display, Image, FileLink
import pandas as pd

INPUT = Path(os.environ.get("CO2_STUDY_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("CO2_STUDY_WORK", "/kaggle/working"))
WORK.mkdir(parents=True, exist_ok=True)
OUT = WORK / "co2_3d_study"
CODE = WORK / "co2_3d_sources"
CODE.mkdir(exist_ok=True)
REPS = 3
HOURS = 1.75
dirs = {p.parent for p in INPUT.rglob("*") if p.name.lower() == "spe10model2_perm.inc"
        and any(f.name.lower() == "spe10model2_phi.inc" for f in p.parent.iterdir())}
if len(dirs) != 1:
    raise ValueError(f"Attach one extracted SPE10MODEL2_PERM.INC + SPE10MODEL2_PHI.INC pair. Found {dirs}")
spe = dirs.pop()
print("Source", spe, "planned runs", REPS*40)
prior = [p.parent for p in INPUT.rglob("manifest.json") if p.parent.name == OUT.name]
if len(prior)>1:
    raise ValueError("Attach at most one prior co2_3d_study output.")
if prior and not OUT.exists():
    shutil.copytree(prior[0],OUT)
    print("Restored", prior[0])
""")
cell("# Embedded project sources, no git clone needed\nsources = " +
     json.dumps({p: (root/p).read_text() for p in SOURCE}, indent=2) +
     "\nfor name, body in sources.items():\n    (CODE/name).write_text(body)")

cell("""env = dict(os.environ, MPLBACKEND="Agg", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
cmd = [sys.executable, "-u", str(CODE/"co2_3d_study.py"), str(spe), str(OUT),
       "--reps", str(REPS), "--hours", str(HOURS)]
with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env) as proc:
    for line in proc.stdout:
        print(line.rstrip(), flush=True)
if proc.returncode:
    raise RuntimeError("Study stopped. Check output above before resuming.")
archive = shutil.make_archive(str(WORK/"co2_3d_study_results"), "zip", WORK, OUT.name)
print(archive)
display(FileLink(os.path.relpath(archive)))
status = json.loads((OUT/"status.json").read_text())
print(status)
if not status["complete"] or not status["numerical_checks_pass"]:
    print("Incomplete or failed numerical checks. Inspect status and reference checks before interpreting results.")
""")

cell("""## Interpreting the results

Each signed difference compares two runs on the same parent rock and stage. The summary shows absolute differences. The section is a full-width y-average. Peaks are sampled at stage ends above initial hydrostatic pressure. The history band spans realised minima to maxima. The dotted line marks shut-in. Compare the fine and fixed_fine runs to isolate source size. Small conservation errors alone cannot establish spatial convergence.""", "markdown")
cell("""display(pd.DataFrame(json.loads((OUT/"reference_checks.json").read_text())))
if status["completed"]:
    m = pd.read_csv(OUT/"stage_metrics.csv")
    display(m[m.stage.isin([6,8]) & (m["mode"]=="fine")].groupby(["cohort","stage"]).agg(
        cases=("rep","size"), peak_MPa=("peak_MPa","mean"), mobile=("peak_mobile","mean"),
        mass_error=("relative_mass_error","max"), storage_error_MPa=("storage_error_MPa","max")))
    if (OUT/"paired_deltas.csv").exists():
        d = pd.read_csv(OUT/"paired_deltas.csv")
        fields = ["peak_MPa","peak_mobile","plume_pv_fraction","dissolved_kg"]
        d[fields] = d[fields].abs()
        display(d[d.stage==6].groupby("comparison")[fields].agg(["mean","max"]))
    for path in [OUT/"history.png", *sorted(OUT.glob("*_sections.png"))]:
        if path.exists():
            display(Image(filename=str(path), width=1050))
""")
nb = dict(nbformat=4, nbformat_minor=4, cells=cells, metadata={
    "kernelspec": dict(name="python3", display_name="Python 3", language="python")})
(root/"CO2_3D_GEOLOGY_VERIFICATION_KAGGLE.ipynb").write_text(json.dumps(nb, indent=1)+"\n")

