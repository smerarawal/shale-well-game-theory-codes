"""Create a clean experiment workspace outside the repository without copying inputs."""
from pathlib import Path
import argparse
import shutil

def prepare(root, spe=None):
    source = Path(__file__).resolve().parent
    project = source.parent
    root = Path(root).expanduser().resolve()
    if root.is_relative_to(project.parent) or root.exists():
        raise ValueError("Choose a new directory outside the repo to avoid stale checkpoints")
    if spe:
        spe = Path(spe).expanduser().resolve()
        for fn in ("SPE10MODEL2_PHI.INC", "SPE10MODEL2_PERM.INC"):
            if not (spe / fn).is_file():
                raise FileNotFoundError(spe / fn)
    work = root / "runs" / "experiment"
    code = work / "vertical" / "vertical_240d_code"
    code.mkdir(parents=True)
    for folder in (project, source):
        for p in folder.glob("*.py"):
            if p.stem.startswith(("phase4", "co2_xyz", "plume_", "run_co2_xyz")) or p.stem in {
                "co2_3d_study", "co2_xz_solver", "spe10_geologies"
            }:
                shutil.copy2(p, code / p.name)
    shutil.copy2(source / "README.md", work)
    for p in source.glob("*.py"):
        if p.name != "prepare.py":
            shutil.copy2(p, work / p.name)
    shutil.copy2(project / "CO2_JOINT_ALARM_FEEDBACK_KAGGLE.ipynb", root)
    (work / "input").mkdir()
    if spe:
        for fn in ("SPE10MODEL2_PHI.INC", "SPE10MODEL2_PERM.INC"):
            (work / "input" / fn).symlink_to(spe / fn)
    return work

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--spe")
    args = parser.parse_args()
    print(prepare(args.output, args.spe))
