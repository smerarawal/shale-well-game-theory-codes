"""Find the three full-unroll CCS-GNN checkpoints in trusted Kaggle inputs."""

from contextlib import contextmanager
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


BASE_FOLDER = "co2_multiwell_full_unroll6_baseline"
ARCHIVE_STEMS = ("co2_full_unroll6_baseline", BASE_FOLDER)
FILENAMES = tuple(f"co2_ccs_gnn_s{i}.pt" for i in range(3))


def groups_in_archive(path):
    groups = {}
    with ZipFile(path) as archive:
        for entry in archive.infolist():
            parts = PurePosixPath(entry.filename)
            if not entry.is_dir() and parts.name in FILENAMES:
                groups.setdefault(parts.parent, {}).setdefault(parts.name, []).append(entry.filename)
    return [
        (path, tuple(group[name][0] for name in FILENAMES))
        for group in groups.values()
        if all(len(group.get(name, ())) == 1 for name in FILENAMES)
    ]


def locate_baseline(root, override=""):
    root = Path(root)
    if override:
        path = Path(override)
        folders = [path] if path.is_dir() else []
        archives = [path] if path.is_file() and path.suffix.lower() == ".zip" else []
    else:
        folders = sorted({p.parent for p in root.rglob(FILENAMES[0])})
        archives = sorted(
            p for p in root.rglob("*.zip")
            if any(p.stem == stem or p.stem.startswith(stem + " (") for stem in ARCHIVE_STEMS)
        )
    complete = [p for p in folders if all((p / name).is_file() for name in FILENAMES)]
    exact = [p for p in complete if p.name == BASE_FOLDER]
    preferred = [p for p in exact if "hybrids-surrogate-run" in p.parts]
    candidates = [(p, None) for p in (preferred or exact)]
    if not candidates:
        candidates = [group for path in archives for group in groups_in_archive(path)]
    if not candidates:
        candidates = [(p, None) for p in complete]
    if len(candidates) == 1:
        return candidates[0]
    if candidates:
        raise ValueError(f"Multiple complete baseline sources. Set BASELINE_OVERRIDE. Found {candidates}")
    mounts = sorted(str(p.relative_to(root)) for p in root.glob("*/*/*") if p.is_dir())
    raise FileNotFoundError(
        f"Attach the saved hybrids-surrogate-run version containing {BASE_FOLDER}, "
        f"or upload co2_full_unroll6_baseline.zip as a Kaggle input. "
        f"Visible input mounts: {mounts[:20]}. Loose seed-0 folders: {folders[:20]}. "
        f"Recognized archives: {archives[:20]}. Override: {override or '(none)'}."
    )


@contextmanager
def open_checkpoint(source, seed):
    path, entries = source
    if entries is None:
        file = path / FILENAMES[seed]
        with file.open("rb") as stream:
            yield str(file), stream
    else:
        entry = entries[seed]
        with ZipFile(path) as archive, BytesIO(archive.read(entry)) as stream:
            yield f"{path}!/{entry}", stream
