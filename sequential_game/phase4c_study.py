"""Phase 4C refinement, diagnostic reruns and exhaustive game inputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

from phase4_engine import ACTIONS, COHORTS, cached, prepare, simulate
from phase4b_replay import accelerated, geology, recommendations, record, regrid

DIFFUSIVITY = 1e-9  # Effective pore-water diffusivity in m²/s, illustrative.
FAILURES = {("tarbert", 0): ("inner-short-ramp", "inner-vertical-full"),
            ("upper_ness", 2): ("inner-vertical-full", "inner-short-ramp")}


def case_path(out, cohort, rep, n, width, dt, diffusion, pair):
    return out / (f"{cohort}-{rep}-{n}-{width:g}-{dt:g}-{diffusion:g}-"
                  f"{ACTIONS.index(pair[0])}-{ACTIONS.index(pair[1])}.json")


def run_group(task):
    out, cohort, rep, n, width, dt, diffusion, pairs, save, rock = task
    with accelerated():
        for pair in pairs:
            path = case_path(out, cohort, rep, n, width, dt, diffusion, pair)
            fields = path.with_suffix(".npz")
            save_fields = pair in save
            def compute():
                snapshots = {}
                def snapshot(stage, state, pressure):
                    if stage in (1, 3, 6, 8):
                        for k in ("sg_mobile", "sg_trapped", "c_dissolved_kg_m3"):
                            snapshots[f"{stage}_{k}"] = state[k].copy()
                        snapshots[f"{stage}_pressure_mpa"] = pressure.copy()
                rows = simulate(rock, pair, width=width, dt=dt, diffusivity=diffusion,
                                snapshot=snapshot if save_fields else None)
                if save_fields:
                    temp = fields.with_suffix(".tmp.npz")
                    np.savez_compressed(temp, **snapshots)
                    temp.replace(fields)
                return dict(cohort=cohort, rep=rep, n=n, width=width, dt=dt,
                            diffusion=diffusion, A=pair[0], B=pair[1], **record(rows))
            if save_fields and path.exists() and not fields.exists():
                raise ValueError(f"Missing required field checkpoint {fields}")
            cached(path, compute)
    return len(pairs)


def run(data, prior, out, workers):
    started = monotonic()
    prior = prior / "games.csv"
    picks = recommendations(pd.read_csv(prior))
    spe = prepare(data, out, __file__, dict(games=hashlib.sha256(prior.read_bytes()).hexdigest(),
                                           diffusion=DIFFUSIVITY))
    tasks = []
    # Put the spatial reference and diagnostic jobs first.
    for cohort, rep in sorted(picks):
        key = cohort, rep
        parent = geology(cohort, rep, spe)[0]
        for n in (12, 16, 24):
            rock = regrid(parent, n)
            selected = sorted(picks[key])
            for i, a in enumerate(ACTIONS):
                pairs = [p for p in selected if p[0] == a]
                if pairs:
                    tasks.append((out, cohort, rep, n, 1., 1., DIFFUSIVITY, pairs, pairs, rock))
            if key in FAILURES:
                for width, dt, diffusion in product((.5, 1.), (.5, 1.), (0., DIFFUSIVITY)):
                    if (width, dt, diffusion) == (1., 1., DIFFUSIVITY):
                        continue
                    pairs = [FAILURES[key]]
                    tasks.append((out, cohort, rep, n, width, dt, diffusion, pairs, pairs, rock))
    for cohort, rep in sorted(picks):
        parent = geology(cohort, rep, spe)[0]
        for n in (12, 16):
            rock = regrid(parent, n)
            for a in ACTIONS:
                pairs = [(a, b) for b in ACTIONS if (a, b) not in picks[cohort, rep]]
                tasks.append((out, cohort, rep, n, 1., 1., DIFFUSIVITY, pairs, [], rock))
    total = sum(len(task[-3]) for task in tasks)
    print("Profiles planned", total, flush=True)
    count = 0
    with ProcessPoolExecutor(workers) as pool:
        for i, done in enumerate(pool.map(run_group, tasks), 1):
            count += done
            if i % 10 == 0 or count == total:
                print(f"{count}/{total} profiles in {monotonic()-started:.1f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("data", "prior", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--workers", type=int, default=5)
    run(**vars(parser.parse_args()))
