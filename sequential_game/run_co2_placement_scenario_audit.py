"""Scenario-based placement-only audit for the 2D CO2 reservoir game.

All ownership/access/cost/pressure-threshold values are synthetic scenario
inputs. This script is a research benchmark, not a field siting tool.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np

try:
    from .co2_pipeline_game import PipelineConfig, CO2PayoffConfig
    from .co2_well_placement_game import (
        CO2WellPlacementGame, OperatorDecision, PlacementRules,
        WellPlacement, WellRate,
    )
    from .run_co2_multiplayer_placement import load_geologies, make_game, jsonable, sha256
except ImportError:
    from co2_pipeline_game import PipelineConfig, CO2PayoffConfig
    from co2_well_placement_game import (
        CO2WellPlacementGame, OperatorDecision, PlacementRules,
        WellPlacement, WellRate,
    )
    from run_co2_multiplayer_placement import load_geologies, make_game, jsonable, sha256


LEVELS = {
    "access_exclusion_fraction": [0.15, 0.25, 0.40],
    "spacing_dx_multiple": [1.0, 2.0, 4.0],
    "max_wells_per_operator": [1, 1, 2],
    "commissioning_lead_stages": [0, 1, 2],
    "pipeline_capacity_fraction": [0.50, 0.75, 1.00],
    "dispatch_rule": ["proportional", "fixed_equal", "cea", "cel"],
    "pressure_buildup_threshold_mpa": [1.0, 3.0, 5.0],
    "rate_scale": [0.5, 1.0, 2.0],
    "drilling_cost_units": [0.0, 0.25, 1.0],
    "access_cost_units": [0.0, 0.10, 0.50],
    "operating_cost_units_per_active_stage": [0.0, 0.10, 0.25],
    "transport_cost_units_per_well_stage": [0.0, 0.10, 0.30],
    "closure_cost_fraction_of_drilling": [0.0, 0.25, 1.0],
    "pressure_damage_units": [0.0, 0.1, 0.5],
}


def scenario_table(count: int, seed: int) -> list[dict]:
    """Balanced marginal levels; these rows are scenarios, not probabilities."""
    rng = np.random.default_rng(seed)
    rows = [dict(scenario_id=f"S{i:02d}") for i in range(count)]
    for name, levels in LEVELS.items():
        values = np.resize(np.asarray(levels, dtype=object), count)
        rng.shuffle(values)
        for row, value in zip(rows, values):
            row[name] = value.item() if hasattr(value, "item") else value
    rows[0] = {**rows[0], "scenario_id": "S00_CENTRAL"}
    for k, levels in LEVELS.items():
        rows[0][k] = ("proportional" if k == "dispatch_rule" else
                      levels[min(1, len(levels)-1)])
    return rows


def candidate_layout(geo: dict, seed: int, n_sites: int = 3):
    """Seeded synthetic operator blocks and site-access scores on one completion row."""
    nz, nx = geo["phi"].shape
    if nx < 10:
        raise ValueError("scenario benchmark expects at least 10 x cells")
    z = max(1, min(nz-2, int(round((nz-1) * 0.75))))
    split = nx // 2
    blocks = (list(range(1, max(2, split-1))), list(range(min(nx-2, split+1), nx-1)))
    rng = np.random.default_rng(seed)
    menus = []
    for op, xs in enumerate(blocks):
        valid = [x for x in xs if geo["kx_mD"][z, x] > 0 and geo["phi"][z, x] > 0]
        if len(valid) < 2:
            valid = xs
        count = min(n_sites, len(valid))
        chosen = sorted(rng.choice(valid, size=count, replace=False).astype(int).tolist())
        # Synthetic accessibility score: a higher value means less simulated access friction.
        access_score = {x: float(rng.random()) for x in chosen}
        access_cost = {x: float(rng.uniform(0.0, 1.0)) for x in chosen}
        menus.append({"cells": [(z, x) for x in chosen],
                      "score": access_score, "cost": access_cost,
                      "synthetic_operator_block": op})
    return menus


def operator_actions(menu: list[tuple[int, int]], max_wells: int) -> list[tuple[tuple[int, int], ...]]:
    choices = [()]
    for n in range(1, min(max_wells, len(menu)) + 1):
        choices.extend(itertools.combinations(menu, n))
    return choices


def pair_spacing_ok(sites, min_spacing_ft, dx_ft, dz_ft):
    all_cells = [c for op_sites in sites for c in op_sites]
    if len(set(all_cells)) != len(all_cells):
        return False
    for a, b in itertools.combinations(all_cells, 2):
        if math.hypot((a[0]-b[0])*dz_ft, (a[1]-b[1])*dx_ft) + 1e-9 < min_spacing_ft:
            return False
    return True


def simulate_profile(geo, menus, chosen, scenario, base_rate, stage_days, solver_parameters,
                     stages=6, discount=0.97):
    n_ops = 2
    q = base_rate * float(scenario["rate_scale"])
    full_stage_mass = q * stage_days * 86400.0 * 650.0
    cap = n_ops * full_stage_mass * float(scenario["pipeline_capacity_fraction"])
    spacing_ft = float(scenario["spacing_dx_multiple"]) * geo["dx_ft"]
    env, _ = make_game(
        geo, n_ops, stage_days=stage_days, full_rate=q,
        capacity_fraction=float(scenario["pipeline_capacity_fraction"]),
        dispatch_rule=str(scenario["dispatch_rule"]), pressure_damage=0.0,
        pressure_cap_pa=float(scenario["pressure_buildup_threshold_mpa"])*1e6,
        solver_parameters=solver_parameters, min_spacing_ft=0.0,
    )
    env.config = __import__("dataclasses").replace(
        env.config, horizon=stages, discount_factor=discount,
        pipeline=PipelineConfig(capacity_kg_per_stage=cap, source_supply_kg_per_stage=cap,
                                dispatch_rule=str(scenario["dispatch_rule"])),
        payoff=CO2PayoffConfig(storage_value_per_kg=1.0,
                               pressure_cap_pa=float(scenario["pressure_buildup_threshold_mpa"])*1e6),
    )
    site_sets = tuple(frozenset(x["cells"]) for x in menus)
    env.placement_rules = PlacementRules(
        candidate_cells_by_operator=site_sets, min_spacing_ft=spacing_ft,
        max_wells_per_operator=int(scenario["max_wells_per_operator"]),
        max_new_wells_per_operator_per_stage=int(scenario["max_wells_per_operator"]),
        max_rate_m3_s_per_well=q,
        drilling_lead_stages=int(scenario["commissioning_lead_stages"]),
    )
    action_lists = [operator_actions(m["cells"], int(scenario["max_wells_per_operator"])) for m in menus]
    payoffs = np.full((len(action_lists[0]), len(action_lists[1]), 2), np.nan)
    welfare = np.full(payoffs.shape[:2], np.nan)
    records = {}
    threshold = float(scenario["pressure_buildup_threshold_mpa"])*1e6
    access_scale = float(scenario["access_cost_units"])
    drill_units = float(scenario["drilling_cost_units"])
    op_units = float(scenario["operating_cost_units_per_active_stage"])
    transport_units = float(scenario["transport_cost_units_per_well_stage"])
    closure_units = drill_units * float(scenario["closure_cost_fraction_of_drilling"])
    pressure_units = float(scenario["pressure_damage_units"])
    for i, a0 in enumerate(action_lists[0]):
        for j, a1 in enumerate(action_lists[1]):
            site_pair = (a0, a1)
            if not pair_spacing_ok(site_pair, spacing_ft, geo["dx_ft"], geo["dz_ft"]):
                continue
            if len(a0)+len(a1) > 2*int(scenario["max_wells_per_operator"]):
                continue
            state = env.initial_state(geo["phi"].shape)
            mass = np.zeros(2); requested = np.zeros(2); delivered = np.zeros(2)
            payoff = np.zeros(2); social = 0.0; pmax_all = 0.0; breach_stages = 0
            max_mass_residual = 0.0; active_well_stages = np.zeros(2)
            stage_pressure=[]; stage_injected=[]; stage_delivered=[]
            storage_credit=np.zeros(2); operating_cost=np.zeros(2)
            transport_cost=np.zeros(2); pressure_cost=np.zeros(2)
            well_count = np.array([len(a0), len(a1)])
            selected = site_pair
            for t in range(stages):
                decisions = []
                for op, sites in enumerate(selected):
                    placements = tuple(WellPlacement(f"op{op}_well{k}", int(z), int(x))
                                       for k, (z, x) in enumerate(sites)) if t == 0 else ()
                    rates = tuple(WellRate(f"op{op}_well{k}", q)
                                  for k, _ in enumerate(sites)
                                  if t >= int(scenario["commissioning_lead_stages"]))
                    decisions.append(OperatorDecision(placements=placements, rates=rates))
                state, rec = env.step(state, {k: geo[k] for k in ("kx_mD","kz_mD","phi")}, decisions)
                d = np.asarray(rec["pipeline_delivered_kg_by_operator"], dtype=float)
                rq = np.asarray(rec["requested_mass_kg_by_operator"], dtype=float)
                inj = np.asarray(rec["storage_accepted_kg_by_operator"], dtype=float)
                requested += rq; delivered += d; mass += inj
                pm = float(rec["pressure_max_pa"]); pmax_all = max(pmax_all, pm)
                stage_pressure.append(pm/1e6); stage_injected.append(inj.tolist()); stage_delivered.append(d.tolist())
                breach_stages += int(pm > threshold)
                residual = float(rec["solver_diagnostics"].get("mass_balance_residual_kg", 0.0))
                max_mass_residual = max(max_mass_residual, abs(residual))
                active = np.array([len(sites) if t >= int(scenario["commissioning_lead_stages"]) else 0
                                   for sites in selected], dtype=float)
                active_well_stages += active
                disc = discount**t
                storage_credit += (inj/full_stage_mass)*disc
                operating_cost += (active*op_units)*disc
                transport_cost += (d/full_stage_mass)*transport_units*disc
                if pm > threshold and threshold > 0:
                    harm = pressure_units * ((pm-threshold)/threshold)**2
                    shares = mass/mass.sum() if mass.sum() else np.zeros(2)
                    pressure_cost += harm*shares*disc
            drilling_cost=np.zeros(2); access_cost=np.zeros(2); closure_cost=np.zeros(2)
            for op, sites in enumerate(selected):
                site_access = sum(menus[op]["cost"].get(int(x), 0.0) for _, x in sites)
                drilling_cost[op]=len(sites)*drill_units
                access_cost[op]=site_access*access_scale
                closure_cost[op]=len(sites)*closure_units*discount**(stages-1)
            payoff=storage_credit-operating_cost-transport_cost-pressure_cost-drilling_cost-access_cost-closure_cost
            social=float(payoff.sum())
            min_well_spacing_ft=(min((math.hypot((a[0]-b[0])*geo["dz_ft"],
                                                (a[1]-b[1])*geo["dx_ft"])
                                       for a,b in itertools.combinations([c for s in selected for c in s],2)),
                                     default=None))
            payoffs[i,j] = payoff; welfare[i,j] = social
            records[(i,j)] = {
                "action_i": i, "action_j": j,
                "sites_i_zx": [list(x) for x in a0], "sites_j_zx": [list(x) for x in a1],
                "wells_i": len(a0), "wells_j": len(a1),
                "mass_i_kg": mass[0], "mass_j_kg": mass[1], "mass_total_kg": mass.sum(),
                "requested_kg": requested.sum(), "delivered_kg": delivered.sum(),
                "pipeline_utilization": delivered.sum()/max(cap*stages, 1e-12),
                "pressure_buildup_peak_stage_end_mpa": pmax_all/1e6,
                "pressure_threshold_mpa": threshold/1e6,
                "pressure_breach_stages": breach_stages,
                "cap_feasible_stage_end": breach_stages == 0,
                "stage_pressure_buildup_peak_mpa": stage_pressure,
                "stage_injected_kg_by_operator": stage_injected,
                "stage_pipeline_delivery_kg_by_operator": stage_delivered,
                "max_mass_balance_residual_kg": max_mass_residual,
                "active_well_stages_i": active_well_stages[0],
                "active_well_stages_j": active_well_stages[1],
                "minimum_well_spacing_ft": min_well_spacing_ft,
                "storage_credit_units_i": storage_credit[0], "storage_credit_units_j": storage_credit[1],
                "drilling_cost_units_i": drilling_cost[0], "drilling_cost_units_j": drilling_cost[1],
                "access_cost_units_i": access_cost[0], "access_cost_units_j": access_cost[1],
                "operating_cost_units_i": operating_cost[0], "operating_cost_units_j": operating_cost[1],
                "transport_cost_units_i": transport_cost[0], "transport_cost_units_j": transport_cost[1],
                "closure_cost_units_i": closure_cost[0], "closure_cost_units_j": closure_cost[1],
                "pressure_cost_units_i": pressure_cost[0], "pressure_cost_units_j": pressure_cost[1],
                "normalized_payoff_i": payoff[0], "normalized_payoff_j": payoff[1],
                "normalized_resource_welfare": social,
            }
    return action_lists, payoffs, welfare, records


def nash_profiles(u, feasible, tol=1e-9):
    out = []
    for i, j in zip(*np.where(feasible)):
        stable = True
        for alt in range(u.shape[0]):
            if feasible[alt, j] and u[alt, j, 0] > u[i, j, 0] + tol:
                stable = False; break
        if stable:
            for alt in range(u.shape[1]):
                if feasible[i, alt] and u[i, alt, 1] > u[i, j, 1] + tol:
                    stable = False; break
        if stable: out.append((int(i), int(j)))
    return out


def write_rows(path: Path, rows: list[dict]):
    if not rows: return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys); writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(jsonable(row.get(k)), separators=(",", ":"))
                             if isinstance(row.get(k), (list,dict,tuple)) else row.get(k) for k in keys})


def append_rows(path: Path, rows: list[dict]):
    if not rows: return
    exists = path.exists() and path.stat().st_size > 0
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        if not exists: writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(jsonable(row.get(k)), separators=(",", ":"))
                             if isinstance(row.get(k), (list,dict,tuple)) else row.get(k) for k in keys})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", required=True); ap.add_argument("--out-dir", required=True)
    ap.add_argument("--geologies-per-cohort", type=int, default=2)
    ap.add_argument("--layout-replicates", type=int, default=2)
    ap.add_argument("--scenario-count", type=int, default=12)
    ap.add_argument("--stages", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--budget-hours", type=float, default=10.5)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    data_dir = Path(a.data_dir).resolve(); out = Path(a.out_dir).resolve(); out.mkdir(parents=True, exist_ok=True)
    config_path = data_dir/"dataset_config.json"
    cfg = json.loads(config_path.read_text(encoding="utf-8")); params = cfg.get("parameters", {})
    stage_days = float(params.get("stage_days", 30.0))
    base_rate = float(params.get("rate_m3_s", params.get("rate_m3_s_per_operator", 1e-7)))
    cohorts=["friendly","intermediate","challenging","tarbert","upper_ness"]
    pool=load_geologies(data_dir, cohorts, 100000)
    sample_rng=np.random.default_rng(a.seed)
    geos=[]
    for cohort in cohorts:
        group=[g for g in pool if g["cohort"]==cohort]
        if len(group)<a.geologies_per_cohort:
            raise ValueError(f"Need {a.geologies_per_cohort} whole test geologies in {cohort}; found {len(group)}")
        chosen=sample_rng.choice(len(group),size=a.geologies_per_cohort,replace=False)
        geos.extend(group[int(i)] for i in sorted(chosen))
    scenarios = scenario_table(a.scenario_count, a.seed)
    write_rows(out/"scenario_table.csv", scenarios)
    (out/"study_manifest.json").write_text(json.dumps({
        "claim_scope":"synthetic placement-only planning benchmark; not field recommendations",
        "dataset_config_sha256":sha256(config_path), "stage_days":stage_days,
        "base_rate_from_dataset_m3_s":base_rate,"stages":a.stages,"discount_factor":0.97,
        "geology_weighting":"report cohort-wise; pooled unweighted mean is descriptive, not a probability",
        "pressure":"zero-datum pressure buildup, stage-end only; threshold is scenario sensitivity, not regulation",
        "land_access":"synthetic operator blocks and randomized accessibility; no lease/rights inference",
        "costs":"normalized well-stage units, no currency calibration; closure is terminal cost only",
        "orientation":"2D x-z single-cell source; well trajectory/orientation not represented",
        "monitoring":"excluded; no observation likelihood or Bayesian value-of-information claim",
        "scenario_count":len(scenarios),"seed":a.seed,"source_sha256":sha256(Path(__file__)),
        "operators":2,"sampled_test_geologies":[{"cohort":g["cohort"],"geology_seed":g["geology_seed"]} for g in geos],
    },indent=2),encoding="utf-8")
    done_path=out/"completed_cases.jsonl"; done=set()
    if a.resume and done_path.exists():
        for line in done_path.read_text(encoding="utf-8").splitlines():
            if line.strip(): done.add(json.loads(line)["case_id"])
    summary=[]
    t0=time.monotonic(); budget=a.budget_hours*3600
    scenarios_cases=list(itertools.product(geos,range(a.layout_replicates),scenarios))
    order_rng=np.random.default_rng(a.seed+1)
    order_rng.shuffle(scenarios_cases)
    for index,(geo,rep,sc) in enumerate(scenarios_cases):
        case_id=f"{geo['cohort']}_{geo['geology_seed']}_r{rep}_{sc['scenario_id']}"
        if case_id in done: continue
        if time.monotonic()-t0 > budget: break
        case_t=time.monotonic()
        key_seed=int.from_bytes(hashlib.sha256(f"{geo['geology_seed']}:{rep}:{a.seed}".encode()).digest()[:8],"little")
        layout=candidate_layout(geo,key_seed)
        access_frac=float(sc["access_exclusion_fraction"])
        accessible=[]
        for m in layout:
            accessible.append([cell for cell in m["cells"]
                               if m["score"][cell[1]] >= access_frac])
        menus=[dict(m, cells=access) for m,access in zip(layout,accessible)]
        if all(len(m["cells"])==0 for m in menus):
            menus=[dict(m,cells=[]) for m in layout]
        action_lists,u,w,records=simulate_profile(geo,menus,None,sc,base_rate,stage_days,params,
                                                  stages=a.stages)
        # The profile matrix contains NaN for spacing-invalid profiles. These are not available actions.
        legal=np.isfinite(w)
        if not legal.any(): raise RuntimeError(f"No legal action profile for {case_id}")
        threshold=float(sc["pressure_buildup_threshold_mpa"])
        cap_ok=np.zeros_like(legal)
        for key,row in records.items(): cap_ok[key]=bool(row["cap_feasible_stage_end"])
        nash=nash_profiles(u,legal); capped_nash=nash_profiles(u,legal&cap_ok)
        feasible_keys=[k for k in records if records[k]["cap_feasible_stage_end"]]
        welfare_opt=max(feasible_keys,key=lambda k:records[k]["normalized_resource_welfare"]) if feasible_keys else None
        best_nash=max(nash,key=lambda k:records[k]["normalized_resource_welfare"]) if nash else None
        reference=(1 if action_lists[0][1:] else 0, 1 if action_lists[1][1:] else 0)
        ref_record=records.get(reference)
        case_summary={
            "case_id":case_id,"cohort":geo["cohort"],"geology_seed":geo["geology_seed"],
            "layout_replicate":rep,"candidate_layout_seed":key_seed,**sc,
            "scenario":sc,"candidate_sites_by_operator":menus,
            "candidate_site_access_audit":[
                [{"site_zx":list(cell),"access_score":m["score"][cell[1]],
                  "access_cost_index":m["cost"][cell[1]],
                  "available_in_scenario":cell in access}
                 for cell in m["cells"]]
                for m,access in zip(layout,accessible)],
            "legal_profiles":int(legal.sum()),"pressure_feasible_profiles":int((legal&cap_ok).sum()),
            "ordinary_nash_count":len(nash),"cap_feasible_nash_count":len(capped_nash),
            "best_feasible_coordinator_profile":welfare_opt,
            "best_nash_profile":best_nash,
            "fixed_reference_profile":reference,
            "fixed_reference_welfare":ref_record["normalized_resource_welfare"] if ref_record else None,
            "fixed_reference_peak_pressure_mpa":ref_record["pressure_buildup_peak_stage_end_mpa"] if ref_record else None,
            "fixed_reference_mass_kg":ref_record["mass_total_kg"] if ref_record else None,
            "best_feasible_welfare":records[welfare_opt]["normalized_resource_welfare"] if welfare_opt else None,
            "best_nash_welfare":records[best_nash]["normalized_resource_welfare"] if best_nash else None,
            "best_nash_peak_pressure_mpa":records[best_nash]["pressure_buildup_peak_stage_end_mpa"] if best_nash else None,
            "best_nash_mass_kg":records[best_nash]["mass_total_kg"] if best_nash else None,
            "coordinator_peak_pressure_mpa":records[welfare_opt]["pressure_buildup_peak_stage_end_mpa"] if welfare_opt else None,
            "best_nash_regret":(records[welfare_opt]["normalized_resource_welfare"]-
                                records[best_nash]["normalized_resource_welfare"])
                               if welfare_opt and best_nash else None,
            "coordinator_welfare_gain_vs_fixed_reference":(
                records[welfare_opt]["normalized_resource_welfare"]-ref_record["normalized_resource_welfare"])
                if welfare_opt and ref_record else None,
            "runtime_s":time.monotonic()-case_t,
        }
        summary.append(case_summary)
        case_profiles=[]
        for key,row in records.items(): case_profiles.append({"case_id":case_id,"cohort":geo["cohort"],
            "geology_seed":geo["geology_seed"],"layout_replicate":rep,**sc,
            "ordinary_nash":key in nash,"cap_feasible_nash":key in capped_nash,
            "coordinator_optimum":key==welfare_opt,**row})
        append_rows(out/"case_summary.csv",[case_summary])
        append_rows(out/"profile_metrics.csv",case_profiles)
        done.add(case_id)
        with done_path.open("a",encoding="utf-8") as f: f.write(json.dumps({"case_id":case_id})+"\n")
        print(f"{index+1}/{len(scenarios_cases)} {case_id}: {len(records)} profiles; "
              f"Nash={len(nash)} cap-Nash={len(capped_nash)} elapsed={(time.monotonic()-t0)/3600:.2f} h",flush=True)
    missing=len(scenarios_cases)-len(done)
    status={"complete":missing==0,"completed_cases":len(done),"planned_cases":len(scenarios_cases),
            "remaining_cases":missing,"full_claim_allowed":missing==0,
            "note":"Partial results are descriptive only. Do not report full coverage if incomplete."}
    (out/"run_status.json").write_text(json.dumps(status,indent=2),encoding="utf-8")
    print("Run status:",json.dumps(status),flush=True)


if __name__ == "__main__": main()
