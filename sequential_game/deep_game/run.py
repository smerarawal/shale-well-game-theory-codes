"""Run the CO2 equilibrium suite from archived results or a solver dataset."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np

from static import (allocation_comparison, compare_models, correlation_lp, dominance,
                    equilibria, exact_potential_error, institutions, plateau, response_experiment,
                    selection, strict_improvement_graph)
from dynamic import audit, compact_reference, open_loop, solve

TOL = 1e-8


def serial(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value))


def dump(path, data):
    partial = path.with_suffix(path.suffix+".tmp")
    partial.write_text(json.dumps(data, default=serial, allow_nan=False), encoding="utf-8")
    partial.replace(path)


def load_archive(path):
    if path.is_dir():
        path = path / "all_case_results.json"
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            candidates = [p for p in archive.namelist() if Path(p).name == "all_case_results.json"]
            if len(candidates) != 1:
                raise ValueError("Expected one all_case_results.json inside the results ZIP")
            return json.loads(archive.read(candidates[0]))
    return json.loads(path.read_text(encoding="utf-8-sig"))


def audit_static(cases, out, starts_count, max_updates, surrogate_tables, skip_lp=False):
    thin, dynamics_rows = [], []
    with (out/"static_cases.jsonl").open("w",encoding="utf-8") as output:
        for index, case in enumerate(cases):
            u = np.asarray(case["expected_payoffs"], dtype=float)
            w = np.asarray(case["expected_resource_welfare"], dtype=float)
            p = np.max(case["pressure_geologies_pa"], axis=0)
            case_id = case["case_id"]
            shape = u.shape[:-1]
            if len(shape) != u.shape[-1] or w.shape != shape or p.shape != shape:
                raise ValueError(f"Malformed profile table {case_id}")
            pure, strict, regrets = equilibria(u,TOL)
            starts = np.column_stack([np.random.default_rng(
                np.random.SeedSequence([20261205,index,i])).integers(k,size=starts_count)
                for i,k in enumerate(shape)])
            potential = exact_potential_error(u)
            row = dict(case_id=case_id, key=case["key"], profile_count=w.size,
                       equilibrium_count=len(pure), strict_count=len(strict), pure=pure, strict=strict,
                       min_max_regret=float(regrets.min()), exact_potential=potential<=TOL,
                       potential_anchored_error=potential, dominance=dominance(u,TOL),
                       strict_improvement_graph=strict_improvement_graph(u,TOL),
                       capacity_plateau=plateau(case,u,pure,TOL),
                       best_nash_welfare=max((float(w[x]) for x in pure),default=None),
                       worst_nash_welfare=min((float(w[x]) for x in pure),default=None),
                       max_resource_welfare=float(w.max()), selection=selection(u,pure,w,p,TOL),
                       ce=None if skip_lp else correlation_lp(u,w),
                       cce=None if skip_lp else correlation_lp(u,w,coarse=True),
                       institutions=institutions(case,u,w,p,TOL,[0.,.0625,.125,.25,.5,1.,1.5,2.,4.,8.,16.]),
                       dispatch_equilibrium_outcomes=allocation_comparison(case,TOL))
            row["first_tested_implementing_charge"] = next(
                (x["charge_per_mpa_squared"] for x in row["institutions"]["price_sweep"]
                 if x["planner_implemented"]),None)
            row["first_tested_exclusive_charge"] = next(
                (x["charge_per_mpa_squared"] for x in row["institutions"]["price_sweep"]
                 if x["planner_only"]),None)
            if case_id in surrogate_tables:
                entry = surrogate_tables[case_id]
                if entry.get("action_labels") != case["action_labels"]:
                    raise ValueError(f"Action ordering mismatch for {case_id}")
                predicted = np.asarray(entry["expected_payoffs"],dtype=float)
                if predicted.shape != u.shape or not np.isfinite(predicted).all():
                    raise ValueError(f"Invalid surrogate tensor for {case_id}")
                row["surrogate_match"] = compare_models(u,predicted,TOL)
                if "expected_welfare" in entry:
                    from scipy.stats import kendalltau
                    estimate = np.asarray(entry["expected_welfare"], dtype=float)
                    if estimate.shape != w.shape or not np.isfinite(estimate).all():
                        raise ValueError(f"Invalid surrogate welfare table for {case_id}")
                    rank = np.argsort(-estimate.ravel(),kind="stable")
                    tau = kendalltau(estimate.ravel(),w.ravel()).statistic
                    row["welfare_ranking"] = dict(kendall_tau=float(tau) if np.isfinite(tau) else None,
                        tie_break="lexicographic profile order", shortlist=[
                            dict(k=k,solver_regret=float(w.max()-w.ravel()[rank[:k]].max()))
                            for k in sorted({min(k,w.size) for k in (1,3,5,10,25,50,100,w.size)})])
                if "pressure_upper_pa" in entry:
                    upper = np.asarray(entry["pressure_upper_pa"],dtype=float)
                    if upper.shape != w.shape or not np.isfinite(upper).all():
                        raise ValueError(f"Invalid surrogate pressure table for {case_id}")
                    cap = case["key"]["pressure_cap_pa"]
                    curve = []
                    oracle = w[p<=cap].max() if np.any(p<=cap) else None
                    for margin in (0.,.25,.5,1.,2.,4.,8.):
                        accepted = upper+margin*1e6<=cap
                        safe = accepted & (p<=cap)
                        best = w[safe].max() if np.any(safe) else None
                        curve.append(dict(margin_mpa=margin, accepted=int(accepted.sum()),
                                          false_safe=int(np.sum(accepted & (p>cap))),
                                          best_verified_welfare=best,
                                          cost_vs_safe_oracle=oracle-best if best is not None else None))
                    row["pressure_margin_curve"] = curve
            row["dynamics"] = {}
            for rule in ("random","inertial"):
                paths = response_experiment(u,starts,max_updates,TOL,20261205+index,rule)
                common = dict(case_id=case_id, operators=len(shape), rule=rule)
                dynamics_rows.extend({**common,**path} for path in paths)
                hits = [path for path in paths if path["first_equilibrium_update"] is not None]
                basins = {}
                for path in hits:
                    label = str(path["first_equilibrium"])
                    basins[label] = basins.get(label,0)+1
                row["dynamics"][rule] = dict(
                    first_hit=len(hits)/starts_count,
                    absorbed=sum(x["status"]=="absorbed" for x in paths)/starts_count,
                    ended_at_equilibrium=sum(x["ended_at_equilibrium"] for x in paths)/starts_count,
                    left_equilibrium_after_hit=sum(x["left_equilibrium_set"] for x in hits)/len(hits) if hits else None,
                    cycles=sum(x["status"]=="cycle" for x in paths),
                    timeouts=sum(x["status"]=="timeout" for x in paths),
                    first_hit_basins=basins,
                    median_hit_updates=float(np.median([x["first_equilibrium_update"] for x in hits])) if hits else None)
            thin.append(dict(case_id=case_id, operators=len(shape), pure=len(pure),strict=len(strict),
                             potential=row["exact_potential"], acyclic=row["strict_improvement_graph"]["acyclic"],
                             dynamics=row["dynamics"]))
            output.write(json.dumps(row,default=serial,allow_nan=False)+"\n")
            if (index+1)%25==0 or index+1==len(cases):
                print(f"Static cases {index+1}/{len(cases)}",flush=True)
    grouped = []
    for operators in sorted({x["operators"] for x in thin}):
        group = [x for x in thin if x["operators"]==operators]
        stats = {}
        for rule in ("random","inertial"):
            stats[rule] = {k: float(np.mean([x["dynamics"][rule][k] for x in group]))
                           for k in ("first_hit","absorbed","ended_at_equilibrium","cycles","timeouts")}
            left = [x["dynamics"][rule]["left_equilibrium_after_hit"] for x in group
                    if x["dynamics"][rule]["left_equilibrium_after_hit"] is not None]
            stats[rule]["left_equilibrium_after_hit"] = float(np.mean(left)) if left else None
        grouped.append(dict(operators=operators,cases=len(group),
                            with_pure=sum(x["pure"]>0 for x in group),
                            with_strict=sum(x["strict"]>0 for x in group),
                            exact_potential=sum(x["potential"] for x in group),
                            strict_improvement_acyclic=sum(x["acyclic"] for x in group), dynamics=stats))
    dump(out/"static_summary.json",grouped)
    dump(out/"convergence_paths.json",dynamics_rows)
    return grouped


def audit_dynamic(game, root, out, name, skip_open_loop=False):
    summary = {}
    for spec, choice, depth in [("exact_payoff","payoff",None),("exact_regulator","regulator",None),
                                ("exact_risk","risk",None),("myopic","payoff",1),
                                ("receding_two","payoff",2)]:
        policy, table = solve(game,root,choice,TOL,depth)
        result = audit(game,root,policy,include_off_path=depth is None,two_stage=True)
        result["continuation_table"] = [dict(state=state, depth=h,**values)
                                        for (state,h),values in table.items()]
        if depth is None and result["maximum_one_shot"] > TOL*10:
            raise RuntimeError("Backward-induction policy failed independent deviation audit")
        summary[spec] = result
    if not skip_open_loop:
        policy, setup = open_loop(game,root,TOL)
        summary["open_loop"] = dict(setup,**audit(game,root,policy,False,True))
    summary["state_action_cache"] = game.transition.cache_info()._asdict()
    dump(out/f"{name}.json",summary)
    return {k: v.get("maximum_one_shot") for k,v in summary.items()}


def run(args):
    args.out.mkdir(parents=True,exist_ok=True)
    manifest = dict(tolerance=TOL, starts=args.starts, max_updates=args.updates,
                    archive=str(args.archive), data=str(args.data), horizon=args.horizon,
                    skip_lp=args.skip_lp, response_order="cyclic", starts_seed=20261205,
                    cohorts=args.cohorts, geologies_per_cohort=args.geologies,
                    operators=args.operators, dynamic_geologies=args.dynamic_geologies)
    if args.archive and args.archive.is_file():
        with args.archive.open("rb") as source:
            manifest["archive_sha256"] = hashlib.file_digest(source,"sha256").hexdigest()
    if args.data:
        manifest["dataset_config_sha256"] = hashlib.sha256((args.data/"dataset_config.json").read_bytes()).hexdigest()
    dump(args.out/"manifest.json",manifest)
    game,root = compact_reference()
    compact_gains = audit_dynamic(game,root,args.out,"compact_dynamic")
    if compact_gains["myopic"] <= TOL:
        raise RuntimeError("The deviation audit missed the compact myopic positive control")
    print("Compact one-shot gains:",compact_gains,flush=True)
    if args.archive:
        cases = load_archive(args.archive)
        tables = json.loads(args.surrogate_tables.read_text(encoding="utf-8-sig")) if args.surrogate_tables else {}
        if set(tables)-{x["case_id"] for x in cases}:
            raise ValueError("Surrogate input contains unknown case IDs")
        print(audit_static(cases,args.out,args.starts,args.updates,tables,args.skip_lp),flush=True)
    if args.data:
        from reservoir import (allocation, load_geologies, load_settings, placement,
                               reservoir_reference, transfer_placement)
        geologies = load_geologies(args.data,args.cohorts,args.geologies)
        settings = load_settings(args.data)
        records = []
        for geo in geologies:
            seed = geo["geology_seed"]
            for n in args.operators:
                summaries, rows = placement(geo,n,settings,TOL)
                records.append(dict(seed=seed, operators=n, cohort=geo["cohort"], arms=summaries))
                dump(args.out/f"placement_{seed}_n{n}.json",rows)
            dump(args.out/f"allocation_{seed}.json",allocation(geo,settings,TOL))
            print(f"Placement and allocation complete for {seed}",flush=True)
        dump(args.out/"placement_summary.json",records)
        bootstrap = np.random.default_rng(711)
        effects = []
        for n in args.operators:
            subset = [r for r in records if r["operators"]==n]
            for outcome in ("welfare","mass_kg","pressure_pa"):
                d = np.array([sum(sign*r["arms"][a]["planner"][outcome] for a,sign in
                              [("joint",1),("reference",1),("control_only",-1),("sites_only",-1)])
                              for r in subset])
                interval = np.quantile(bootstrap.choice(d,size=(2000,len(d))).mean(axis=1),[.025,.975]) if len(d)>1 else None
                effects.append(dict(operators=n, metric=outcome, geologies=len(d), interaction=d.mean(), interval=interval))
        dump(args.out/"placement_interactions.json",effects)
        transfers = [row for n in args.operators
                     for row in transfer_placement(geologies,records,n,settings,TOL)]
        dump(args.out/"placement_geology_transfer.json",transfers)
        for geo in geologies[:args.dynamic_geologies]:
            game, root = reservoir_reference(geo,settings,args.horizon)
            print(f"Reservoir {geo['geology_seed']} one-shot gains:",
                  audit_dynamic(game,root,args.out,f"reservoir_dynamic_{geo['geology_seed']}",skip_open_loop=args.horizon>3),
                  flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path)
    p.add_argument("--data",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--surrogate-tables",type=Path)
    p.add_argument("--skip-lp",action="store_true",help="Skip CE/CCE for a NumPy-only local run")
    p.add_argument("--starts",type=int,default=100)
    p.add_argument("--updates",type=int,default=160)
    p.add_argument("--cohorts",nargs="+",default=["friendly","challenging"])
    p.add_argument("--geologies",type=int,default=1)
    p.add_argument("--operators",nargs="+",type=int,choices=[2,4],default=[2,4])
    p.add_argument("--dynamic-geologies",type=int,default=1)
    p.add_argument("--horizon",type=int,choices=[2,3],default=3)
    args = p.parse_args()
    if min(args.starts,args.updates,args.geologies)<1 or args.dynamic_geologies<0:
        p.error("starts, updates and geologies must be positive, and dynamic geologies nonnegative")
    if args.surrogate_tables and not args.archive:
        p.error("--surrogate-tables requires --archive")
    run(args)


if __name__ == "__main__":
    main()
