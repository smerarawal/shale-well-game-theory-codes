"""Experiments that regenerate outcomes with the existing reservoir simulator."""
from copy import deepcopy
from dataclasses import replace
from functools import lru_cache
import itertools
import json
import numpy as np

from run_co2_multiplayer_placement import load_geologies, make_game
from co2_well_placement_game import OperatorDecision, WellPlacement, WellRate
from dynamic import FiniteGame
from static import equilibria


def load_settings(data):
    config = json.loads((data / "dataset_config.json").read_text())
    sp = config.get("parameters", {})
    return dict(stage_days=float(sp.get("stage_days", 30.)),
                full_rate=float(sp.get("rate_m3_s", sp.get("rate_m3_s_per_operator", 1e-7))), capacity_fraction=.5,
                dispatch_rule="proportional", pressure_damage=1e-12,
                pressure_cap_pa=5e6, solver_parameters=sp, min_spacing_ft=0.)


def decisions(state, sites, rates, install_shut_in=False):
    registry = {well.well_id for well in state.wells}
    result = []
    for i,(site, rate) in enumerate(zip(sites, rates)):
        name = f"well_{i}"
        install = name not in registry and (rate > 0 or install_shut_in)
        place = (WellPlacement(name, *site),) if install else ()
        controls = (WellRate(name, float(rate)),) if rate > 0 else ()
        result.append(OperatorDecision(place, controls))
    return result


def geology_fields(geo):
    return {k:geo[k] for k in ("kx_mD","kz_mD","phi")}


def reservoir_reference(geo, settings, horizon, fractions=(0.,.5,1.), accrue_credit=False,
                        fixed_sites=None):
    env, candidates = make_game(geo, 2, **settings)
    env.config = replace(env.config, horizon=horizon, discount_factor=.95)
    sites = [x[0] for x in candidates]
    if fixed_sites is not None:
        sites = tuple(tuple(site) for site in fixed_sites)
        if len(sites)!=2 or len(set(sites))!=2:
            raise ValueError("Provide two distinct fixed injector sites")
        env.placement_rules = replace(env.placement_rules,
                                      candidate_cells_by_operator=tuple(frozenset([s]) for s in sites))
    root = ()
    states = {root: env.initial_state(geo["phi"].shape)}
    def transition(history, p):
        state = deepcopy(states[history])
        rates = [fractions[a]*settings["full_rate"] for a in p]
        next_state, row = env.step(state, geology_fields(geo), decisions(state,sites,rates))
        following = history+(p,)
        if len(following) < horizon:
            states[following] = next_state
        payoffs=np.asarray(row["operator_payoff_by_operator"])
        welfare=float(row["project_resource_welfare"])
        if accrue_credit:
            # Re-express the same discounted terminal mass credit per stage so
            # truncated policies account for injection before the final stage.
            original=np.asarray(row["storage_credit_by_operator"])
            accepted=np.asarray(row["storage_accepted_kg_by_operator"])
            credited=accepted*env.config.payoff.storage_value_per_kg*env.config.discount_factor**(horizon-len(following))
            payoffs=payoffs-original+credited
            welfare+=float((credited-original).sum())
        return following, payoffs, dict(
            pressure_pa=row["pressure_max_pa"], welfare=welfare,
            mass_kg=sum(row["storage_accepted_kg_by_operator"]),
            mass_by_operator=row["storage_accepted_kg_by_operator"])
    return FiniteGame(fractions, transition, horizon, env.config.discount_factor), root


def placement(geo, n, settings, tol, fixed_sites=None, only_control=False):
    env, choices = make_game(geo, n, **settings)
    s0 = env.initial_state(geo["phi"].shape)
    q = settings["full_rate"]
    fixed_sites = tuple(fixed_sites or [sites[0] for sites in choices])
    heuristic = tuple(max(sites, key=lambda site: (geo["kx_mD"][site],
                              min((abs(site[1]-other[1]) for j, candidates in enumerate(choices)
                                   if j != i for other in candidates), default=0)))
                      for i,sites in enumerate(choices))

    @lru_cache(None)
    def physical(sites, rates):
        _, row = env.step(deepcopy(s0), geology_fields(geo), decisions(s0, sites, rates))
        return row

    summaries, profiles = {}, []
    for name, optimize_sites, optimize_rate in [
            ("reference",False,False), ("control_only",False,True),
            ("sites_only",True,False), ("joint",True,True),
            ("heuristic",False,True)]:
        if only_control and name != "control_only":
            continue
        base = heuristic if name == "heuristic" else fixed_sites
        menu = []
        for i in range(n):
            site_options = choices[i] if optimize_sites else [base[i]]
            rates = [.5*q,q] if optimize_rate else [q]
            # The fixed rate rule permits participation or staying out.
            menu.append([(base[i],0.)]+list(itertools.product(site_options,rates)))
        dims = tuple(map(len, menu))
        u, w, p, m = (np.zeros(dims+(n,)), np.zeros(dims), np.zeros(dims), np.zeros(dims))
        arm = []
        for profile in np.ndindex(dims):
            sites, rates = zip(*(menu[i][a] for i,a in enumerate(profile)))
            rec = physical(sites,rates)
            u[profile], w[profile], p[profile], m[profile] = (
                rec["operator_payoff_by_operator"],rec["project_resource_welfare"],
                rec["pressure_max_pa"],sum(rec["storage_accepted_kg_by_operator"]))
            arm.append(dict(arm=name, profile=profile, sites=tuple(
                site if rate > 0 else None for site,rate in zip(sites,rates)), rates=rates,
                welfare=w[profile], pressure_pa=p[profile], mass_kg=m[profile]))
        frontier = set()
        best_mass = -1.
        for row in sorted(arm,key=lambda r:(r["pressure_pa"],-r["mass_kg"])):
            if row["mass_kg"] > best_mass:
                best_mass = row["mass_kg"]
                frontier.add((row["pressure_pa"],row["mass_kg"]))
        pure, strict, _ = equilibria(u,tol)
        opt = tuple(np.unravel_index(w.argmax(),dims))
        feasible = [tuple(profile) for profile in np.argwhere(p <= settings["pressure_cap_pa"])]
        opt_feasible = max(feasible,key=lambda pick:w[pick]) if feasible else None
        lookup = {r["profile"]:r for r in arm}
        summaries[name] = dict(planner=lookup[opt], planner_under_cap=lookup.get(opt_feasible),
                               pure=[lookup[pick] for pick in pure], strict_count=len(strict),
                               planner_minus_worst_nash=float(w[opt]-min(w[pick] for pick in pure)) if pure else None,
                               planner_minus_best_nash=float(w[opt]-max(w[pick] for pick in pure)) if pure else None)
        for row in arm:
            row["frontier"] = (row["pressure_pa"],row["mass_kg"]) in frontier
        profiles.extend(arm)
    return summaries,profiles


def transfer_placement(geologies, records, n, settings, tol):
    """Select sites using one geology, then re-optimize controls on each other geology."""
    rows = []
    entries = {r["seed"]:r for r in records if r["operators"] == n}
    for source in geologies:
        seed = source["geology_seed"]
        source_sites = entries[seed]["arms"]["joint"]["planner"]["sites"]
        _, menu = make_game(source,n,**settings)
        sites = tuple(s if s is not None else menu[i][0] for i,s in enumerate(source_sites))
        for target in geologies:
            other = target["geology_seed"]
            if other == seed:
                continue
            _, target_menu = make_game(target,n,**settings)
            if any(s not in target_menu[i] for i,s in enumerate(sites)):
                continue
            transferred, _ = placement(target,n,settings,tol,fixed_sites=sites,only_control=True)
            value = transferred["control_only"]["planner"]["welfare"]
            oracle = entries[other]["arms"]["joint"]["planner"]["welfare"]
            rows.append(dict(operators=n,training_geology=seed,evaluation_geology=other,
                             sites=sites,welfare=value,oracle_welfare=oracle,
                             retrospective_value_of_geology=oracle-value))
    return rows


def allocation(geo, settings, tol):
    """Two-player mechanism game with real solver outcomes.

    Grandfathered rights are a declared 70/30 quota scenario. The auction is
    a discrete pay-as-bid priority auction with bids in model units/kg.
    """
    env, sites = make_game(geo,2,**settings)
    s0 = env.initial_state(geo["phi"].shape)
    sites = tuple(a[0] for a in sites)
    q = settings["full_rate"]
    budget = 2*q*settings["capacity_fraction"]
    rows = []
    for rule in ("pro_rata","grandfathered","auction"):
        choices = [(0.,0.),(.5,0.),(1.,0.)]
        if rule == "auction":
            choices.extend((rate,bid) for rate in (.5,1.) for bid in (.25,.5))
        shape = (len(choices),)*2
        u = np.zeros(shape+(2,))
        cash = {}
        for p in np.ndindex(shape):
            rates,bids = map(np.asarray,zip(*(choices[a] for a in p)))
            requested = rates*q
            if rule == "pro_rata":
                supplied = requested*min(1., budget/max(requested.sum(),1e-30))
            elif rule == "grandfathered":
                supplied = np.minimum(requested,budget*np.array([.7,.3]))
            elif bids[0] == bids[1]:
                supplied = requested*min(1.,budget/max(requested.sum(),1e-30))
            else:
                supplied = np.zeros(2)
                high = int(np.argmax(bids))
                supplied[high] = min(requested[high],budget)
                supplied[1-high] = min(requested[1-high],budget-supplied[high])
            supplied = np.maximum(supplied,0.)
            _, rec = env.step(deepcopy(s0),geology_fields(geo),decisions(s0,sites,supplied))
            injection = np.asarray(rec["storage_accepted_kg_by_operator"])
            transfers = injection*bids if rule == "auction" else np.zeros(2)
            u[p] = np.asarray(rec["operator_payoff_by_operator"])-transfers
            cash[p] = dict(rule=rule, profile=p, actions=[choices[a] for a in p], payoffs=u[p],
                regulator_revenue=float(transfers.sum()), transfers=transfers,
                welfare=rec["project_resource_welfare"], injected_kg=injection,
                jain=float(injection.sum()**2/(2*np.dot(injection,injection))) if np.any(injection) else None,
                pressure_pa=rec["pressure_max_pa"])
        pure,strict,_ = equilibria(u,tol)
        for p, row in cash.items():
            row.update(pure=p in pure, strict=p in strict)
            rows.append(row)
    for row in rows:
        row["equilibrium_efficiency_fairness_frontier"] = bool(
            row["pure"] and row["jain"] is not None and not any(
                s["pure"] and s["jain"] is not None and
                s["welfare"] >= row["welfare"] and s["jain"] >= row["jain"] and
                (s["welfare"] > row["welfare"] or s["jain"] > row["jain"]) for s in rows))
    return rows
