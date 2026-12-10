"""Summarize the fixed pressure policy and audit against one common solver reference."""

import json

import pandas as pd


def summarize(out, expected_states, headroom_limit, speedup_floor,
              min_near_cap_states, min_near_cap_geologies):
    decisions = pd.read_csv(out / "paired_decisions.csv")
    nash = pd.read_csv(out / "equilibrium_verification.csv")
    key = ["cohort", "geology", "operators", "layout", "stage"]
    decisions["near_cap_menu"] = decisions.actions_near_cap.gt(0)
    decisions["score_match"] = decisions.regret.abs().le(1e-8)
    decisions["action_match"] = decisions.chosen_feasible & decisions.chosen.eq(decisions.oracle_action)
    decisions["headroom_gap_mpa"] = (decisions.peak_mpa - decisions.oracle_peak_mpa).where(
        decisions.chosen_feasible & decisions.score_match
    )

    by_geology = decisions.groupby(["cohort", "geology", "pool"]).agg(
        states=("stage", "size"),
        near_cap_states=("near_cap_menu", "sum"),
        feasible=("chosen_feasible", "sum"),
        score_matches=("score_match", "sum"),
        exact_actions=("action_match", "sum"),
        worst_headroom_gap_mpa=("headroom_gap_mpa", "max"),
        mean_mass_kg=("mass_kg", "mean"),
    ).reset_index()
    by_geology.to_csv(out / "validation_by_geology.csv", index=False)

    equilibrium = nash.groupby(["model", "cap_constrained"]).agg(
        states=("stage", "size"),
        exact_sets=("exact_set", "sum"),
        proposed=("proposed", "sum"),
        verified=("verified", "sum"),
        infeasible=("infeasible", "sum"),
        missed=("missed_equilibria", "sum"),
        worst_gain=("worst_gain", "max"),
    ).reset_index()
    equilibrium.to_csv(out / "equilibrium_summary.csv", index=False)

    policy = decisions[decisions.pool == 32].set_index(key)
    near = policy[policy.near_cap_menu]
    near_geologies = near.index.droplevel(["operators", "layout", "stage"]).nunique()
    near_enough = len(near) >= min_near_cap_states and near_geologies >= min_near_cap_geologies
    complete = len(policy) == expected_states and policy.index.is_unique
    score_pass = complete and bool((policy.chosen_feasible & policy.score_match).all())
    gap = float(policy.headroom_gap_mpa.max()) if policy.headroom_gap_mpa.notna().any() else None
    speedup = float(policy.full_solver_seconds.sum() / policy.measured_seconds.sum())
    audit = equilibrium[equilibrium.model == "physics_pool_256"]
    verdict = {
        "pool32_feasible_and_best_score": bool(score_pass),
        "pool32_headroom_within_target": bool(score_pass and gap is not None and gap <= headroom_limit),
        "pool32_worst_remaining_gap_mpa": gap,
        "pool32_speedup_target_met": bool(complete and speedup >= speedup_floor),
        "pool32_measured_speedup": speedup,
        "pool32_states": len(policy),
        "expected_states": expected_states,
        "near_cap_states": len(near),
        "near_cap_geologies": int(near_geologies),
        "near_cap_sample_target_met": bool(near_enough),
        "pool256_ordinary_and_cap_sets_all_match": bool(
            len(audit) == 2 and (audit.states == expected_states).all() and (audit.exact_sets == audit.states).all()
        ),
    }
    with (out / "validation_verdict.json").open("w", encoding="utf-8") as stream:
        json.dump(verdict, stream, indent=2, allow_nan=False)
    return verdict, by_geology, equilibrium
