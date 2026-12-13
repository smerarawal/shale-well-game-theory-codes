"""Surrogate-first pressure bounds with selective solver verification.

Clear actions can be accepted from validation-calibrated bounds without a
solver call. Uncertain actions are checked one at a time, in order of their
best possible payoff. A small first-pass budget limits routine calls; when
that budget is reached, only still decision-relevant actions are escalated
until the decision is resolved. An optional hard total budget returns an
explicit uncertified result rather than accepting an unverified choice.

Calibration is empirical evidence, not a physical safety guarantee.
"""
from dataclasses import dataclass
from math import ceil, isfinite
from typing import Callable, Iterable, Mapping


@dataclass(frozen=True)
class PressureMargins:
    cohort: str
    q_below: float
    q_above: float
    calibration_geologies: int
    source: str
    alpha: float
    spread_floor_pa: float


@dataclass(frozen=True)
class AdaptiveDecision:
    selected: int | None
    initial_shortlist: tuple[int, ...]
    verified: tuple[int, ...]
    feasible: tuple[int, ...]
    rejected: tuple[int, ...]
    pruned: tuple[int, ...]
    pressure_lower_pa: tuple[tuple[int, float], ...]
    pressure_upper_pa: tuple[tuple[int, float], ...]
    trigger_by_action: tuple[tuple[int, str], ...]
    full_menu: bool
    reason: str
    certified: bool
    solver_budget_exhausted: bool
    unresolved: tuple[int, ...]
    escalated: tuple[int, ...]
    first_pass_calls: int
    pressure_tie_checked: tuple[int, ...]
    pressure_tie_unresolved: tuple[int, ...]
    pressure_tie_resolved: bool


def _finite_sample_quantile(values: list[float], alpha: float) -> float:
    """Split-conformal upper quantile using the finite-sample rank rule."""
    if not values:
        return float("inf")
    rank = ceil((len(values) + 1) * (1.0 - alpha))
    if rank > len(values):
        return float("inf")
    return sorted(values)[rank - 1]


def fit_pressure_margins(
    rows: Iterable[Mapping[str, object]],
    *,
    alpha: float = 0.10,
    spread_floor_pa: float = 10_000.0,
    minimum_geologies: int = 9,
) -> dict[str, PressureMargins]:
    """Fit one-sided geology-level conformal multipliers from validation rows.

    Each row needs cohort, geology, actual_peak_pa, predicted_peak_pa, and
    ensemble_spread_pa. All actions and stages for a geology are reduced to
    the maximum normalized under- and over-prediction before the quantile is
    taken. A cohort with too few calibration geologies uses the pooled margin.
    """
    if not 0.0 < alpha < 1.0 or spread_floor_pa <= 0 or minimum_geologies < 1:
        raise ValueError("Invalid conformal calibration settings")
    grouped: dict[tuple[str, int], tuple[list[float], list[float]]] = {}
    for row in rows:
        cohort = str(row["cohort"])
        geology = int(row["geology"])
        actual = float(row["actual_peak_pa"])
        predicted = float(row["predicted_peak_pa"])
        spread = float(row["ensemble_spread_pa"])
        if not all(isfinite(x) for x in (actual, predicted, spread)) or spread < 0:
            raise ValueError("Calibration rows contain invalid pressure values")
        scale = max(spread, spread_floor_pa)
        below, above = grouped.setdefault((cohort, geology), ([], []))
        # q_below expands the lower interval endpoint; q_above expands upper.
        below.append(max(predicted - actual, 0.0) / scale)
        above.append(max(actual - predicted, 0.0) / scale)
    if not grouped:
        raise ValueError("No validation pressure residuals were supplied")

    per_cohort: dict[str, list[tuple[float, float]]] = {}
    pooled_below: list[float] = []
    pooled_above: list[float] = []
    for (cohort, _geology), (below, above) in grouped.items():
        b, a = max(below, default=0.0), max(above, default=0.0)
        per_cohort.setdefault(cohort, []).append((b, a))
        pooled_below.append(b)
        pooled_above.append(a)

    global_below = _finite_sample_quantile(pooled_below, alpha)
    global_above = _finite_sample_quantile(pooled_above, alpha)
    result: dict[str, PressureMargins] = {}
    for cohort, scores in sorted(per_cohort.items()):
        if len(scores) >= minimum_geologies:
            q_below = _finite_sample_quantile([x[0] for x in scores], alpha)
            q_above = _finite_sample_quantile([x[1] for x in scores], alpha)
            source = "cohort_validation_geology_maxima"
        else:
            q_below, q_above = global_below, global_above
            source = "pooled_validation_geology_maxima"
        result[cohort] = PressureMargins(cohort, q_below, q_above, len(scores), source,
                                         alpha, spread_floor_pa)
    return result


def adaptive_decide(
    order: Iterable[int],
    initial_k: int,
    cap_pa: float,
    masses_kg: Mapping[int, float],
    predicted_peak_pa: Mapping[int, float],
    ensemble_spread_pa: Mapping[int, float],
    margins: PressureMargins,
    verify: Callable[[int], object],
    *,
    force_full: bool = False,
    force_full_reason: str = "uncalibrated_or_out_of_support",
    out_of_support: bool = False,
    max_solver_calls: int | None = None,
    max_total_solver_calls: int | None = None,
    damage_per_mpa2: float = 1.0,
    objective_tolerance_kg: float = 1e-7,
    pressure_tie_tolerance_pa: float = 50_000.0,
    max_pressure_tie_checks: int = 2,
) -> AdaptiveDecision:
    """Use the surrogate by default; verify only decision-critical candidates.

    A solver-free decision is allowed when calibrated pressure bounds show the
    leading action is feasible and no other action can exceed its payoff. If
    that check is inconclusive, the policy verifies candidates in descending
    order of their possible payoff. ``max_solver_calls`` is the normal first-
    pass budget. If the decision is still uncertain after that pass, only the
    remaining actions that could change the result are escalated and checked.
    ``max_total_solver_calls`` is an optional hard stop; if it is reached, the
    result is explicitly uncertified and must not be acted on.

    ``certified`` refers to the supplied empirical bounds and payoff model. It
    is not a physical safety guarantee. If equal-payoff actions may differ in
    pressure by at least ``pressure_tie_tolerance_pa``, the policy checks up to
    ``max_pressure_tie_checks`` promising alternatives and reports any
    unresolved pressure tie separately from payoff certification.
    """
    ranked = tuple(int(x) for x in order)
    if not ranked or len(set(ranked)) != len(ranked):
        raise ValueError("Provide distinct ranked action IDs")
    if not 1 <= initial_k <= len(ranked) or not isfinite(cap_pa):
        raise ValueError("Invalid initial shortlist or pressure cap")
    if max_solver_calls is not None and max_solver_calls < 1:
        raise ValueError("max_solver_calls must be positive")
    if max_total_solver_calls is not None and max_total_solver_calls < 1:
        raise ValueError("max_total_solver_calls must be positive")
    if (max_solver_calls is not None and max_total_solver_calls is not None
            and max_total_solver_calls < max_solver_calls):
        raise ValueError("The total solver-call limit cannot be below the first-pass budget")
    if not isfinite(damage_per_mpa2) or damage_per_mpa2 < 0:
        raise ValueError("damage_per_mpa2 must be finite and nonnegative")
    if (not isfinite(pressure_tie_tolerance_pa) or pressure_tie_tolerance_pa < 0
            or max_pressure_tie_checks < 0):
        raise ValueError("Invalid pressure tie-check settings")
    for action in ranked:
        if action not in masses_kg or action not in predicted_peak_pa or action not in ensemble_spread_pa:
            raise ValueError(f"Missing action prediction or mass for {action}")
        vals = (float(masses_kg[action]), float(predicted_peak_pa[action]),
                float(ensemble_spread_pa[action]))
        if not all(isfinite(v) for v in vals) or vals[2] < 0:
            raise ValueError(f"Invalid action prediction for {action}")
    if (margins.q_below < 0 or margins.q_above < 0
            or margins.q_below != margins.q_below or margins.q_above != margins.q_above
            or not isfinite(margins.spread_floor_pa) or margins.spread_floor_pa <= 0):
        raise ValueError("Conformal multipliers must be nonnegative")

    width_scale = {a: max(float(ensemble_spread_pa[a]), margins.spread_floor_pa) for a in ranked}
    lower = {a: float(predicted_peak_pa[a]) - margins.q_below * width_scale[a] for a in ranked}
    upper = {a: float(predicted_peak_pa[a]) + margins.q_above * width_scale[a] for a in ranked}
    calibrated = (isfinite(margins.q_below) and isfinite(margins.q_above)
                  and not out_of_support)
    outcomes: dict[int, object] = {}
    pressure_tie_checked: list[int] = []
    pressure_tie_unresolved: list[int] = []
    trigger: dict[int, str] = ({a:"out_of_support_action_pending_selective_check" for a in ranked}
                              if out_of_support else {})
    pruned: dict[int, str] = {}
    rank_pos = {a: i for i, a in enumerate(ranked)}

    def verify_one(action: int, why: str) -> None:
        outcome = verify(action)
        peak = float(outcome.peak_pa)
        score = float(outcome.score)
        if not isfinite(peak) or not isfinite(score):
            raise ValueError(f"Non-finite solver outcome for action {action}")
        outcomes[action] = outcome
        tags = [why]
        if out_of_support:
            tags.append("out_of_support_targeted_solver_check")
        if calibrated and lower[action] <= cap_pa <= upper[action]:
            tags.append("calibrated_pressure_interval_overlaps_cap")
        if calibrated and float(ensemble_spread_pa[action]) > margins.spread_floor_pa and (
                margins.q_below > 0 or margins.q_above > 0):
            tags.append("ensemble_disagreement_widens_interval")
        trigger[action] = "|".join(tags)

    if force_full:
        for action in ranked:
            verify_one(action, "forced_full_solver:" + force_full_reason)
        selected = max((a for a in outcomes if outcomes[a].peak_pa <= cap_pa),
                       key=lambda a:(float(outcomes[a].score),
                                     -float(outcomes[a].peak_pa), -a), default=None)
        return _adaptive_result(ranked, initial_k, outcomes, trigger, pruned,
            lower, upper, cap_pa, selected, True, "forced_full_solver:" + force_full_reason,
            False, (), (), len(ranked), len(ranked), pressure_tie_checked,
            pressure_tie_unresolved, True)

    # A clear, supported payoff winner needs no exact-solver call unless an
    # equal-payoff profile could materially improve pressure headroom.
    if calibrated:
        possible = [a for a in ranked if lower[a] <= cap_pa]
        if not possible:
            for action in ranked:
                pruned[action] = "calibrated_pressure_lower_bound_above_cap"
            return _adaptive_result(ranked, initial_k, outcomes, trigger, pruned,
                lower, upper, cap_pa, None, True, "surrogate_only_no_feasible_interval",
                False, (), (), 0, 0)
        safe = [a for a in possible if upper[a] <= cap_pa]
        if safe:
            candidate = max(safe, key=lambda a:(float(masses_kg[a]),
                             -float(predicted_peak_pa[a]), -rank_pos[a]))
            candidate_score = float(masses_kg[candidate])
            contenders = [a for a in possible if a != candidate and
                _utility_upper(masses_kg[a], lower[a], cap_pa, damage_per_mpa2)
                > candidate_score + objective_tolerance_kg]
            tie_contenders = [a for a in possible if a != candidate and
                abs(float(masses_kg[a])-candidate_score) <= objective_tolerance_kg and
                lower[a] < upper[candidate]-pressure_tie_tolerance_pa]
            if not contenders and not tie_contenders:
                trigger[candidate] = "surrogate_only_clear_pressure_and_payoff_bounds"
                for action in ranked:
                    if action != candidate:
                        pruned[action] = ("calibrated_pressure_lower_bound_above_cap"
                            if lower[action] > cap_pa else "payoff_upper_bound_dominated_or_tied")
                return _adaptive_result(ranked, initial_k, outcomes, trigger, pruned,
                    lower, upper, cap_pa, candidate, True, "surrogate_only_clear_decision",
                    False, (), (), 0, 0)

    first_pass_budget = (len(ranked) if max_solver_calls is None
                         else min(len(ranked), max_solver_calls))
    total_budget = (len(ranked) if max_total_solver_calls is None
                    else min(len(ranked), max_total_solver_calls))
    unresolved: list[int] = []
    escalated: list[int] = []
    certified = False
    budget_exhausted = False
    escalation_started = False
    reason = "adaptive_certified_best_feasible"

    while True:
        remaining = [a for a in ranked if a not in outcomes and a not in pruned]
        feasible = [a for a, result in outcomes.items() if float(result.peak_pa) <= cap_pa]
        incumbent = max(feasible, key=lambda a:(float(outcomes[a].score),
                        -float(outcomes[a].peak_pa), -a), default=None)

        if calibrated:
            for action in list(remaining):
                if lower[action] > cap_pa:
                    pruned[action] = "calibrated_pressure_lower_bound_above_cap"
            remaining = [a for a in remaining if a not in pruned]

        if incumbent is None:
            candidates = remaining
            candidate_reason = "no_verified_feasible_action"
        else:
            incumbent_score = float(outcomes[incumbent].score)
            if calibrated:
                upper_score = {a:_utility_upper(masses_kg[a], lower[a], cap_pa,
                                                damage_per_mpa2) for a in remaining}
            else:
                # Outside support or without finite calibration, mass is the
                # only safe upper bound on payoff for an unchecked action.
                upper_score = {a:float(masses_kg[a]) for a in remaining}
            payoff_candidates = [a for a in remaining
                if upper_score[a] > incumbent_score + objective_tolerance_kg]
            for action in remaining:
                if action not in payoff_candidates:
                    pruned[action] = "payoff_upper_bound_dominated_or_tied"
            if calibrated:
                pressure_candidates = [a for a in remaining
                    if a not in payoff_candidates and
                    abs(float(masses_kg[a])-incumbent_score) <= objective_tolerance_kg and
                    lower[a] < float(outcomes[incumbent].peak_pa)-pressure_tie_tolerance_pa]
            else:
                # Outside support, model spread is a trigger only; it is not a
                # calibrated interval and cannot certify a pressure comparison.
                pressure_candidates = [a for a in remaining
                    if a not in payoff_candidates and
                    abs(float(masses_kg[a])-incumbent_score) <= objective_tolerance_kg and
                    float(predicted_peak_pa[a])-float(ensemble_spread_pa[a])
                        < float(outcomes[incumbent].peak_pa)-pressure_tie_tolerance_pa]
            tie_slots=max(0,max_pressure_tie_checks-len(pressure_tie_checked))
            if len(pressure_candidates)>tie_slots:
                pressure_tie_unresolved.extend(a for a in pressure_candidates[tie_slots:]
                                               if a not in pressure_tie_unresolved)
            pressure_candidates=pressure_candidates[:tie_slots]
            candidates=payoff_candidates+pressure_candidates
            candidate_reason=("possible_payoff_improvement" if payoff_candidates
                              else "pressure_tiebreak_uncertainty")

        if not candidates:
            certified = True
            reason = ("adaptive_certified_best_feasible" if incumbent is not None
                      else "adaptive_certified_no_feasible_action")
            if pressure_tie_unresolved:
                reason += "_pressure_tie_unresolved"
            break
        if len(outcomes) >= total_budget:
            unresolved = candidates
            budget_exhausted = True
            certified = False
            reason = "hard_solver_budget_exhausted_uncertified"
            break

        if len(outcomes) >= first_pass_budget:
            escalation_started = True

        if incumbent is None:
            if calibrated:
                action = max(candidates, key=lambda a:(
                    _utility_upper(masses_kg[a], lower[a], cap_pa, damage_per_mpa2),
                    -float(predicted_peak_pa[a]), -rank_pos[a]))
            else:
                action = max(candidates, key=lambda a:(float(masses_kg[a]),
                    -float(predicted_peak_pa[a]), -rank_pos[a]))
        else:
            action = max(candidates, key=lambda a:(upper_score[a],
                -float(predicted_peak_pa[a]), -rank_pos[a]))
        why = candidate_reason
        if escalation_started:
            why = "uncertainty_escalation_after_first_pass_budget"
            escalated.append(action)
        if not calibrated:
            why = ("out_of_support_uncertainty_escalation" if escalation_started and out_of_support
                   else "uncalibrated_uncertainty_escalation" if escalation_started
                   else "out_of_support_progressive_check" if out_of_support
                   else "uncalibrated_progressive_check")
        if action in pressure_candidates if incumbent is not None else False:
            why = "pressure_tiebreak_uncertainty" if calibrated else "uncalibrated_predicted_pressure_tiebreak"
            pressure_tie_checked.append(action)
        verify_one(action, why)

    feasible = tuple(a for a, result in outcomes.items() if float(result.peak_pa) <= cap_pa)
    selected = (max(feasible, key=lambda a:(float(outcomes[a].score),
                    -float(outcomes[a].peak_pa), -a), default=None)
                if certified else None)
    return _adaptive_result(ranked, initial_k, outcomes, trigger, pruned,
        lower, upper, cap_pa, selected, certified, reason, budget_exhausted, unresolved,
        escalated, min(len(outcomes), first_pass_budget), first_pass_budget,
        pressure_tie_checked, pressure_tie_unresolved,
        not pressure_tie_unresolved)


def _utility_upper(mass: float, pressure_lower_pa: float, cap_pa: float,
                   damage_per_mpa2: float) -> float:
    """Best possible payoff when pressure is bounded below by ``pressure_lower_pa``."""
    if pressure_lower_pa > cap_pa:
        return float("-inf")
    damage = damage_per_mpa2 * (max(pressure_lower_pa-cap_pa, 0.0) / 1e6) ** 2
    return float(mass) - damage


def _adaptive_result(ranked, initial_k, outcomes, trigger, pruned, lower, upper, cap_pa,
                     selected, certified, reason, budget_exhausted, unresolved,
                     escalated, first_pass_calls, first_pass_budget,
                     pressure_tie_checked=(), pressure_tie_unresolved=(),
                     pressure_tie_resolved=True):
    feasible = tuple(a for a in ranked if a in outcomes and
                     float(outcomes[a].peak_pa) <= cap_pa)
    verified = tuple(a for a in ranked if a in outcomes)
    final_triggers=[]
    for action in ranked:
        value=trigger.get(action, pruned.get(action,
            "uncertified_solver_budget_remaining" if action in unresolved else "not_needed"))
        final_triggers.append((action,value))
    rejected=tuple(a for a in verified if a not in feasible)
    return AdaptiveDecision(
        selected=selected, initial_shortlist=ranked[:initial_k], verified=verified,
        feasible=feasible, rejected=rejected,
        pruned=tuple(a for a in ranked if a in pruned),
        pressure_lower_pa=tuple((a,lower[a]) for a in ranked),
        pressure_upper_pa=tuple((a,upper[a]) for a in ranked),
        trigger_by_action=tuple(final_triggers),
        full_menu=len(verified)==len(ranked), reason=reason,
        certified=certified, solver_budget_exhausted=budget_exhausted,
        unresolved=tuple(unresolved), escalated=tuple(escalated),
        first_pass_calls=min(first_pass_calls, first_pass_budget),
        pressure_tie_checked=tuple(pressure_tie_checked),
        pressure_tie_unresolved=tuple(pressure_tie_unresolved),
        pressure_tie_resolved=pressure_tie_resolved)
