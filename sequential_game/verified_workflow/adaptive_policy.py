"""Conformal pressure intervals and adaptive full-solver verification.

The policy always verifies an initial surrogate-ranked shortlist. It then asks
the full solver to evaluate every remaining action whose calibrated pressure
interval could be feasible and whose best possible objective could change the
decision. A finite calibration set is empirical evidence, not a safety proof;
deployment should retain an exhaustive fallback when calibration is missing or
held-out coverage is inadequate.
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
    objective_tolerance_kg: float = 1e-7,
    pressure_tolerance_pa: float = 1.0,
) -> AdaptiveDecision:
    """Verify only actions that could change feasibility or the selected action.

    Among feasible actions the policy maximizes solver score, then minimizes
    true peak pressure, then action ID. The calibrated lower pressure bound is
    used to rule out feasibility; the upper objective bound is the known
    injected mass because the current payoff never rewards above-cap pressure.
    """
    ranked = tuple(int(x) for x in order)
    if not ranked or len(set(ranked)) != len(ranked):
        raise ValueError("Provide distinct ranked action IDs")
    if not 1 <= initial_k <= len(ranked) or not isfinite(cap_pa):
        raise ValueError("Invalid initial shortlist or pressure cap")
    for action in ranked:
        if action not in masses_kg or action not in predicted_peak_pa or action not in ensemble_spread_pa:
            raise ValueError(f"Missing action prediction or mass for {action}")
        vals = (float(masses_kg[action]), float(predicted_peak_pa[action]),
                float(ensemble_spread_pa[action]))
        if not all(isfinite(v) for v in vals) or vals[2] < 0:
            raise ValueError(f"Invalid action prediction for {action}")
    if margins.q_below < 0 or margins.q_above < 0:
        raise ValueError("Conformal multipliers must be nonnegative")

    width_scale = {a: max(float(ensemble_spread_pa[a]), margins.spread_floor_pa) for a in ranked}
    lower = {a: float(predicted_peak_pa[a]) - margins.q_below * width_scale[a] for a in ranked}
    upper = {a: float(predicted_peak_pa[a]) + margins.q_above * width_scale[a] for a in ranked}
    uncalibrated = not (isfinite(margins.q_below) and isfinite(margins.q_above))
    if uncalibrated:
        force_full = True
        force_full_reason = "insufficient_finite_sample_calibration"
    outcomes: dict[int, object] = {}
    trigger: dict[int, str] = {a: "initial_surrogate_shortlist" for a in ranked[:initial_k]}
    pruned: dict[int, str] = {}

    def verify_one(action: int, why: str) -> None:
        outcome = verify(action)
        peak = float(outcome.peak_pa)
        score = float(outcome.score)
        if not isfinite(peak) or not isfinite(score):
            raise ValueError(f"Non-finite solver outcome for action {action}")
        outcomes[action] = outcome
        tags=[why]
        if lower[action] <= cap_pa <= upper[action]:
            tags.append("calibrated_pressure_interval_overlaps_cap")
        if float(ensemble_spread_pa[action]) > margins.spread_floor_pa and (
                margins.q_below > 0 or margins.q_above > 0):
            tags.append("ensemble_disagreement_widens_interval")
        trigger[action] = "|".join(tags)

    for action in ranked[:initial_k]:
        verify_one(action, "initial_surrogate_shortlist")

    if force_full:
        for action in ranked[initial_k:]:
            verify_one(action, "forced_full_solver:" + force_full_reason)
        feasible = tuple(a for a, result in outcomes.items() if float(result.peak_pa) <= cap_pa)
        rejected = tuple(a for a, result in outcomes.items() if float(result.peak_pa) > cap_pa)
        selected = max(feasible, key=lambda a:(float(outcomes[a].score),
                                               -float(outcomes[a].peak_pa), -a)) if feasible else None
        return AdaptiveDecision(selected, ranked[:initial_k], ranked, feasible, rejected, (),
            tuple((a, lower[a]) for a in ranked), tuple((a, upper[a]) for a in ranked),
            tuple((a, "forced_full_solver:" + force_full_reason) for a in ranked), True,
            "forced_full_solver:" + force_full_reason)

    remaining = [a for a in ranked if a not in outcomes]
    while remaining:
        feasible = [a for a, result in outcomes.items() if float(result.peak_pa) <= cap_pa]
        incumbent = max(feasible, key=lambda a: (float(outcomes[a].score),
                                                   -float(outcomes[a].peak_pa), -a)) if feasible else None
        candidates: list[tuple[int, str]] = []
        for action in remaining:
            if lower[action] > cap_pa:
                pruned[action] = "pressure_lower_bound_above_cap"
                continue
            if incumbent is None:
                candidates.append((action, "no_verified_feasible_action"))
                continue
            incumbent_score = float(outcomes[incumbent].score)
            mass_upper = float(masses_kg[action])
            if mass_upper > incumbent_score + objective_tolerance_kg:
                candidates.append((action, "possible_higher_feasible_objective"))
            elif (abs(mass_upper - incumbent_score) <= objective_tolerance_kg
                  and lower[action] < float(outcomes[incumbent].peak_pa) - pressure_tolerance_pa):
                candidates.append((action, "possible_lower_pressure_tiebreak"))
            else:
                pruned[action] = "objective_and_pressure_tiebreak_dominated"
        if not candidates:
            break
        # Try the highest-throughput potentially feasible actions first; for
        # ties, favor lower predicted pressure, then the original rank.
        rank_pos = {a: i for i, a in enumerate(ranked)}
        action, why = min(candidates, key=lambda pair:(-float(masses_kg[pair[0]]),
                    float(predicted_peak_pa[pair[0]]), rank_pos[pair[0]]))
        verify_one(action, why)
        remaining.remove(action)

    feasible = tuple(a for a, result in outcomes.items() if float(result.peak_pa) <= cap_pa)
    rejected = tuple(a for a, result in outcomes.items() if float(result.peak_pa) > cap_pa)
    if feasible:
        selected = max(feasible, key=lambda a:(float(outcomes[a].score),
                                               -float(outcomes[a].peak_pa), -a))
        reason = "adaptive_certified_best_feasible"
    else:
        selected = None
        reason = "adaptive_certified_no_feasible_action"
    verified = tuple(a for a in ranked if a in outcomes)
    return AdaptiveDecision(
        selected=selected,
        initial_shortlist=ranked[:initial_k],
        verified=verified,
        feasible=feasible,
        rejected=rejected,
        pruned=tuple(a for a in ranked if a in pruned),
        pressure_lower_pa=tuple((a, lower[a]) for a in ranked),
        pressure_upper_pa=tuple((a, upper[a]) for a in ranked),
        trigger_by_action=tuple((a, trigger.get(a, pruned.get(a, "unresolved"))) for a in ranked),
        full_menu=len(verified) == len(ranked),
        reason=reason,
    )
