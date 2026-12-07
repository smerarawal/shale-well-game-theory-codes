"""Stage decision policy for the CO2 simulator and an auditable shortlist."""
from dataclasses import dataclass
from math import isfinite
from typing import Callable


@dataclass(frozen=True)
class SolverOutcome:
    peak_pa: float
    score: float


@dataclass(frozen=True)
class Decision:
    selected: int | None
    shortlist: tuple[int, ...]
    verified: tuple[int, ...]
    feasible: tuple[int, ...]
    rejected: tuple[int, ...]
    fallback: bool
    reason: str


def decide(order, shortlist_size, cap_pa, verify: Callable[[int], SolverOutcome]) -> Decision:
    """Ranked inputs only determine which candidates the solver checks first."""
    ranked=tuple(order)
    if not ranked or len(set(ranked))!=len(ranked):
        raise ValueError("Provide distinct ranked action IDs")
    if not 1<=shortlist_size<=len(ranked) or not isfinite(cap_pa):
        raise ValueError("Invalid shortlist size or pressure cap")
    shortlist=ranked[:shortlist_size]
    outcomes={}

    def verify_actions(actions):
        for action in actions:
            result=verify(action)
            if not isfinite(result.peak_pa) or not isfinite(result.score):
                raise ValueError(f"Non-finite solver outcome for action {action}")
            outcomes[action]=result

    verify_actions(shortlist)
    fallback=all(result.peak_pa>cap_pa for result in outcomes.values()) and len(shortlist)<len(ranked)
    if fallback:
        verify_actions(ranked[shortlist_size:])
    feasible=tuple(action for action,result in outcomes.items() if result.peak_pa<=cap_pa)
    rejected=tuple(action for action,result in outcomes.items() if result.peak_pa>cap_pa)
    if feasible:
        selected=max(feasible,key=lambda action:(outcomes[action].score,-outcomes[action].peak_pa,-action))
        reason="best_feasible_after_full_menu_fallback" if fallback else "best_feasible_in_shortlist"
    else:
        selected=None
        reason="stop_no_feasible_action"
    return Decision(selected,shortlist,tuple(outcomes),feasible,rejected,fallback,reason)
