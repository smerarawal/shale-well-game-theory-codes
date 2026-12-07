"""Finite-horizon backward induction and independent policy deviation audits."""
from functools import lru_cache
import itertools
import numpy as np
from static import equilibria


class FiniteGame:
    def __init__(self, actions, transition, horizon, discount):
        self.actions = tuple(actions)
        self.profiles = tuple(itertools.product(range(len(self.actions)), repeat=2))
        self.transition = lru_cache(None)(transition)
        self.horizon = horizon
        self.discount = discount

    def payoffs(self, state):
        rewards, metadata = {}, {}
        for p in self.profiles:
            _, rewards[p], metadata[p] = self.transition(state, p)
        return rewards, metadata


def stage_equilibria(u, atol, include_mixed=False):
    pure, _, _ = equilibria(u, atol)
    if pure and not include_mixed:
        identity = np.eye(u.shape[0])
        return [(identity[i], identity[j]) for i, j in pure], "all_pure"
    if not pure and max(u.shape[:2])<=3 and not include_mixed:
        from mixed_support import mixed_representatives
        found=mixed_representatives(u,np.zeros(u.shape[:2]),atol)
        if found:
            return [(np.asarray(x["player_0"]),np.asarray(x["player_1"])) for x in found], "mixed_found"
    from scipy.optimize import linprog

    def opponent_distribution(matrix, active, support):
        # Equal payoffs for own support and no higher outside payoff.
        differences = matrix[:, support] - matrix[active[0], support]
        outside = sorted(set(range(len(matrix))) - set(active))
        # Maximize the smallest probability in the declared support. A zero
        # objective can return a near-pure endpoint in a degenerate game.
        size = len(support)
        scaled = differences / max(1.,float(np.max(np.abs(differences))))
        upper = np.column_stack((scaled[outside],np.zeros(len(outside))))
        positive = np.column_stack((-np.eye(size),np.ones(size)))
        equality = np.vstack([np.r_[np.ones(size),0.],
                              np.column_stack((scaled[list(active)],np.zeros(len(active))))])
        solved = linprog(np.r_[np.zeros(size),-1.], A_ub=np.vstack((upper,positive)),
                         b_ub=np.zeros(len(outside)+size), A_eq=equality,
                         b_eq=[1.] + [0.]*len(active), bounds=(0.,1.), method="highs",
                         options={"primal_feasibility_tolerance":1e-9})
        if not solved.success or solved.x[-1]<=atol:
            return None
        distribution = np.zeros(matrix.shape[1])
        distribution[list(support)] = solved.x[:-1]
        return distribution

    row_supports = [s for k in range(1,u.shape[0]+1)
                    for s in itertools.combinations(range(u.shape[0]),k)]
    col_supports = [s for k in range(1,u.shape[1]+1)
                    for s in itertools.combinations(range(u.shape[1]),k)]
    identity = np.eye(u.shape[0])
    candidates = [(identity[i], identity[j]) for i,j in pure]
    for rows, cols in itertools.product(row_supports, col_supports):
        if len(rows)==len(cols)==1:
            continue
        y = opponent_distribution(u[...,0],rows,cols)
        x = opponent_distribution(u[...,1].T,cols,rows)
        if x is None or y is None:
            continue
        values = (u[..., 0] @ y, x @ u[..., 1])
        if max(values[0].max()-x @ values[0], values[1].max()-values[1] @ y) <= atol:
            if not any(np.allclose(x, a) and np.allclose(y, b) for a, b in candidates):
                candidates.append((x, y))
    if not candidates:
        raise RuntimeError("No validated equilibrium found at a continuation node")
    return candidates, "pure_and_mixed_support_representatives" if include_mixed else "mixed_found"


def solve(game, root, selection, tol, lookahead=None):
    table = {}
    n = len(game.actions)

    @lru_cache(None)
    def rec(state, remaining):
        if not remaining:
            return np.zeros(2)
        u = np.empty((n,n,2))
        risk = np.empty((n,n))
        for profile in game.profiles:
            child, reward, info = game.transition(state, profile)
            u[profile] = reward + game.discount * rec(child, remaining-1)
            risk[profile] = info["pressure_pa"]
        candidates, scope = stage_equilibria(u, tol)
        def stats(pair):
            weights = np.outer(*pair)
            return np.sum(weights[...,None]*u, axis=(0,1)), float(np.sum(weights*risk))
        if selection == "regulator":
            key = lambda p: (-stats(p)[1], sum(stats(p)[0]))
        elif selection == "risk" and n == 2 and len(candidates) == 2 and scope == "all_pure":
            def key(p):
                i, j = map(np.argmax, p)
                losses = (u[i,j,0]-u[1-i,j,0], u[i,j,1]-u[i,1-j,1])
                others = [tuple(map(np.argmax,q)) for q in candidates if q is not p]
                diagonal = all(a != b for a, b in zip((i,j), others[0]))
                return (float(np.prod(losses)) if diagonal and min(losses) > tol else 0., sum(stats(p)[0]))
        else:
            key = lambda p: (sum(stats(p)[0]), -stats(p)[1])
        choice = max(candidates, key=key)
        value, _ = stats(choice)
        table[state, remaining] = dict(choice=choice, equilibria=candidates, scope=scope,
                                        value=value, continuation_payoffs=u)
        return value

    def policy(state, remaining):
        depth = min(lookahead or remaining, remaining)
        rec(state, depth)
        return table[state, depth]["choice"]
    policy(root, game.horizon)
    return policy, table


def audit(game, root, policy, include_off_path, two_stage):
    """Independent Bellman evaluations of deviations against the supplied policy."""
    @lru_cache(None)
    def value(state, remaining):
        if not remaining:
            return np.zeros(2)
        prob = np.outer(*policy(state, remaining))
        result = np.zeros(2)
        for p in game.profiles:
            if prob[p]:
                child, reward, _ = game.transition(state, p)
                result += prob[p] * (reward + game.discount*value(child, remaining-1))
        return result

    @lru_cache(None)
    def best(state, remaining, player, block):
        if not block or not remaining:
            return value(state, remaining)[player]
        other = policy(state, remaining)[1-player]
        scores = []
        for a in range(len(game.actions)):
            score = 0.
            for b, weight in enumerate(other):
                if weight:
                    p = (a,b) if player == 0 else (b,a)
                    child, reward, _ = game.transition(state, p)
                    score += weight * (reward[player] + game.discount*best(child, remaining-1, player, block-1))
            scores.append(score)
        return max(scores)

    rows = []
    seen = set()
    trajectory = []
    def trace(state, remaining, probability, path, pressure, mass, welfare):
        if not remaining:
            trajectory.append(dict(path=path, probability=probability, peak_pressure_pa=pressure,
                                   mass_kg=mass, discounted_welfare=welfare))
            return
        probabilities = np.outer(*policy(state,remaining))
        for p in game.profiles:
            if probabilities[p]:
                child, _, info = game.transition(state,p)
                trace(child,remaining-1,probability*probabilities[p],path+(p,),
                      max(pressure, info["pressure_pa"]),
                      mass+info.get("mass_kg",0.),
                      welfare+game.discount**(game.horizon-remaining)*info.get("welfare",0.))
    def visit(state, remaining, on_path):
        key = (state, remaining, on_path)
        if not remaining or key in seen:
            return
        seen.add(key)
        baseline = value(state, remaining)
        row = dict(state=state, remaining=remaining, on_path=on_path, value=baseline,
                   one_shot=[max(0., best(state, remaining, i, 1)-baseline[i]) for i in range(2)])
        if two_stage:
            row["two_stage"] = [max(0.,best(state,remaining,i,2)-baseline[i]) for i in range(2)]
        rows.append(row)
        prob = np.outer(*policy(state, remaining))
        for p in game.profiles:
            supported = bool(prob[p] > 0)
            if include_off_path or supported:
                child, _, _ = game.transition(state, p)
                visit(child, remaining-1, on_path and supported)
    visit(root, game.horizon, True)
    trace(root,game.horizon,1.,(),-float("inf"),0.,0.)
    return dict(root_payoff=value(root,game.horizon),
                maximum_one_shot=max(max(r["one_shot"]) for r in rows),
                maximum_on_path=max(max(r["one_shot"]) for r in rows if r["on_path"]),
                maximum_two_stage=max(max(r["two_stage"]) for r in rows) if two_stage else None,
                states=rows, trajectories=trajectory)


def compact_reference():
    """An injection game with a persistent high-pressure state and rising credit."""
    def transition(state, profile):
        stage, high = state
        following = (stage+1, high or sum(profile)==2)
        credit = (0.2,1.,2.)[stage] if not high else 0.
        reward = np.asarray(profile)*credit
        return following, reward, {"pressure_pa": (6. if following[1] else 2.)*1e6,
                                    "welfare": float(reward.sum()), "mass_kg": sum(profile)}
    return FiniteGame([0,1], transition, 3, .95), (0,False)


def open_loop(game, root, tol):
    schedules = list(itertools.product(range(len(game.actions)), repeat=game.horizon))
    u = np.zeros((len(schedules),len(schedules),2))
    for i,j in np.ndindex(u.shape[:-1]):
        state = root
        for t,p in enumerate(zip(schedules[i],schedules[j])):
            state, reward, _ = game.transition(state,p)
            u[i,j] += game.discount**t*reward
    pure, strict, regret = equilibria(u,tol)
    best = max(pure, key=lambda p: sum(u[p])) if pure else tuple(np.unravel_index(regret.argmin(), regret.shape))
    eye = np.eye(len(game.actions))
    def policy(state, remaining):
        stage = game.horizon-remaining
        return eye[schedules[best[0]][stage]], eye[schedules[best[1]][stage]]
    return policy, dict(pure_schedules=[(schedules[i], schedules[j]) for i,j in pure],
                        strict_count=len(strict), chosen=(schedules[best[0]],schedules[best[1]]),
                        schedule_game_regret=float(regret[best]))
