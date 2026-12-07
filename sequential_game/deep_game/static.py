"""Finite-game diagnostics for the saved CO2 payoff tables."""
import itertools
import numpy as np


def deviations(u):
    return np.stack([u[..., i].max(axis=i, keepdims=True) - u[..., i]
                     for i in range(u.shape[-1])], axis=-1)


def exact_potential_error(u):
    """Maximum absolute four-cycle circulation on the unilateral-action graph."""
    error = 0.0
    for i, j in itertools.combinations(range(u.shape[-1]), 2):
        v = u[..., i] - u[..., j]
        # Differences against action zero on each axis give every anchored rectangle.
        anchored = v - np.take(v, [0], axis=i) - np.take(v, [0], axis=j)
        anchored += np.take(np.take(v, [0], axis=i), [0], axis=j)
        error = max(error, float(np.max(np.abs(anchored))))
    return error


def dominance(u, tol):
    result = []
    for i in range(u.shape[-1]):
        values = np.moveaxis(u[..., i], i, 0).reshape(u.shape[i], -1)
        for a, b in itertools.permutations(range(len(values)), 2):
            delta = values[b] - values[a]
            if np.min(delta) >= -tol and np.max(delta) > tol:
                result.append(dict(player=i, action=a, dominated_by=b,
                                   strict=bool(np.min(delta) > tol)))
    return result


def strict_improvement_graph(u, tol):
    """Acyclicity tests the finite improvement property for strict deviations."""
    shape = u.shape[:-1]
    ids = np.arange(np.prod(shape)).reshape(shape)
    edges = [[] for _ in range(ids.size)]
    indegree = np.zeros(ids.size,dtype=int)
    for p in np.ndindex(shape):
        origin = ids[p]
        for i in range(len(shape)):
            for action in range(shape[i]):
                target = p[:i]+(action,)+p[i+1:]
                if u[target+(i,)] > u[p+(i,)]+tol:
                    edges[origin].append(ids[target])
                    indegree[ids[target]] += 1
    queue = list(np.flatnonzero(indegree==0))
    visited = 0
    for current in queue:
        visited += 1
        for target in edges[current]:
            indegree[target] -= 1
            if indegree[target]==0:
                queue.append(target)
    return dict(acyclic=visited==ids.size, edges=sum(map(len,edges)))


def plateau(case, u, pure, tol):
    delivered = np.asarray(case["pipeline_delivery_geologies_kg"],dtype=float).sum(axis=-1)
    top_delivery = np.all(np.isclose(delivered,delivered.reshape(len(delivered),-1).max(axis=1)
                                     .reshape((-1,)+(1,)*(u.ndim-1)),rtol=0.,atol=tol),axis=0)
    profiles_with_tied_best_response = np.zeros(u.shape[:-1],dtype=bool)
    for i in range(u.shape[-1]):
        values = u[...,i]
        best = values >= values.max(axis=i,keepdims=True)-tol
        profiles_with_tied_best_response |= best & (best.sum(axis=i,keepdims=True)>1)
    return dict(at_max_observed_delivery=int(top_delivery.sum()),
                pure_at_max_observed_delivery=sum(bool(top_delivery[p]) for p in pure),
                pure_with_tied_best_response=sum(bool(profiles_with_tied_best_response[p]) for p in pure),
                pure_with_tie_at_max_delivery=sum(bool(top_delivery[p] and profiles_with_tied_best_response[p])
                                                    for p in pure))


def equilibria(u, tol):
    regret = deviations(u).max(axis=-1)
    pure = [tuple(p) for p in np.argwhere(regret <= tol)]
    strict = []
    for profile in pure:
        if all(u[profile + (i,)] - u[profile[:i] + (a,) + profile[i+1:] + (i,)] > tol
               for i in range(u.shape[-1]) for a in range(u.shape[i]) if a != profile[i]):
            strict.append(profile)
    return pure, strict, regret


def response_experiment(u, starts, max_updates, tol, seed, rule):
    """Cyclic player order. Evaluate arrival and stability as separate events."""
    shape = u.shape[:-1]
    pure, _, regret = equilibria(u, tol)
    eq = set(pure)
    best = {}
    for p in np.ndindex(shape):
        for i in range(len(shape)):
            scores = u[p[:i] + (slice(None),) + p[i+1:] + (i,)]
            best[p, i] = np.flatnonzero(scores >= scores.max() - tol)
    rows = []
    for trial, start in enumerate(starts):
        rng = np.random.default_rng(np.random.SeedSequence([seed, trial]))
        p = tuple(start)
        seen = {}
        changes = 0
        first = None
        winner = None
        first_equilibrium = None
        cycle = None
        left_equilibrium_set = False
        for t in range(max_updates + 1):
            i = t % len(shape)
            if p in eq and first is None:
                first, first_equilibrium = t, p
            if first is not None and p not in eq:
                left_equilibrium_set = True
            if p in eq and (rule == "inertial" or
                            all(len(best[p, j]) == 1 for j in range(len(shape)))):
                status, winner = "absorbed", p
                break
            if t == max_updates:
                status = "timeout"
                break
            key = (p, i)
            if rule == "inertial" and key in seen:
                status, cycle = "cycle", t - seen[key]
                break
            seen.setdefault(key, t)
            choices = best[p, i]
            # Consume the same number of draws per update across rules.
            draw = rng.random()
            a = p[i] if rule == "inertial" and p[i] in choices else int(choices[int(draw * len(choices))])
            changes += a != p[i]
            p = p[:i] + (a,) + p[i+1:]
        rows.append(dict(rule=rule, trial=trial, start=tuple(start), status=status,
                         first_equilibrium_update=first, first_equilibrium=first_equilibrium,
                         absorbing_equilibrium=winner, end=p, updates=t, changes=changes,
                         ended_at_equilibrium=p in eq, left_equilibrium_set=left_equilibrium_set,
                         terminal_regret=float(regret[p]), cycle_length=cycle))
    return rows


def correlation_lp(u, welfare, coarse=False):
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix
    n = u.shape[-1]
    shape = u.shape[:-1]
    profiles = np.indices(shape).reshape(n, -1)
    rows = []
    for i, count in enumerate(shape):
        base = u[..., i].ravel()
        for target in range(count):
            switched = profiles.copy()
            switched[i] = target
            gain = u[tuple(switched) + (i,)] - base
            if coarse:
                rows.append(gain)
            else:
                rows.extend(gain * (profiles[i] == source) for source in range(count)
                            if source != target)
    constraints = csr_matrix(np.asarray(rows).reshape(-1, welfare.size))
    solution = linprog(-welfare.ravel(), A_ub=constraints, b_ub=np.zeros(len(rows)),
                       A_eq=np.ones((1, welfare.size)), b_eq=[1], bounds=(0, None), method="highs")
    if not solution.success:
        raise RuntimeError(solution.message)
    return dict(welfare=float(-solution.fun), max_deviation=max(0., float(np.max(
                    constraints @ solution.x, initial=0.))),
                support=[dict(profile=np.unravel_index(k, shape), probability=float(solution.x[k]))
                         for k in np.flatnonzero(solution.x > 1e-10)])


def selection(u, pure, welfare, pressure, tol):
    if not pure:
        return {}
    picks = dict(resource_welfare=max(pure, key=lambda p: (welfare[p], -pressure[p])),
                 regulator_focal=min(pure, key=lambda p: (pressure[p], -welfare[p])),
                 payoff_sum=max(pure, key=lambda p: (sum(u[p]), welfare[p])))
    picks["pareto_undominated"] = [p for p in pure if not any(
        np.all(u[q] >= u[p] - tol) and np.any(u[q] > u[p] + tol) for q in pure)]
    # The loss-product criterion used here applies only to the canonical
    # two-by-two coordination game with two strict diagonal equilibria.
    if u.shape == (2, 2, 2) and len(pure) == 2 and all(x != y for x, y in zip(*pure)):
        products = {p: (u[p + (0,)] - u[1-p[0], p[1], 0]) *
                       (u[p + (1,)] - u[p[0], 1-p[1], 1]) for p in pure}
        if min(products.values()) > tol**2:
            best = max(products.values())
            picks["risk_dominant"] = [p for p in pure if abs(products[p] - best) <= tol]
    return picks


def compare_models(solver, surrogate, tol):
    predicted, _, _ = equilibria(surrogate, tol)
    truth, _, regret = equilibria(solver, tol)
    error = float(np.max(np.abs(solver - surrogate)))
    hits = len(set(predicted) & set(truth))
    return dict(uniform_payoff_error=error, solver_equilibria=len(truth),
                surrogate_equilibria=len(predicted), common=hits,
                solver_nash_among_predictions=hits / len(predicted) if predicted else None,
                fraction_all_profiles_epsilon=float(np.mean(regret <= error+tol)),
                fraction_predicted_epsilon=float(np.mean([regret[p] <= error+tol for p in predicted])) if predicted else None,
                fraction_predicted_at_2epsilon=float(np.mean([regret[p] <= 2*error+tol for p in predicted])) if predicted else None,
                solver_regret_of_predictions=[dict(profile=p, regret=float(regret[p])) for p in predicted])


def institutions(case, u, welfare, pressure, tol, factors):
    """Ex-post payoff schedules on fixed physical profile tables."""
    cap = case["key"]["pressure_cap_pa"]
    p_geo = np.asarray(case["pressure_geologies_pa"])
    harm = np.mean((np.maximum(p_geo-cap, 0)/1e6)**2, axis=0)
    feasible = pressure <= cap
    unconstrained = float(welfare.max())
    constrained = float(welfare[feasible].max()) if feasible.any() else None
    target = {tuple(p) for p in np.argwhere(np.abs(welfare-unconstrained) <= tol)}
    charges = np.zeros_like(u)
    for i in range(u.shape[-1]):
        # Action 0 is the documented out/no-well action.
        charges[..., i] = harm - np.take(harm, [0], axis=i)
    rows = []
    for factor in factors:
        charged = u - factor * charges
        pure, _, _ = equilibria(charged, tol)
        rows.append(dict(charge_per_mpa_squared=factor, equilibria=len(pure),
                         planner_implemented=bool(set(pure) & target),
                         planner_only=bool(pure and set(pure) <= target),
                         equilibrium_outcomes=[dict(profile=p, welfare=float(welfare[p]),
                             pressure_pa=float(pressure[p]), private_payoffs=charged[p],
                             transfer_to_regulator=float((factor*charges[p]).sum()),
                             revenue_by_operator=factor*charges[p]) for p in pure]))
    return dict(hard_cap_welfare=constrained, hard_cap_opportunity_cost=(
        unconstrained-constrained if constrained is not None else None), price_sweep=rows)


def allocation_comparison(case, tol):
    """Match dispatch regimes upstream in the solver. Here compare their outcome frontiers."""
    u = np.asarray(case["expected_payoffs"])
    pressure = np.max(case["pressure_geologies_pa"], axis=0)
    mass = np.asarray(case["injected_geologies_kg"]).mean(axis=0)
    welfare = np.asarray(case["expected_resource_welfare"])
    pure, _, _ = equilibria(u, tol)
    outcomes = []
    for p in pure:
        x = mass[p]
        jain = float(x.sum()**2/(len(x)*np.dot(x,x))) if np.dot(x,x) else None
        outcomes.append(dict(profile=p, welfare=float(welfare[p]), pressure_pa=float(pressure[p]),
                             injected_kg=x, jain=jain, payoff=u[p]))
    return outcomes
