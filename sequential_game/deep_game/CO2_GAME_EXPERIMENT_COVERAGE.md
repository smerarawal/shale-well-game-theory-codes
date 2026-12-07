# CO₂ equilibrium and institutions experiment ledger

The numbering follows the supplied 59-item menu. **Run** means evidence exists in an archive or local analysis. **Runnable** means code exists and the named project inputs or GPU/CPU run still need to be applied. **Design** means the experiment requires a new model, assumptions, data or implementation. Existing cap, liability, cost and reward values are illustrative model settings. At the current stage, all final pressure and payoff conclusions use simulator outcomes. Gate-only screening has not earned a role. Challenging and Upper Ness are useful as separately labeled stress cohorts with full solver verification. They cannot be used to infer a probability of field failure.

## A. Baseline and certification

| # | Experiment | Status and required work |
|---|---|---|
| 1 | Nash vs cooperation, scaling | **Run** on 259 solver tables through eight operators. New suite gives best and worst Nash own-game welfare gaps. Comparisons across N need matched geology and game settings because N=8 has only 3 cases. |
| 2 | Oracle, learning and prior information | **Design.** Need a common geology prior, pressure observation likelihood, policy information sets and paired full-information benchmark. |
| 3 | Horizon and lookahead | **Runnable.** New reservoir notebook compares myopic, two-stage lookahead, exact three-stage and six-stage feedback. Run on project geologies and compare on the same action menu when claiming horizon effects. |
| 4 | Certification | **Run/Runnable.** Exact static deviations and compact backward induction ran. Solver three-stage checks all declared reachable histories; six-stage one-shot and block deviations are restricted diagnostics. |

## B. Equilibrium structure and learning

| # | Experiment | Status and required work |
|---|---|---|
| 5 | Multiplicity, anarchy and stability | **Run.** All pure equilibria and additive gaps from coordinated resource welfare. Anarchy compares the worst equilibrium; stability compares the best. Prefer gaps when welfare is zero or negative. |
| 6 | Strict versus weak, payoff ties | **Run.** Strict counts, weak profiles and ties at maximum observed delivery in the prior audit. |
| 7 | Dynamics, cycles and ties | **Run.** Exact cyclic and synchronous inertia basins from every profile; paired sampled random update orders with keep-current and random ties in the extended suite. Record first Nash hit, ending at Nash and movement after a hit separately. |
| 8 | Potential and supermodularity | **Run.** Exact-potential circulation, strict-improvement graph and increasing differences on the ordered rate menu. The site labels are unordered and omitted from the supermodularity test. Conditions apply to the fitted finite static games. |
| 9 | Mixed Nash, CE, CCE | **Run/Runnable.** CE and CCE solved in the original 259-case suite. Extended notebook recomputes welfare-maximizing CE/CCE and finds validated two-player mixed support representatives. Degenerate continuums and mixed Nash at 4/8 players remain open. |
| 10 | Selection | **Run/Runnable.** Welfare, private payoff, Pareto and pressure-focal rankings implemented; risk dominance applies only when the canonical strict 2×2 coordination criterion is valid. Selection sensitivity in full solver dynamic games needs the new run. |
| 11 | Equilibrium stability under surrogate error | **Runnable.** Requires matched surrogate payoff tensors on the exact archived case IDs. An estimate of uniform payoff error δ implies a bound of 2δ on solver deviation gain for an exact surrogate Nash on that finite menu. Current top-3 results are planner ranking, not equilibrium agreement. |
| 12 | Trembles | **Run.** Finite independent uniform action-noise stress at 1%, 5% and 10%. Retained profiles under this specific perturbation are a sensitivity check; formal trembling-hand perfection would need a vanishing sequence of general completely mixed perturbations. |
| 13 | Fictitious play / no-regret | **Run.** Two-/four-player archived tables, both learners, empirical welfare and CCE deviation gap versus iteration. Individual actions may keep changing. MARL deferred at the user's request. |
| 14 | Subgame perfection | **Run/Runnable.** Compact exact off-path checks ran. The project-geology three-stage run is next; six-stage on-path checks support only the tested deviations. |
| 15 | Commitment and order | **Run/Runnable.** Both leader orders, optimistic and pessimistic follower tie rules on the two-player solver tables. Full sequential move order inside reservoir feedback is a later extension. |

## C. Economics

| # | Experiment | Status and required work |
|---|---|---|
| 16 | Per-tonne economics | **Design.** Pick defensible site- and scope-matched credit, power, transport and cost inputs. Separate fixed, variable and transfer items and annualize consistently. |
| 17 | Operator heterogeneity | **Run/Design.** Cost ordering sensitivity exists and often changed no equilibria in the small menu. Discount rates, acreage, operator-specific costs and calibration remain. |
| 18 | Real options | **Design after placement.** Needs persistent leases, drilling/lead times and costs, and a monitoring value or waiting-cost assumption. |
| 19 | Risk attitudes | **Run.** Mean and lower-tail CVaR variants had identical pure sets in the original suite. Add meaningful geology probability and more diverse outcomes before generalizing. |
| 20 | Liability / financial assurance | **Run/Design.** Refundable bond sensitivity exists. Leakage, post-closure obligations, insurance and liability transfer need damage scenarios beyond the 180-day solver. |
| 21 | Price vs quantity under uncertainty | **Design.** Compare matched expected stringency with reported welfare and risk under uncertainty in marginal damage and storage cost. |
| 22 | Credit and policy uncertainty | **Design.** Declare price paths/probabilities and when players observe them. |
| 23 | Infrastructure cost sharing | **Design.** Add fixed and capacity costs and a coalition-specific access rule. Compute Shapley/nucleolus only after the coalition value is defined. |

## D. Institutions

| # | Experiment | Status and required work |
|---|---|---|
| 24 | Caps and allocation | **Run/Runnable.** Capacity and dispatch sweep already run; pro-rata, grandfathered and pay-as-bid solver code exists. First-come needs an explicit arrival order and timing. |
| 25 | Marginal pressure charge | **Run/Runnable.** Static first tested implementing charge and exclusive implementation reported per case; simulator charge feedback arms ready. These values are uncalibrated. |
| 26 | Tradable permits | **Design.** Specify endowments, clearing, enforcement, transaction costs and pressure constraints after trade. |
| 27 | Hard, soft, chance caps | **Run/Design.** Robust hard cap, soft damage and exploratory screening comparisons exist. Need probabilistic geology model, risk tolerance and independent calibration for a chance constraint. |
| 28 | Regulator as leader | **Design.** Player Stackelberg sweep is implemented. Regulator leader requires credible policy commitment, explicit objective and equilibrium selection at each policy level. |
| 29 | Fairness | **Runnable.** Existing allocation runner reports per-operator surplus and a mass fairness/welfare frontier. Quarterly monetary fairness or heterogeneous outside options need a defined payoff ledger. |
| 30 | Inspection game | **Design.** Needs misreport choices, detection likelihood, audit cost and modeled penalties. |
| 31 | Monitoring and sharing | **Design.** Need a measurement model, access/privacy rules, and observation costs. |

## E. Placement and control

| # | Experiment | Status and required work |
|---|---|---|
| 32 | Siting equilibria | **Run.** Synthetic exact one-stage placement pilot through eight operators; add paired same-geology baselines and welfare gaps. |
| 33 | Four-way placement × control | **Runnable next phase.** Paired fixed/selectable sites × fixed/optimized rates, geology bootstrap and interaction in existing placement runner. |
| 34 | Sequential siting and leases | **Design.** Needs timing, area rights and common boundary assumptions. |
| 35 | Siting under uncertainty | **Runnable pilot/Design.** Cross-geology transfer with rates reoptimized exists. Prior-weighted decision value requires a justified geology distribution. |
| 36 | Monitoring placement EVSI | **Design.** Specify feasible sensor sites, observations, noise and costs; estimate posterior decision values. |
| 37 | Number and timing of wells | **Design.** Expand candidate and completion menu. Report matched physical and financial increments. |
| 38 | Heuristic comparison | **Runnable.** Highest permeability with spacing tie-break in paired placement runner. |

## F. Cooperation

| # | Experiment | Status and required work |
|---|---|---|
| 39 | Shapley, core, nucleolus and bargaining | **Design for CO₂.** Earlier water project has coalition diagnostics. Define CO₂ coalition rights, outsider response and disagreement payoff first. |
| 40 | Coalition formation under externalities | **Design.** Define partition payoff with outsider responses and compare stability concepts. |
| 41 | Side payments and bargaining | **Design.** Define outside option, costs of transfer and enforcement. |
| 42 | Entry and late movers | **Design.** Requires entry costs, capacity and pressure stock available at each entry time. |
| 43 | Repeated-game cooperation | **Design.** Compute discount thresholds for a declared stage game and punishment; evolving reservoir stocks require a dynamic extension. |

## G. Information and uncertainty

| # | Experiment | Status and required work |
|---|---|---|
| 44 | Learn geology from pressure | **Design.** Calibrated or declared synthetic sensor likelihood and prior before posterior comparison. |
| 45 | Public vs private observations | **Design.** Define operator-specific information histories and strategically withheld messages. |
| 46 | Robust equilibrium | **Design.** Separate hard cap across scenarios (already tested) from maxmin expected payoffs over an ambiguity set. |
| 47 | Surrogate error as noise | **Runnable/Design.** Matched model-error Nash audit exists; correlated state/geology perturbation model still needs fit and validation. |
| 48 | Adaptive regulation | **Design.** Specify measurement and adaptive rule, then compare under fixed common realizations. |

## H. Safety and risk

| # | Experiment | Status and required work |
|---|---|---|
| 49 | Tail risk, Nash vs cooperation | **Run/Runnable.** Extended suite reports worst Nash exceedance fraction across named geology rows; dynamic module reports path breach probability over modeled policy randomness, conditional on a geology. These are distinct quantities. |
| 50 | Price of safety | **Runnable.** Archived robust hard-cap welfare cost is computed. The gate margin/welfare curve needs matched surrogate tables. An economic currency claim needs calibration. |
| 51 | Shared shutdown | **Design.** Encode automatic shutdown state, duration, restart criteria and who pays. |
| 52 | Operational stress | **Run/Design.** High-pressure stress geologies and menus tested. Rate shocks and unplanned outages need defined counterfactual paths. |

## I. Scaling and methodology

| # | Experiment | Status and required work |
|---|---|---|
| 53 | Surrogate in the loop | **Run/Runnable.** Actual Top-3 search made 108 vs 324 full-menu solver calls and matched 36/36 two-operator reference actions. Whole-game Nash needs a separate matched payoff comparison and complete deviation checks within its menu. |
| 54 | Predictive error vs decision error | **Partial.** The physics/refinement comparison shows large pressure error reductions with unchanged Top-3 choices. Need larger paired model rankings and uncertainty across geologies. |
| 55 | Scale beyond eight | **Design.** The archived eight-operator coverage is three cases. Match inputs before adding approximate mean-field scaling. |
| 56 | Sensitivity | **Run/Runnable.** Capacity, damage and dispatch arms exist, and horizon/selection are in the dynamic notebook. Add matched action granularity, annual discount, and prespecified payoff sweeps before a global sensitivity claim. |
| 57 | Cohorts and shift | **Run.** Retrospective cohorts and separate Upper Ness stress assessments exist. Need fresh matched geological validation. |
| 58 | Multi-year | **Design.** The modeled horizon is 180 days. Validate dynamics and physical assumptions for additional years first. |
| 59 | Continuous actions and siting | **Design after placement.** Define feasible controls and constrained search. A refined finite menu supplies a comparison, not a continuous certificate. |

### Execution sequence

1. **Game now:** run the extended static equilibrium notebook (mixed/CE/CCE, learning, convergence) and the deep game dynamic notebook (solver feedback, deviations, institution comparisons). These use different evidence. Report them together without pooling.
2. **Placement next:** paired site/control comparison and siting incentives. Add timing or uncertain geology only when the basic site comparison is matched.
3. **Broader retest:** same surge/cap scenario and matched geologies, across operator and well counts. Record actual shortlist calls, verification time, full-menu reference on tractable cases, and complete unilateral deviations wherever claiming equilibrium.
4. **Extensions:** specify economic, information and institutional assumptions before running a second round. Keep modeled scenario results separate from calibrated forecasts. RL remains deferred.
