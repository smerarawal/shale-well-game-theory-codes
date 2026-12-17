import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const templatePath = path.join(here, "CO2_MULTI_OPERATOR_WELL_GEOLOGY_RETEST_KAGGLE.ipynb");
const outputPath = path.join(here, "CO2_ADAPTIVE_SOLVER_TRIGGERS_KAGGLE.ipynb");
const sourceFiles = {
  "decision.py": path.join(here, "decision.py"),
  "adaptive_policy.py": path.join(here, "adaptive_policy.py"),
  "shortlist.py": path.join(here, "shortlist.py"),
  "retest.py": path.join(here, "retest.py"),
  "co2_xz_solver.py": path.join(here, "..", "co2_xz_solver.py"),
};
const notebook = JSON.parse(fs.readFileSync(templatePath, "utf8"));

function sourceLines(text) {
  const parts = text.match(/.*(?:\n|$)/g)?.filter(Boolean) ?? [text];
  return parts;
}

function replaceSource(cellIndex, text) {
  notebook.cells[cellIndex].source = sourceLines(text);
  if (notebook.cells[cellIndex].cell_type === "code") {
    notebook.cells[cellIndex].outputs = [];
    notebook.cells[cellIndex].execution_count = null;
  }
}

replaceSource(0, `# Surrogate-first adaptive solver audit

Calibrate pressure intervals on validation geologies, then test the frozen policy on separate test geologies. The full simulator runs as an offline reference on each tested state; it does not make the adaptive policy call the solver for every action. Adaptive calls are counted only for actions that the policy would check.

The policy accepts clear supported decisions from the surrogate and calibrated bounds. For uncertain cases it checks only actions that could change feasibility or payoff, escalating past a small first-pass budget only while uncertainty remains. A hard-budget stop is explicitly uncertified. This is a six-stage (180-day) empirical audit, not a physical safety certification.`);

const originalSetup = notebook.cells[2].source;
let setupText = Array.isArray(originalSetup) ? originalSetup.join("\n") : originalSetup;
setupText = setupText.replace(
`preferred = [p for p in data_candidates if p.name == 'co2_multiwell_v1']
if len(preferred) == 1:
    DATA_DIR = preferred[0]
elif len(data_candidates) == 1:
    DATA_DIR = data_candidates[0]
else:
    print('Matching aggregate-well CO2 datasets:')
    for p in data_candidates:
        print(' -', p)
    raise RuntimeError('Attach one matching co2_multiwell_v1 dataset.')`,
`fresh_candidates = []
for p in data_candidates:
    try:
        meta = json.loads((p / 'dataset_config.json').read_text(encoding='utf-8'))
        if int(meta.get('fresh_test_geologies', {}).get('geologies_per_cohort', 0)) >= 30:
            fresh_candidates.append(p)
    except Exception:
        pass
if len(fresh_candidates) == 1:
    DATA_DIR = fresh_candidates[0]
elif len(fresh_candidates) > 1:
    raise RuntimeError(f'Attach only one fresh-geology dataset; found {fresh_candidates}')
else:
    preferred = [p for p in data_candidates if p.name == 'co2_multiwell_v1']
    if len(preferred) == 1:
        DATA_DIR = preferred[0]
    elif len(data_candidates) == 1:
        DATA_DIR = data_candidates[0]
    else:
        print('Matching aggregate-well CO2 datasets:')
        for p in data_candidates:
            print(' -', p)
        raise RuntimeError('Attach the fresh-geology dataset output from CO2_FRESH_GEOLOGY_BUILD_KAGGLE.ipynb.')`);
replaceSource(2, setupText);

replaceSource(1, `from pathlib import Path

COHORTS_TO_TEST = ["friendly", "intermediate", "challenging", "tarbert", "upper_ness"]
CALIBRATION_GEOLOGIES_PER_COHORT = 10
TEST_GEOLOGIES_PER_COHORT = 30  # target for 90% coverage with 95% one-sided confidence if no failures
CALIBRATION_ALPHA = 0.10
MIN_CALIBRATION_GEOLOGIES = 9
OPERATOR_COUNTS = [2, 4, 8]
WELLS_PER_OPERATOR = [1, 2]
MAX_TOTAL_WELLS = 8
LAYOUTS = ["spread", "clustered"]
STAGES = 6  # six 30-day stages; 180-day rollout
TOP_K = 3
CAP_MPA = 5.0
DAMAGE_PER_MPA2 = 1.0
ADAPTIVE_FIRST_PASS_FRACTION = 0.15
ADAPTIVE_MIN_FIRST_PASS_CALLS = 2
ADAPTIVE_HARD_TOTAL_FRACTION = None  # None: continue only decision-critical checks until resolved
PRESSURE_TIE_TOLERANCE_MPA = 0.05
MAX_PRESSURE_TIE_CHECKS = 256  # exact solver resolves every material equal-payoff pressure tie
POSITIVE_RATE_FRACTION = 0.5
SHARED_PIPELINE_RATE_MULTIPLE = 2.0
INFERENCE_BATCH = 32
ADAPTIVE_AUDIT_OUT = Path("/kaggle/working/co2_adaptive_solver_audit")
RESUME_SAVED_HELDOUT = True  # auto-import saved action menus from an attached partial-output dataset
TOTAL_RUN_BUDGET_HOURS = 10.5  # leave 90 minutes before Kaggle's 12-hour ceiling for packaging

CALIBRATION_CALLS_UPPER = len(COHORTS_TO_TEST) * CALIBRATION_GEOLOGIES_PER_COHORT * (2**8) * STAGES
TEST_PROFILE_CALLS_PER_GEOLOGY = STAGES * len(LAYOUTS) * sum(
    2**n for n in OPERATOR_COUNTS for w in WELLS_PER_OPERATOR if n*w <= MAX_TOTAL_WELLS)
TEST_CALLS_UPPER = len(COHORTS_TO_TEST) * TEST_GEOLOGIES_PER_COHORT * TEST_PROFILE_CALLS_PER_GEOLOGY
print(f"Upper-bound exhaustive reference calls: {CALIBRATION_CALLS_UPPER + TEST_CALLS_UPPER:,} "
      f"plus Top-{TOP_K} replay calls. With 30 test geologies per cohort and six stages, "
      f"this notebook caps the complete run at {TOTAL_RUN_BUDGET_HOURS:g} hours to leave time before Kaggle's hard timeout. "
      f"A matching saved six-stage validation calibration is reused automatically; pending cases run n=2, then n=4, then n=8.")`);

const sources = Object.fromEntries(Object.entries(sourceFiles).map(([name, sourcePath]) => [
  name,
  fs.readFileSync(sourcePath, "utf8").replace(/\r\n/g, "\n"),
]));
replaceSource(3, `# Keep the Kaggle run self-contained: embed the exact audited source files.
SOURCES = ${JSON.stringify(sources)}
for name, source in SOURCES.items():
    (SEQ / name).write_text(source, encoding="utf-8")
print("Embedded adaptive sources:", ", ".join(SOURCES))

BASE_FOLDER = "co2_multiwell_full_unroll6_baseline"
checkpoint_folders = [p for p in INPUT_ROOT.rglob(BASE_FOLDER) if p.is_dir() and
    all((p / f"co2_ccs_gnn_s{seed}.pt").is_file() for seed in (0, 1, 2))]
preferred = [p for p in checkpoint_folders if "hybrids-surrogate-run" in str(p)]
checkpoint_folders = preferred or checkpoint_folders
if len(checkpoint_folders) != 1:
    print("Complete full-unroll-six baseline checkpoint folders:")
    for path in checkpoint_folders:
        print(" -", path)
    raise RuntimeError("Attach exactly one hybrids-surrogate-run version with all three baseline seeds.")

members = []
checkpoint_hashes = []
for seed in (0, 1, 2):
    checkpoint = checkpoint_folders[0] / f"co2_ccs_gnn_s{seed}.pt"
    blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if (blob.get("backbone") != "ccs_gnn" or int(blob.get("seed", -1)) != seed
            or blob.get("well_input_mode") != "aggregate_well_map_v1"
            or int(blob.get("args", {}).get("rollout_unroll", -1)) != 6):
        raise ValueError(f"Unexpected baseline checkpoint metadata: {checkpoint}")
    stats = {key: np.asarray(value, dtype=np.float32) for key, value in blob["stats"].items()}
    model = tr.make_model("ccs_gnn", blob["width"]).to(DEVICE)
    model.load_state_dict(blob["state_dict"], strict=True)
    model.eval()
    members.append(dict(model=model, stats=stats, rate_scale=float(blob["rate_scale"]), path=checkpoint))
    with checkpoint.open("rb") as stream:
        checkpoint_hashes.append({"path": str(checkpoint),
                                  "sha256": hashlib.file_digest(stream, "sha256").hexdigest()})
print("Loaded baseline CCS-GNN seeds: 0, 1, 2")
print("Checkpoint source:", checkpoint_folders[0])
ADAPTIVE_AUDIT_OUT.mkdir(parents=True, exist_ok=True)
(ADAPTIVE_AUDIT_OUT / "input_hashes.json").write_text(json.dumps({
    "dataset_config_sha256": hashlib.sha256((DATA_DIR / "dataset_config.json").read_bytes()).hexdigest(),
    "checkpoints": checkpoint_hashes,
    "surrogate": "three-seed full-unroll-six CCS-GNN baseline",
}, indent=2), encoding="utf-8")`);

replaceSource(4, `# Small deterministic checks run before the expensive solver study.
from adaptive_policy import PressureMargins, adaptive_decide, fit_pressure_margins
from decision import SolverOutcome

cal_rows = [dict(cohort="smoke", geology=g, actual_peak_pa=1e6 + g*1000,
                 predicted_peak_pa=1e6, ensemble_spread_pa=100_000) for g in range(10)]
cal = fit_pressure_margins(cal_rows, alpha=0.10, minimum_geologies=9)
assert cal["smoke"].calibration_geologies == 10 and np.isfinite(cal["smoke"].q_above)

smoke_margins = PressureMargins("smoke", 1.0, 1.0, 10,
    "smoke_validation", 0.10, 10_000.0)
smoke_outcomes = {0:SolverOutcome(1.0e6,10.0), 1:SolverOutcome(5.1e6,20.0),
                  2:SolverOutcome(2.0e6,2.0)}
smoke_checked = []
smoke = adaptive_decide([0,1,2], 1, 5e6, {0:10.,1:20.,2:2.},
    {0:1e6,1:4.9e6,2:2e6}, {0:0.,1:200_000.,2:0.}, smoke_margins,
    lambda a:(smoke_checked.append(a) or smoke_outcomes[a]))
assert smoke.selected == 0 and set(smoke_checked) == {0,1}
assert "calibrated_pressure_interval_overlaps_cap" in dict(smoke.trigger_by_action)[1]
clear_checked = []
clear = adaptive_decide([0,1,2], 1, 5e6, {0:10.,1:8.,2:3.},
    {0:2e6,1:2.5e6,2:1e6}, {0:0.,1:0.,2:0.}, smoke_margins,
    lambda a:(clear_checked.append(a) or smoke_outcomes[a]))
assert clear.selected == 0 and clear.certified and clear_checked == []
ood_checked = []
ood_outcomes = {0:SolverOutcome(6e6,20.),1:SolverOutcome(4e6,10.),
                2:SolverOutcome(3e6,2.),3:SolverOutcome(2e6,1.)}
ood = adaptive_decide([0,1,2,3], 1, 5e6, {0:20.,1:10.,2:2.,3:1.},
    {0:1e6,1:2e6,2:3e6,3:4e6}, {i:0. for i in range(4)}, smoke_margins,
    lambda a:(ood_checked.append(a) or ood_outcomes[a]),
    out_of_support=True, max_solver_calls=1)
assert ood.selected == 1 and ood.certified and ood_checked == [0,1]
assert ood.escalated == (1,) and not ood.full_menu
hard_limited = adaptive_decide([0,1,2,3], 1, 5e6, {0:10.,1:20.,2:2.,3:1.}, {0:4e6,1:4e6,2:3e6,3:2e6}, {i:0. for i in range(4)}, smoke_margins, lambda a:SolverOutcome(6e6 if a == 1 else 4e6, {0:10.,1:20.,2:2.,3:1.}[a]), out_of_support=True, max_solver_calls=1, max_total_solver_calls=1)
assert hard_limited.selected is None and not hard_limited.certified
assert hard_limited.solver_budget_exhausted
full_checked = []
forced = adaptive_decide([0,1,2], 1, 5e6, {0:10.,1:20.,2:2.},
    {0:1e6,1:4.9e6,2:2e6}, {0:0.,1:200_000.,2:0.}, smoke_margins,
    lambda a:(full_checked.append(a) or smoke_outcomes[a]), force_full=True,
    force_full_reason="test_out_of_domain")
assert forced.full_menu and set(full_checked) == {0,1,2}
from retest import predicted_successor_state
state_fields = ("p_pa", "sg_mobile", "sg_trapped", "sg_max", "c_dissolved_kg_m3")
smoke_previous_state = {key:np.zeros((2,2),dtype=np.float32) for key in state_fields}
smoke_previous_state.update(time_s=30.0, injected_co2_kg=4.0)
smoke_predicted_fields = {key:np.zeros((1,2,2),dtype=np.float32) for key in state_fields}
smoke_successor = predicted_successor_state(smoke_predicted_fields, 0,
    smoke_previous_state, 60.0, 2.5)
assert smoke_successor["time_s"] == 90.0 and smoke_successor["injected_co2_kg"] == 6.5
assert set(state_fields).issubset(smoke_successor)
print("Adaptive policy smoke checks passed.")
if DEVICE.type != "cuda":
    raise RuntimeError("Enable one Kaggle GPU before starting the long audit.")

# Restore the checkpointed partial output from the attached Kaggle dataset.
# Never point the writable output at /kaggle/input; Kaggle inputs are read-only.
resume_roots = [p.parent for p in INPUT_ROOT.rglob("input_hashes.json")
    if (p.parent / "heldout_test").is_dir()
    and (p.parent / "validation_calibration").is_dir()]
resume_roots = sorted(set(resume_roots))
RESUME_HELDOUT = False
if RESUME_SAVED_HELDOUT and resume_roots:
    if len(resume_roots) != 1:
        raise RuntimeError(f"Attach exactly one saved partial adaptive audit dataset; found {resume_roots}")
    source = resume_roots[0]
    saved_menus = list((source / "heldout_test").glob("action_menu_*.csv"))
    if not saved_menus:
        raise RuntimeError(f"Saved audit has no held-out action menus: {source}")
    print(f"Restoring {len(saved_menus)} held-out action-menu files from {source}")
    shutil.copytree(source, ADAPTIVE_AUDIT_OUT, dirs_exist_ok=True)
    RESUME_HELDOUT = True
elif RESUME_SAVED_HELDOUT:
    print("No saved partial adaptive audit found in Kaggle inputs; starting a fresh held-out phase.")

import retest as adaptive_retest
summary, verdict = adaptive_retest.run_adaptive_solver_audit(
    DATA_DIR, ADAPTIVE_AUDIT_OUT, CFG, tr, members, DEVICE,
    cohorts=COHORTS_TO_TEST,
    calibration_geologies_per_cohort=CALIBRATION_GEOLOGIES_PER_COHORT,
    test_geologies_per_cohort=TEST_GEOLOGIES_PER_COHORT,
    calibration_alpha=CALIBRATION_ALPHA,
    minimum_calibration_geologies=MIN_CALIBRATION_GEOLOGIES,
    operators=OPERATOR_COUNTS, well_counts=WELLS_PER_OPERATOR,
    layouts=LAYOUTS, max_wells=MAX_TOTAL_WELLS, stages=STAGES,
    shortlist_size=TOP_K, cap=CAP_MPA*1e6, damage=DAMAGE_PER_MPA2,
    positive_rate=POSITIVE_RATE_FRACTION,
    pipe_multiple=SHARED_PIPELINE_RATE_MULTIPLE, batch_size=INFERENCE_BATCH,
    adaptive_solver_budget_fraction=ADAPTIVE_FIRST_PASS_FRACTION,
    adaptive_min_solver_calls=ADAPTIVE_MIN_FIRST_PASS_CALLS,
    adaptive_hard_solver_budget_fraction=ADAPTIVE_HARD_TOTAL_FRACTION,
    adaptive_pressure_tie_tolerance_pa=PRESSURE_TIE_TOLERANCE_MPA*1e6,
    adaptive_max_pressure_tie_checks=MAX_PRESSURE_TIE_CHECKS,
    resume_heldout=RESUME_HELDOUT,
    total_runtime_budget_seconds=TOTAL_RUN_BUDGET_HOURS*3600)
display(summary.round(4))
archive = shutil.make_archive("/kaggle/working/co2_adaptive_solver_audit_results", "zip",
                              root_dir=ADAPTIVE_AUDIT_OUT)
print("Download archive:", archive)
from IPython.display import FileLink, display as ipy_display
ipy_display(FileLink(archive))`);

replaceSource(5, `## What the run does

1. **Validation calibration:** For each of five geology cohorts, it samples 10 validation geologies. It runs the full 256-action, eight-operator menu for two stages on a baseline Top-3 reachable path. It measures each seed model's peak-pressure disagreement and actual solver residual, then fits one-sided, geology-level split-conformal pressure bounds. Ten geologies are the minimum scale used for a finite 90% conformal rank here; this remains empirical calibration. If a matching completed calibration already exists in /kaggle/working/co2_adaptive_solver_audit/validation_calibration, the notebook validates its dataset/checkpoint hashes and scenario settings, then reuses it instead of repeating the long solver phase.
2. **Geology support check:** It records log-permeability percentiles/spread and porosity summaries for each calibration geology. If a test geology falls outside those descriptor ranges, the calibrated pressure intervals are not used to rule actions out. The policy still checks actions progressively instead of automatically solving the whole menu.
3. **Held-out test:** It targets 30 fresh test geologies per cohort and crosses 2, 4 and 8 operators, one or two wells per operator (subject to the eight-well total), spread and clustered layouts, and six sequential stages. The full solver runs as an offline oracle. Adaptive calls are counted separately; each next stage follows the adaptive action, using the solver state only when that action was checked and the projected surrogate state otherwise. If an attached Kaggle input contains a saved partial audit with the matching scenario and checkpoint hashes, its completed case menus and stage rows are restored and completed cases are skipped. The audit stops at a completed-case boundary after at most 10.5 hours, leaving 90 minutes below Kaggle's 12-hour ceiling for output packaging. Pending cases run in increasing operator-count order, so n=2 then n=4 cases use the available time before n=8. If the audit remains incomplete, it writes partial_audit_status.json and a ZIP with saved results; that artifact is explicitly interim and contains no full-test pass/fail verdict. Keep the partial dataset attached for a later resume.

## The adaptive trigger

The policy makes no routine solver call when calibrated pressure bounds show a clear feasible action whose payoff cannot be beaten. Otherwise it checks the action with the greatest possible payoff first, then checks another only if it could still change feasibility or improve the incumbent. The first-pass budget is 15% of the menu (at least two actions). If uncertainty remains, it escalates past that budget only for unresolved, payoff-relevant actions, stopping as soon as they are resolved. Outside validation support, it does not use pressure intervals to prune, but still checks candidates progressively. An optional hard total budget returns an uncertified result; do not act on that result without further solver verification. Objective differences up to 1e-7 kg and pressure differences up to 1 Pa count as ties. The report records first-pass calls, escalation calls, zero-call states, and hard-budget stops.

## Read the verdict

The adaptive policy verdict file reports held-out interval coverage, false-infeasible actions, missed better feasible actions, near-optimal decisions, solver-call reduction, escalation frequency, and end-to-end time advantage. It also records requested, actual, and available held-out geology counts. The cohort coverage, state results, and action-menu CSVs let you inspect each cohort, geology, stage, and action. Large calibration multipliers can trigger more targeted checks. The guarded-use gate requires at least 90% fully covered test geologies overall and per cohort, zero false-infeasible actions, zero missed superior feasible actions, at least 99% near-optimal and certified states, at least 30% adaptive solver-call reduction, and no hard-budget exhaustion. If it fails, keep the policy in evaluation and refine calibration or narrow its validity domain.

The completed validation calibration in the current Kaggle session took 94 minutes. The held-out phase is expected to take roughly 3–4 hours on a T4 at the current scale; a clean run without reusable calibration is roughly 4.5–5.5 hours. Wall time varies with solver steps and I/O. If the Kaggle session has reset, /kaggle/working is gone and Phase 1 must be restored from a downloaded audit archive or recomputed. Save the output ZIP when complete. The audit uses the existing co2_multiwell_v1 dataset and full-unroll-six CCS-GNN seeds discovered by the setup cell. No additional data attachment is needed.`);

notebook.metadata = notebook.metadata ?? {};
notebook.metadata.kernelspec = { display_name: "Python 3", language: "python", name: "python3" };
fs.writeFileSync(outputPath, JSON.stringify(notebook, null, 1) + "\n", "utf8");
console.log(outputPath);
