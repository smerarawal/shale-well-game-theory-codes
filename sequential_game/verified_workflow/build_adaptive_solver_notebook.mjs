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

replaceSource(0, `# Adaptive solver engagement audit

Calibrate pressure intervals on validation geologies, then test a frozen solver-call policy on separate test geologies. The full simulator evaluates every action during this audit so the adaptive shortlist can be compared with an exhaustive reference on identical states. The reported adaptive call count and time are replay estimates from those measured calls.

This is a two-stage, multi-operator decision audit with an explicit out-of-support full-solver trigger. It is not a physical safety certification.`);

const originalSetup = notebook.cells[2].source;
replaceSource(2, Array.isArray(originalSetup) ? originalSetup.join("\n") : originalSetup);

replaceSource(1, `from pathlib import Path

COHORTS_TO_TEST = ["friendly", "intermediate", "challenging", "tarbert", "upper_ness"]
CALIBRATION_GEOLOGIES_PER_COHORT = 10
TEST_GEOLOGIES_PER_COHORT = 10
CALIBRATION_ALPHA = 0.10
MIN_CALIBRATION_GEOLOGIES = 9
OPERATOR_COUNTS = [2, 4, 8]
WELLS_PER_OPERATOR = [1, 2]
MAX_TOTAL_WELLS = 8
LAYOUTS = ["spread", "clustered"]
STAGES = 2
TOP_K = 3
CAP_MPA = 5.0
DAMAGE_PER_MPA2 = 1.0
POSITIVE_RATE_FRACTION = 0.5
SHARED_PIPELINE_RATE_MULTIPLE = 2.0
INFERENCE_BATCH = 32
ADAPTIVE_AUDIT_OUT = Path("/kaggle/working/co2_adaptive_solver_audit")

CALIBRATION_CALLS_UPPER = len(COHORTS_TO_TEST) * CALIBRATION_GEOLOGIES_PER_COHORT * (2**8) * STAGES
TEST_PROFILE_CALLS_PER_GEOLOGY = STAGES * len(LAYOUTS) * sum(
    2**n for n in OPERATOR_COUNTS for w in WELLS_PER_OPERATOR if n*w <= MAX_TOTAL_WELLS)
TEST_CALLS_UPPER = len(COHORTS_TO_TEST) * TEST_GEOLOGIES_PER_COHORT * TEST_PROFILE_CALLS_PER_GEOLOGY
print(f"Upper-bound exhaustive reference calls: {CALIBRATION_CALLS_UPPER + TEST_CALLS_UPPER:,} "
      f"plus Top-{TOP_K} replay calls. The previous T4 run took 94 minutes for calibration; "
      f"budget roughly 3–4 hours for the held-out phase at current scale (about 4.5–5.5 hours "
      f"for a clean run). A matching saved validation calibration is reused automatically.")`);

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
full_checked = []
forced = adaptive_decide([0,1,2], 1, 5e6, {0:10.,1:20.,2:2.},
    {0:1e6,1:4.9e6,2:2e6}, {0:0.,1:200_000.,2:0.}, smoke_margins,
    lambda a:(full_checked.append(a) or smoke_outcomes[a]), force_full=True,
    force_full_reason="test_out_of_domain")
assert forced.full_menu and set(full_checked) == {0,1,2}
print("Adaptive policy smoke checks passed.")
if DEVICE.type != "cuda":
    raise RuntimeError("Enable one Kaggle GPU before starting the long audit.")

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
    pipe_multiple=SHARED_PIPELINE_RATE_MULTIPLE, batch_size=INFERENCE_BATCH)
display(summary.round(4))
archive = shutil.make_archive("/kaggle/working/co2_adaptive_solver_audit_results", "zip",
                              root_dir=ADAPTIVE_AUDIT_OUT)
print("Download archive:", archive)
from IPython.display import FileLink, display as ipy_display
ipy_display(FileLink(archive))`);

replaceSource(5, `## What the run does

1. **Validation calibration:** For each of five geology cohorts, it samples 10 validation geologies. It runs the full 256-action, eight-operator menu for two stages on a baseline Top-3 reachable path. It measures each seed model's peak-pressure disagreement and actual solver residual, then fits one-sided, geology-level split-conformal pressure bounds. Ten geologies are the minimum scale used for a finite 90% conformal rank here; this remains empirical calibration. If a matching completed calibration already exists in /kaggle/working/co2_adaptive_solver_audit/validation_calibration, the notebook validates its dataset/checkpoint hashes and scenario settings, then reuses it instead of repeating the long solver phase.
2. **Geology support check:** It records log-permeability percentiles/spread and porosity summaries for each calibration geology. A test geology outside that cohort's observed descriptor ranges forces exhaustive solver evaluation.
3. **Held-out test:** It requests up to 10 test geologies per cohort and automatically uses the same count across cohorts, limited by the cohort with the fewest eligible geologies after prior-test exclusions. In the run that just failed, Friendly has 9 eligible geologies, so the test will use 9 in each cohort. It crosses 2, 4 and 8 operators, one or two wells per operator where the eight-well limit permits, spread/clustered layouts, and two sequential stages. At every state the full solver evaluates the finite action menu to create an oracle. The adaptive policy is replayed against those measured outcomes; its next stage follows its own selected action.

## The adaptive trigger

The policy always verifies the surrogate's Top 3. It then expands only when an unchecked action could still change the result: its calibrated pressure lower bound could be under the cap and its maximum possible injection score could beat the best verified feasible action, or it could win the pressure tie-break. Large seed disagreement widens the calibrated interval. If the geology is outside validation support, or calibration is missing/too weak, the policy calls the full solver for the whole menu. The replay treats objective differences up to 1e-7 kg and pressure differences up to 1 Pa as ties. The report counts near-cap, disagreement, objective-improvement, and out-of-support triggers separately.

## Read the verdict

The adaptive policy verdict file reports held-out interval coverage, false-infeasible actions, missed better feasible actions, near-optimal decisions, solver-call reduction, and end-to-end time advantage. It also records requested, actual, and available held-out geology counts. The cohort coverage, state results, and action-menu CSVs let you inspect each cohort, geology, stage, and action. The calibration multipliers printed at the end of Phase 1 are large in some cohorts; that makes intervals wide and can trigger many solver calls. The held-out results will show whether the trigger still saves time while meeting the decision criteria. The recommendation is guarded-use only if the frozen test policy meets its predefined coverage and decision criteria; otherwise exhaustive verification remains the required fallback.

The completed validation calibration in the current Kaggle session took 94 minutes. The held-out phase is expected to take roughly 3–4 hours on a T4 at the current scale; a clean run without reusable calibration is roughly 4.5–5.5 hours. Wall time varies with solver steps and I/O. If the Kaggle session has reset, /kaggle/working is gone and Phase 1 must be restored from a downloaded audit archive or recomputed. Save the output ZIP when complete. The audit uses the existing co2_multiwell_v1 dataset and full-unroll-six CCS-GNN seeds discovered by the setup cell. No additional data attachment is needed.`);

notebook.metadata = notebook.metadata ?? {};
notebook.metadata.kernelspec = { display_name: "Python 3", language: "python", name: "python3" };
fs.writeFileSync(outputPath, JSON.stringify(notebook, null, 1) + "\n", "utf8");
console.log(outputPath);
