#!/usr/bin/env bash
# Re-run everything that depends on the TOX21/ClinTox models, in dependency
# order, after install_models.py has replaced them.
#
# Fail-fast: the first failing step stops the chain, because every later step
# reads an earlier one's CSV and would otherwise mix new models with old
# numbers. Each step's output is kept beside the analysis it belongs to.
#
#   bash rerun_downstream.sh            # analyses + figures
#   bash rerun_downstream.sh --build    # also rebuild the PDFs and run the checks
set -euo pipefail

REV="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP="D:/myTools/Tool - InsilicoX Project/insilicox_web_app"
PY="D:/myTools/Tool - InsilicoX Project/insilicox_env/Scripts/python.exe"
export PYTHONNOUSERSITE=1   # user site-packages shadow the env otherwise
LOG="$REV/retrain/downstream_$(date +%Y%m%d_%H%M%S).log"

step() {  # step <label> <workdir> <script> [args...]
  local label="$1" dir="$2"; shift 2
  echo ""
  echo "=== $label ===" | tee -a "$LOG"
  local t0=$SECONDS
  if ! ( cd "$dir" && "$PY" "$@" ) >>"$LOG" 2>&1; then
    echo "FAILED: $label  (see $LOG)" | tee -a "$LOG"
    tail -25 "$LOG"
    exit 1
  fi
  echo "  ok, $((SECONDS - t0))s" | tee -a "$LOG"
}

step_env() {  # step_env <label> <workdir> <VAR=VAL> <script> [args...]
  # A bare `VAR=val step ...` prefix would set a shell variable, not an
  # environment variable, so os.environ.get would never see it.
  local label="$1" dir="$2" assign="$3"; shift 3
  echo ""
  echo "=== $label ($assign) ===" | tee -a "$LOG"
  local t0=$SECONDS
  if ! ( cd "$dir" && export "$assign" && "$PY" "$@" ) >>"$LOG" 2>&1; then
    echo "FAILED: $label  (see $LOG)" | tee -a "$LOG"
    tail -25 "$LOG"
    exit 1
  fi
  echo "  ok, $((SECONDS - t0))s" | tee -a "$LOG"
}

echo "log: $LOG"

# The admet_x test suite is NOT run here. It pays ~13-15 min of Django app
# loading per invocation, which exceeds the shell timeout, so it runs as its
# own backgrounded job writing to a log. It also must run WITHOUT --keepdb: a
# TransactionTestCase flush under --keepdb permanently empties the rows that
# data migrations created, after which access tests pass for the wrong reason.
# Nothing below reads the test results, so the two run concurrently.

# 1. Per-task metrics at the 0.5 cut-off and at each optimised threshold.
#    metadata.json records these only as a 12-task mean, but the manuscript
#    quotes them per task ("sensitivity from 0.000 to 0.812"), and
#    update_model_numbers.py reads this file.
step "threshold metrics" "$REV/retrain" threshold_metrics.py

# 2. C2: PRI on the held-out TOX21 split. Must precede c2_analyze, which
#    reads c2_predictions.csv, and the PRI figure.
step "C2 predictions"   "$REV/revision_analyses/C2_pri_rank"   c2_run_predictions.py
step "C2 analysis"      "$REV/revision_analyses/C2_pri_rank"   c2_analyze.py
step "C2b PRI tables"   "$REV/revision_analyses/C2_pri_rank"   c2b_rerun_pri_tables.py

# 3. C1: CDS. The safety dimension reads each model's own threshold, so new
#    thresholds move CDS even where the probabilities barely move.
step "C1 CDS runs"      "$REV/revision_analyses/C1_cds_clinical" c1_run_cds.py

# 4. Re-score all three cohorts (CDS-130, PRI-38, PRI-50) on the PubChem-
#    verified structures. The manuscript quotes the *_corrected outputs, so
#    this is not optional: skipping it would leave the quoted numbers stale
#    while the uncorrected files refreshed around them.
step "C5c cohort re-score" "$REV/revision_analyses/C5_cohorts" c5c_rescore.py

# 5. C1 statistics. Run twice: plain, then C1_CORRECTED=1, which reads
#    c1_cds130_corrected.csv and writes the c1_*_corrected outputs the paper
#    cites. Without the second run the paper's Part B numbers stay stale.
step "C1 analysis"      "$REV/revision_analyses/C1_cds_clinical" c1_analyze.py
step_env "C1 analysis (corrected)" "$REV/revision_analyses/C1_cds_clinical" \
         C1_CORRECTED=1 c1_analyze.py

step "C1c time split"   "$REV/revision_analyses/C1_cds_clinical" c1c_time_split.py
step "simvastatin"      "$REV/revision_analyses/C1_cds_clinical" simvastatin_profile.py

# 6. Figures that read the above. fig2 re-scores the installed checkpoints and
#    refuses to draw unless they reproduce metadata.json, which is the check
#    the previous deposit failed.
step "Figure 2 (ROC)"       "$REV/revision_analyses/C2_pri_rank"   c2_figure2.py
step "Figure 3 (PRI)"       "$REV/revision_analyses/C2_pri_rank"   c2_figure.py
# S4 had no rebuild script and still showed the pre-correction cohort, so its
# caption (n = 15/10/10/15, medians 0.31-0.51) contradicted the Results
# section (n = 15/14/9/8). Reads the same corrected file the text quotes.
step "Figure S4 (PRI class)" "$REV/revision_analyses/C2_pri_rank"  c2_figS4.py
step "Figure 4 (CDS)"       "$REV/revision_analyses/C1_cds_clinical" c1_figure.py
step "Figure 6 (simvastatin)" "$REV/revision_analyses/C1_cds_clinical" c1_figure6.py

# 7. Reference benchmark: predicted vs literature for the ten fixed drugs.
# --write is not optional: without it the command prints its summary and
# exits 0 having changed nothing, so the step "succeeds" while
# reference_benchmark_results.json (the file the validation page renders)
# stays on the previous models. Caught once, after a full run completed
# "cleanly" and left this file 8 days stale.
step "reference benchmark" "$APP" manage.py validate_reference_drugs --write

echo ""
echo "=== analyses done ===" | tee -a "$LOG"

if [[ "${1:-}" == "--build" ]]; then
  step "manuscript numbers" "$REV/retrain" update_model_numbers.py --apply
  echo ""
  echo "=== rebuilding PDFs ===" | tee -a "$LOG"
  ( cd "$REV" && bash build_revision.sh ) >>"$LOG" 2>&1 || {
      echo "FAILED: build_revision.sh (see $LOG)"; tail -30 "$LOG"; exit 1; }
  step "docx"              "$REV" make_docx.py
  step "presubmission"     "$REV" presubmission_check.py
  step "revision verifier" "$REV" verify_revision.py
  echo "=== build done ===" | tee -a "$LOG"
fi
