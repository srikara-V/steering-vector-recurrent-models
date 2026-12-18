#!/usr/bin/env bash
# Re-run every analysis (CPU only, about 2 minutes) on the raw outputs in experiments/results/.
# Fetch the raw outputs first; see experiments/README.md. Run from the repository root.
set -euo pipefail
cd "$(dirname "$0")/.."
E=experiments
R=$E/results
run() { echo "+ $*"; python "$@" > /dev/null; }

# Pilots: reference sweep, noise floor and selection-rule checks with the frozen word sets
run $E/pilot_report.py $R/sentiment-pilot-v1

# Sentiment grid: stage-1 calibration and gate, then S, intervals and figures
run $E/grid_report.py $R/grid-v1 --pilot $R/sentiment-pilot-v1
run $E/grid_analysis.py $R/grid-v1
run $E/grid_analysis.py $R/grid-v1 --gain

# Window and "omit last" runs on grid-v1's calibration
run $E/window_analysis.py $R/window-v1 --calibration $R/grid-v1

# Checks: ARC-Challenge and generated sentiment
run $E/arc.py $R/arc-v1 --grid $R/grid-v1
run $E/sentiment_check.py $R/sentiment-check-v1 --grid $R/grid-v1

# Refusal-propensity grid
run $E/grid_report.py $R/grid-refusal-v1 --pilot $R/pilot-v1
run $E/grid_analysis.py $R/grid-refusal-v1
run $E/grid_analysis.py $R/grid-refusal-v1 --gain

# Steering the prelude output e
run $E/embed_analysis.py pilot $R/embed-pilot-v1 --calibration $R/grid-v1
run $E/embed_analysis.py main $R/embed-v1 --calibration $R/grid-v1

# The paper's main-text figures
run $E/paper_figures.py
echo "Done. Reports and figures are in $R/."
