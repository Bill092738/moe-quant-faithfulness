#!/usr/bin/env bash
# Recompute every summary (experiments/results/*_summary*, *_robustness*) and figure (figures/) from the saved
# per-pair results. CPU only, no model download.
#
#   bash scripts/analyze.sh
#
# PYTHON selects the interpreter (default: python, i.e. the active environment).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../experiments"
PYTHON=${PYTHON:-python}

"$PYTHON" stats.py --selftest
"$PYTHON" analyze_e1.py                                  # E1 atlas, every model
for m in granite phitiny; do
  "$PYTHON" aux_granite_ioi.py --model "$m" --report_only   # IOI screening on the other routers
done
for tag in "" final_ final_r4_ final_r16_; do            # preliminary round; final round at ranks 8, 4, 16
  QMOE_TAG=$tag "$PYTHON" analyze_e4.py
  QMOE_TAG=$tag "$PYTHON" analyze_e4_robust.py
done
QMOE_TAG=final_ "$PYTHON" analyze_final.py               # E5b-d, E6, E7, E8
QMOE_TAG=final_ "$PYTHON" analyze_figs.py                # figures of E5b-d and E6 (reads analyze_final's output)
"$PYTHON" analyze_diag_l9.py
