#!/usr/bin/env bash
# Run the GPU experiments with the arguments of the published runs, one stage after another.
#
#   bash scripts/run_experiments.sh <stage> [<stage> ...]
#
# Stages (in dependency order; times are from the published runs on one 16 GB GPU):
#   checks       E0   infrastructure checks on OLMoE                                        < 1 min
#   atlas        E1   route-flip atlas on OLMoE                                             ~ 5 min
#   behavior     E2   IOI behavior and screening                                             ~ 3 min
#   sites        E3   site selection on BF16                                                 ~ 40 min
#   main         E4 + E5a, rank 8, 5 seeds, best of 10 restarts                             ~ 11 h
#   locate       E6   which weights carry the loss (needs main)                             ~ 1 h
#   rerouting    E5b-d gate pinning, forced and selective flips (needs main)                ~ 1.8 h
#   controls     E8   controls on W4 (needs main) and on a randomly initialized model       ~ 50 min
#   diagnostic   layer-9 diagnostic (needs main)                                            ~ 20 min
#   rank4        the main protocol at rank 4                                                ~ 11 h
#   rank16       the main protocol at rank 16                                               ~ 11 h
#   granite      E0, E1 and IOI screening on Granite-3.1-1B-A400M (forward passes only)     ~ 10 min
#   phitiny      the same on Phi-tiny-MoE                                                   ~ 7 min
#   preliminary  the preliminary round: rank 8, 3 seeds, best of 3 restarts                 ~ 2.5 h
#   all          every stage above except preliminary
#
# Environment variables:
#   PYTHON     interpreter to use (default: python, i.e. the active environment)
#   SEEDS      seeds for main, rank4, rank16, locate, rerouting and diagnostic (default "0 1 2 3 4"); each seed is
#              independent and has its own result file, so SEEDS="3 4" resumes an interrupted run
#   QMOE_HOST  nickname of this machine, stored in the result files (default "local")
#
# Results go to experiments/results/ and REPLACE the published files of the same name. Logs: experiments/logs/.
set -euo pipefail
SELF=$(realpath "${BASH_SOURCE[0]}")
cd "$(dirname "$SELF")/../experiments"

PYTHON=${PYTHON:-python}
read -r -a seeds <<< "${SEEDS:-0 1 2 3 4}"
SITES=(8:s2end 9:s2end 10:s2end 11:s2end)
ALL=(checks atlas behavior sites main locate rerouting controls diagnostic rank4 rank16 granite phitiny)

usage() { sed -n '2,/^set -euo/{/^set -euo/d;s/^# \{0,1\}//;p}' "$SELF"; }

run() {  # log name, script, arguments...
  local name=$1; shift
  echo "[$(date '+%F %T')] start $name: $*"
  "$PYTHON" -u "$@" 2>&1 | tee "logs/$name.log"
  echo "[$(date '+%F %T')] done  $name"
}

stage() {
  case $1 in
    checks)      run e0_olmoe e0_checks.py --model olmoe ;;
    atlas)       run e1_atlas_olmoe e1_atlas.py --model olmoe ;;
    behavior)    run e2_behavior_olmoe e2_behavior.py ;;
    sites)       run e3_sites_olmoe e3_sites.py ;;
    main)        run e4_final e4_main.py --sites "${SITES[@]}" --seeds "${seeds[@]}" --k 10 --rank 8 --out_tag final_ ;;
    rank4)       run e4_final_r4 e4_main.py --sites "${SITES[@]}" --seeds "${seeds[@]}" --k 10 --rank 4 --out_tag final_r4_ ;;
    rank16)      run e4_final_r16 e4_main.py --sites "${SITES[@]}" --seeds "${seeds[@]}" --k 10 --rank 16 --out_tag final_r16_ ;;
    locate)      run e6_final e6_locate.py --seeds "${seeds[@]}" --tag final_ ;;
    rerouting)   run e5bcd_final e5_rerouting.py --seeds "${seeds[@]}" --tag final_ ;;
    controls)    run e8_w4_final e8_controls.py --part w4 --seeds 0 1 2 3 4 --tag final_
                 run e8_random e8_controls.py --part random --k 3 ;;
    diagnostic)  run diag_l9 diag_l9.py --seeds "${seeds[@]}" --tag final_ ;;
    granite)     run e0_granite e0_checks.py --model granite
                 run aux_granite_ioi aux_granite_ioi.py --model granite
                 run e1_atlas_granite e1_atlas.py --model granite ;;
    phitiny)     run e0_phitiny e0_checks.py --model phitiny
                 run aux_phitiny_ioi aux_granite_ioi.py --model phitiny --bs 32
                 run e1_atlas_phitiny e1_atlas.py --model phitiny ;;
    preliminary) run e4_preliminary e4_main.py --sites "${SITES[@]}" --seeds 0 1 2 --k 3 --rank 8 ;;
  esac
}

[ $# -gt 0 ] || { usage; exit 1; }
stages=()
for s in "$@"; do  # check every name before starting anything
  case $s in
    -h|--help) usage; exit 0 ;;
    all) stages+=("${ALL[@]}") ;;
    *) [[ " ${ALL[*]} preliminary " == *" $s "* ]] || { echo "unknown stage: $s (see --help)" >&2; exit 1; }
       stages+=("$s") ;;
  esac
done
mkdir -p logs results
for s in "${stages[@]}"; do stage "$s"; done
