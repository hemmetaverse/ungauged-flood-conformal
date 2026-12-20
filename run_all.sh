#!/bin/zsh
# Reproduce every model of the revised (nested) design.
# Usage: CAMELS_DIR=data/camels_us ./run_all.sh [train|calibrate|stress|all]
#
# Per seed: 11 final models (5 random groups + 6 regions) and 25 calibration models (10 + 15 pairs).
# LSTM seeds 0-2 train two at a time on the GPU; the gradient-boosted trees run on the CPU.
set -e
cd "$(dirname "$0")"
DATA=${CAMELS_DIR:-data/camels_us}/camels_sel.npz
STAGE=${1:-all}
mkdir -p logs results

model_jobs() {  # $1 = trainer, $2 = run directory, $3 = seed
  for pair in "pub 5" "region 6"; do
    sch=${pair% *}; n=${pair#* }
    for g in $(seq 0 $((n-1))); do
      echo "python3 $1 --data $DATA --scheme $sch --fold $g --seed $3 --out $2"
    done
    for g in $(seq 0 $((n-2))); do
      for h in $(seq $((g+1)) $((n-1))); do
        echo "python3 $1 --data $DATA --scheme $sch --fold $g --inner $h --seed $3 --out $2"
      done
    done
  done
}

if [[ $STAGE == train || $STAGE == all ]]; then
  ( OMP_NUM_THREADS=5 model_jobs train_gbt.py results/gbt_s0 0 | while read -r cmd; do OMP_NUM_THREADS=5 zsh -c "$cmd" >> logs/gbt.log 2>&1; done ) &
  { model_jobs train.py results/lstm_s0 0; model_jobs train.py results/lstm_s1 1; model_jobs train.py results/lstm_s2 2; } \
    | xargs -P 2 -I{} zsh -c '{} >> logs/lstm.log 2>&1'
  wait
fi

if [[ $STAGE == calibrate || $STAGE == all ]]; then
  for run in results/lstm_s0 results/lstm_s1 results/lstm_s2 results/gbt_s0; do
    for sch in pub region; do for a in 0.1 0.02; do
      echo "python3 conformal.py --data $DATA --run $run --scheme $sch --alpha $a --design nested"
    done; done
  done | xargs -P 4 -I{} zsh -c '{} >> logs/conformal.log 2>&1'
  # The original (non-nested) design, kept only to quantify the effect of the correction.
  for run in results/lstm_s0 results/lstm_s1; do
    for sch in pub region; do
      echo "python3 conformal.py --data $DATA --run $run --scheme $sch --alpha 0.1 --design naive --no-ksens"
    done
  done | xargs -P 4 -I{} zsh -c '{} >> logs/conformal.log 2>&1'
  # Which donors and regimes lie behind any unbounded DRC-CQR interval at the 90% level.
  python3 diagnose_unbounded.py --data $DATA --alpha 0.1 >> logs/conformal.log 2>&1
fi

if [[ $STAGE == stress || $STAGE == all ]]; then
  # Forcing stress test on the seed-2 LSTM: the saved models are run again with perturbed forcing
  # (they are not retrained), then calibrated with clean donor scores (mismatched) or with donor
  # scores from equally perturbed forcing (matched).
  SP=0.5; ST=1.5
  python3 forcing_stress.py --data $DATA --run results/lstm_s2 --out results/stress/lstm_s2_p50 --sigma_p $SP --sigma_t $ST >> logs/stress.log 2>&1
  for cond in matched mismatched; do
    for sch in pub region; do
      echo "python3 conformal.py --data $DATA --run results/stress/lstm_s2_p50_$cond --scheme $sch --alpha 0.1 --design nested --no-ksens"
    done
  done | xargs -P 4 -I{} zsh -c '{} >> logs/stress.log 2>&1'
  mkdir -p results/summary
  echo "{\"sigma_p\": $SP, \"sigma_t\": $ST}" > results/summary/stress.json
fi
