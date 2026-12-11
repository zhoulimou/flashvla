#!/bin/bash
# Full-2000 confirmation for all 6 cfg-matrix cells, 2 evals concurrently.
set -u
W=/home/data/flashvla; L=$W/logs; R=$W/rsi-remote
while ! grep -q "STAGE2_DONE" "$L/stage2.log" 2>/dev/null; do
  if ! pgrep -f "run_stage2.sh" >/dev/null 2>&1; then
    echo "[full $(date '+%F %T')] stage2 ended without STAGE2_DONE"; exit 1
  fi
  sleep 120
done
echo "[full $(date '+%F %T')] stage2 done, starting 6-cell full2000"
pick(){
  local w=$1 ck=$2
  if [ -d "$w" ]; then echo "$w"; elif [ -d "$ck" ]; then echo "$ck"; else echo ""; fi
}
P0=$(pick "$W/weights/pi05_libero_FlashVLA_ascend_n4c10_ft10k" "$W/train_cfg_n4c10/checkpoints/010000/pretrained_model")
P1=$(pick "$W/weights/pi05_libero_FlashVLA_ascend_n3c10_ft10k" "$W/train_cfg_n3c10/checkpoints/010000/pretrained_model")
P2=$(pick "$W/weights/pi05_libero_FlashVLA_ascend_n5c10_ft10k" "$W/train_cfg_n5c10_8c/checkpoints/010000/pretrained_model")
P3=$(pick "$W/weights/pi05_libero_FlashVLA_ascend_n2c20_ft10k" "$W/train_cfg_n2c20/checkpoints/010000/pretrained_model")
P4=$(pick "$W/weights/pi05_libero_FlashVLA_ascend_n5c8_ft10k"  "$W/train_cfg_n5c8_8c/checkpoints/010000/pretrained_model")
P5=$(pick "$W/weights/pi05_libero_FlashVLA_ascend_n8c5_ft10k"  "$W/train_cfg_n8c5_8c/checkpoints/010000/pretrained_model")
run_one(){
  local cell=$1 pol=$2 n=$3
  if [ -z "$pol" ]; then echo "[full $(date '+%F %T')] SKIP $cell (no policy)"; return 1; fi
  if [ -f "$R/eval_cfg_full/${cell}_full/DONE" ]; then echo "[full $(date '+%F %T')] SKIP $cell (done)"; return 0; fi
  bash "$W/eval_cfg_full.sh" "$pol" "${cell}_full" "$n" > "$L/full2000_${cell}.log" 2>&1
}
run_pair(){
  local c1=$1 p1=$2 n1=$3 c2=$4 p2=$5 n2=$6
  echo "[full $(date '+%F %T')] pair $c1 + $c2"
  run_one "$c1" "$p1" "$n1" & local a=$!
  run_one "$c2" "$p2" "$n2" & local b=$!
  wait $a; wait $b
  echo "[full $(date '+%F %T')] pair done $c1 $c2"
}
run_pair n4c10 "$P0" 10 n3c10 "$P1" 10
run_pair n5c10 "$P2" 10 n2c20 "$P3" 10
run_pair n5c8 "$P4" 5 n8c5 "$P5" 5
echo FULL2000_DONE
