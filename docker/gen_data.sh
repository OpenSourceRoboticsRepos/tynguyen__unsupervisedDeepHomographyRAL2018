#!/usr/bin/env bash
# Generate a synthetic dataset (upstream utils/gen_synthetic_data.py) in parallel shards.
# usage: gen_data.sh MODE RAW_DIR OUT_DIR NUM_PAIRS [RHO] [SHARDS] [SEED]
#   MODE train -> OUT_DIR/{I,I_prime}, train_synthetic.txt, pts1.txt, gt.txt
#   MODE test  -> OUT_DIR/{I,I_prime}, test_synthetic.txt, test_pts1.txt, test_gt.txt
# Two pairs are generated per raw image (upstream IM_PER_REAL = 2). Test pairs are
# numbered from 10,000,000 so train and test can share OUT_DIR.
set -euo pipefail
MODE=$1; RAW=$2; OUT=$3; NUM=$4; RHO=${5:-45}; SHARDS=${6:-8}; SEED=${7:-1}
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=$(mktemp -d "${OUT%/}.shards.XXXX")
mkdir -p "$OUT/I" "$OUT/I_prime"
mapfile -t IMGS < <(find "$RAW" -maxdepth 1 -name '*.jpg' | sort)
NIMG=${#IMGS[@]}
NEED=$(( (NUM + 1) / 2 ))
[ "$NIMG" -ge "$NEED" ] || { echo "[gen] need $NEED raw images, found $NIMG"; exit 1; }
PER=$(( (NUM + SHARDS - 1) / SHARDS ))
BASE=0; [ "$MODE" = test ] && BASE=10000000
pids=()
for s in $(seq 0 $((SHARDS - 1))); do
  start=$(( s * PER )); n=$(( NUM - start < PER ? NUM - start : PER ))
  [ "$n" -gt 0 ] || continue
  d="$WORK/s$s"; mkdir -p "$d/raw" "$d/out"
  # raw images for this shard (2 pairs per image, +5% spare for unreadable files)
  first=$(( start / 2 )); cnt=$(( n / 2 + n / 20 + 2 ))
  for f in "${IMGS[@]:$first:$cnt}"; do ln -s "$f" "$d/raw/"; done
  o="$d/out/"
  if [ "$MODE" = train ]; then
    args=(--mode train --raw_data_path "$d/raw/" --num_data "$n" --start_index $((BASE + start)))
  else
    # upstream test mode: start_index := num_data, num_data := test_num_data
    args=(--mode test --test_raw_data_path "$d/raw/" --num_data $((BASE + start)) --test_num_data "$n")
  fi
  python3 "$HERE/gen_shard.py" $((SEED * 1000 + s)) "${args[@]}" --rho "$RHO" --data_path "$o" \
    --I_dir "$o/I/" --I_prime_dir "$o/I_prime/" --pts1_file "$o/pts1.txt" --gt_file "$o/gt.txt" \
    --filenames_file "$o/train_synthetic.txt" --test_pts1_file "$o/test_pts1.txt" \
    --test_gt_file "$o/test_gt.txt" --test_filenames_file "$o/test_synthetic.txt" > "$d/gen.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
pre=""; LIST=train_synthetic.txt
[ "$MODE" = test ] && { pre="test_"; LIST=test_synthetic.txt; }
for s in $(seq 0 $((SHARDS - 1))); do
  o="$WORK/s$s/out"; [ -d "$o/I" ] || continue
  find "$o/I" -name '*.jpg' -exec mv -t "$OUT/I/" {} +
  find "$o/I_prime" -name '*.jpg' -exec mv -t "$OUT/I_prime/" {} +
  cat "$o/${pre}pts1.txt" >> "$OUT/${pre}pts1.txt"
  cat "$o/${pre}gt.txt" >> "$OUT/${pre}gt.txt"
  cat "$o/$LIST" >> "$OUT/$LIST"
done
rm -rf "$WORK"
echo "[gen] $MODE: $(wc -l < "$OUT/${pre}gt.txt") pairs in $OUT (rho=$RHO)"
