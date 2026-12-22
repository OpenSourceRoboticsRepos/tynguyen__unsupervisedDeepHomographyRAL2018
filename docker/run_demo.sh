#!/usr/bin/env bash
# Headless demo on a small synthetic MS-COCO test set (paper Fig. 3 protocol, rho 45).
#   - downloads DEMO_TEST (default 100) official COCO test2014 images -> 2*DEMO_TEST pairs
#   - evaluates identity, SIFT+RANSAC and ECC (OpenCV) on them
#   - if /ckpt/unsup (and optionally /ckpt/sup) holds TF checkpoints made with
#     docker/train.sh, evaluates the networks too (GPU, or CPU via soft placement)
#   - PASS: with checkpoints, unsupervised mean bounded 4pt RMSE < identity;
#           without, SIFT < identity (baseline plumbing only)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=${UDH_WORK:-$(mktemp -d)}
RHO=${RHO:-45}
DEMO_TEST=${DEMO_TEST:-100}
export UDH_DATA="$WORK/synthetic/"
D="$WORK/synthetic/$RHO"
mkdir -p "$WORK/coco" "$D"
echo "[demo] work dir $WORK"
python3 "$HERE/fetch_coco.py" test2014 "$WORK/coco/test2014" "$DEMO_TEST"
bash "$HERE/gen_data.sh" test "$WORK/coco/test2014" "$D" $((2 * DEMO_TEST)) "$RHO" 4
CK=()
if [ -d /ckpt/unsup ]; then
  CK+=(--ckpt "unsupervised=/ckpt/unsup")
  [ -d /ckpt/sup ] && CK+=(--ckpt "supervised=/ckpt/sup")
else
  echo "[demo] no checkpoints mounted at /ckpt: evaluating the baselines only (train with docker/train.sh)"
fi
python3 "$HERE/eval_synthetic.py" --data "$D/" --rho "$RHO" "${CK[@]}" --baselines identity,SIFT,ECC --out "$WORK" 2>&1 | grep "\[eval\]"
python3 - "$WORK/eval_rho$RHO.json" <<'PY'
import json, sys
r = {x["method"]: x for x in json.load(open(sys.argv[1]))}
key = "unsupervised" if "unsupervised" in r else "SIFT"
ok = key in r and r[key]["mean_rmse"] < r["identity"]["mean_rmse"]
print("[demo] mean bounded 4pt RMSE: " + ", ".join("%s %.2f" % (k, v["mean_rmse"]) for k, v in r.items()))
print("[demo] RESULT: %s (%s < identity)" % ("PASS" if ok else "FAIL", key))
sys.exit(0 if ok else 1)
PY
