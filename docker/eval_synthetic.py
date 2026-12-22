#!/usr/bin/env python3
"""Deterministic evaluation on a synthetic test set (paper Fig. 3 protocol).

All methods see exactly the same test pairs, with the same illumination noise:
the upstream test pipeline (dataloader.py, mode 'test') is replicated in numpy
with a fixed seed (disjoint gamma/brightness/colour shift with probability
--do_augment, then global standardisation), instead of the upstream
multithreaded random queue.

Metric: 4pt-homography RMSE per sample, bounded by the identity RMSE when an
estimate is worse than identity (upstream homography_model.py bounded_h_loss
and homography_conventional_synthetic.py), then the mean of the 0-30 %,
30-60 % and 60-100 % performance percentiles (upstream utils.find_percentile).

Networks: --ckpt NAME=DIR (repeatable), run with the upstream HomographyModel.
Baselines: identity, SIFT+RANSAC, ORB+RANSAC, ECC from upstream utils/.

usage: eval_synthetic.py --data DIR [--ckpt unsup=DIR] [--baselines identity,SIFT,ECC]
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np

CODE = os.environ.get("UDH_CODE", "/opt/udh/code")
sys.path.insert(0, CODE)

MEAN_I = np.array([118.93, 113.97, 102.60], np.float32).reshape(1, 1, 3)
STD_I = np.array([69.85, 68.81, 72.45], np.float32).reshape(1, 1, 3)
H, W, P = 240, 320, 128


def load_split(data):
    with open(os.path.join(data, "test_synthetic.txt")) as f:
        names = [ln.split()[1] for ln in f if ln.strip()]
    pts1 = np.loadtxt(os.path.join(data, "test_pts1.txt"), dtype=np.float32).reshape(-1, 8)
    gt = np.loadtxt(os.path.join(data, "test_gt.txt"), dtype=np.float32).reshape(-1, 8)
    assert len(names) == len(pts1) == len(gt), (len(names), len(pts1), len(gt))
    return names, pts1, gt


def read_rgb(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if img.shape[:2] != (H, W):
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    return img.astype(np.float32)


def augment_one(img, rng):
    """dataloader.disjoint_augment_image_pair for one image."""
    img = img ** rng.uniform(0.8, 1.2)
    img = img * rng.uniform(0.5, 2.0)
    img = img * rng.uniform(0.8, 1.2, size=3).reshape(1, 1, 3).astype(np.float32)
    return np.clip(img, 0, 255)


def prepare(data, names, seed, do_augment):
    """Return augmented RGB images (float32, 0-255) for I and I_prime."""
    rng = np.random.RandomState(seed)
    n = len(names)
    I = np.empty((n, H, W, 3), np.float32)
    Ip = np.empty((n, H, W, 3), np.float32)
    for k, nm in enumerate(names):
        a = read_rgb(os.path.join(data, "I", nm))
        b = read_rgb(os.path.join(data, "I_prime", nm))
        if rng.uniform() > 1 - do_augment:
            a, b = augment_one(a, rng), augment_one(b, rng)
        I[k], Ip[k] = a, b
    return I, Ip


def bounded(pred, gt):
    rmse = np.sqrt(np.mean((pred - gt) ** 2, axis=1))
    ident = np.sqrt(np.mean(gt ** 2, axis=1))
    fail = rmse >= ident
    return np.where(fail, ident, rmse), fail


def percentiles(x):
    x = np.sort(np.asarray(x))
    out, start = [], 0
    for t in (0.3, 0.6, 1.0):
        stop = int(t * len(x))
        out.append(float(np.mean(x[start:stop])))
        start = stop
    return out


def run_network(ckpt_dir, I, Ip, pts1, gt, batch):
    import tensorflow as tf
    from homography_model import HomographyModel, homography_model_params

    n = len(pts1)
    yy, xx = np.mgrid[0:P, 0:P]
    tf.reset_default_graph()
    ph = {
        "I1": tf.placeholder(tf.float32, [batch, P, P, 1]),
        "I2": tf.placeholder(tf.float32, [batch, P, P, 1]),
        "I": tf.placeholder(tf.float32, [batch, H, W, 3]),
        "Ip": tf.placeholder(tf.float32, [batch, H, W, 3]),
        "pts1": tf.placeholder(tf.float32, [batch, 8]),
        "gt": tf.placeholder(tf.float32, [batch, 8]),
        "idx": tf.placeholder(tf.int32, [batch, P * P]),
    }
    params = homography_model_params(mode="test", batch_size=batch, patch_size=P, img_h=H, img_w=W,
                                     loss_type="l1_loss", use_batch_norm=False, augment_list=["normalize"],
                                     leftright_consistent_weight=0)
    with tf.variable_scope(tf.get_variable_scope()):
        model = HomographyModel(params, ph["I1"], ph["I2"], ph["I1"], ph["I2"], ph["I"], ph["Ip"],
                                ph["pts1"], ph["gt"], ph["idx"], reuse_variables=None, model_index=0)
    cfg = tf.ConfigProto(allow_soft_placement=True, gpu_options=tf.GPUOptions(allow_growth=True))
    sess = tf.Session(config=cfg)
    saver = tf.train.Saver()
    ck = tf.train.latest_checkpoint(ckpt_dir)
    if ck is None:
        raise SystemExit("no checkpoint in %s" % ckpt_dir)
    saver.restore(sess, ck)
    preds = np.zeros((n, 8), np.float32)
    t_net = 0.0
    for s in range(0, n, batch):
        e = min(s + batch, n)
        sel = list(range(s, e)) + [e - 1] * (batch - (e - s))  # pad the last batch
        p1 = pts1[sel]
        x0 = p1[:, 0].astype(int)
        y0 = p1[:, 1].astype(int)
        nI = (I[sel] - MEAN_I) / STD_I
        nIp = (Ip[sel] - MEAN_I) / STD_I
        gI = nI.mean(axis=3)
        gIp = nIp.mean(axis=3)
        i1 = np.stack([gI[j, y:y + P, x:x + P] for j, (x, y) in enumerate(zip(x0, y0))])[..., None]
        i2 = np.stack([gIp[j, y:y + P, x:x + P] for j, (x, y) in enumerate(zip(x0, y0))])[..., None]
        idx = np.stack([((yy + y) * W + (xx + x)).reshape(-1) for x, y in zip(x0, y0)]).astype(np.int32)
        feed = {ph["I1"]: i1, ph["I2"]: i2, ph["I"]: nI, ph["Ip"]: nIp,
                ph["pts1"]: p1, ph["gt"]: gt[sel], ph["idx"]: idx}
        t0 = time.time()
        out = sess.run(model.pred_h4p, feed)
        t_net += time.time() - t0
        preds[s:e] = out[:e - s]
    sess.close()
    return preds, t_net / n, ck


def _baseline_worker(args):
    method, img1, img2, p1, g, rho, ecc_iters = args
    cv2.setNumThreads(1)
    from utils import RANSAC_homography as ransac_h
    from utils import direct_homography as direct_h
    import contextlib
    import io
    pts1 = p1.reshape(4, 2)
    pts2 = pts1 + g.reshape(4, 2)
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        if method == "identity":
            pred, nf = np.zeros((1, 4, 2)), 0
        elif method == "ECC":
            pred, _, nf = direct_h.find_homography(img1, img2, pts1, pts2, visual=False, method="ECC",
                                                   num_iterations=ecc_iters)
        else:
            pred, _, nf = ransac_h.find_homography(img1, img2, pts1, pts2, visual=False, method=method,
                                                   min_match_count=8)
    dt = time.time() - t0
    pred = np.array(pred, np.float32).reshape(8)
    # upstream homography_conventional_synthetic.py clipping
    pred[pred >= rho] = rho * 2
    pred[pred <= -rho] = -rho * 2
    return pred, int(nf), dt


def run_baseline(method, I, Ip, pts1, gt, rho, ecc_iters, procs):
    I8 = I.astype(np.uint8)
    Ip8 = Ip.astype(np.uint8)
    jobs = [(method, I8[k], Ip8[k], pts1[k], gt[k], rho, ecc_iters) for k in range(len(pts1))]
    with Pool(procs) as pool:
        res = pool.map(_baseline_worker, jobs, chunksize=8)
    preds = np.stack([r[0] for r in res])
    notfound = np.array([r[1] for r in res], bool)
    return preds, notfound, float(np.mean([r[2] for r in res]))


def summarise(name, preds, gt, notfound=None, t=None, batch_bins=128):
    err, fail = bounded(preds, gt)
    raw = np.sqrt(np.mean((preds - gt) ** 2, axis=1))
    if notfound is not None:
        ident = np.sqrt(np.mean(gt ** 2, axis=1))
        err = np.where(notfound, ident, err)
        fail = fail | notfound
    # upstream homography_CNN_synthetic.py takes percentiles over batch means
    nb = len(err) // batch_bins
    batch_means = err[:nb * batch_bins].reshape(nb, batch_bins).mean(axis=1) if nb >= 3 else err
    r = {"method": name, "n": int(len(err)), "mean_rmse": float(err.mean()),
         "fail_percent": float(100 * fail.mean()), "pct_sample": percentiles(err),
         "mean_rmse_unbounded": float(raw.mean()), "pct_sample_unbounded": percentiles(raw),
         "pct_batch%d" % batch_bins: percentiles(batch_means), "sec_per_sample": t}
    print("[eval] %-14s n=%d mean=%.3f fail=%.1f%% per-sample bins(0-30/30-60/60-100)=%s unbounded mean=%.2f bins=%s"
          " batch-%d bins=%s t=%s"
          % (name, r["n"], r["mean_rmse"], r["fail_percent"], ["%.2f" % v for v in r["pct_sample"]],
             r["mean_rmse_unbounded"], ["%.2f" % v for v in r["pct_sample_unbounded"]],
             batch_bins, ["%.2f" % v for v in r["pct_batch%d" % batch_bins]],
             "-" if t is None else "%.4fs" % t), flush=True)
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--rho", type=int, default=45)
    p.add_argument("--ckpt", action="append", default=[], help="NAME=DIR")
    p.add_argument("--baselines", default="identity,SIFT,ECC")
    p.add_argument("--num", type=int, default=0, help="evaluate the first N pairs only")
    p.add_argument("--baseline_num", type=int, default=0, help="first N pairs for the CPU baselines")
    p.add_argument("--do_augment", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=50)
    p.add_argument("--ecc_iters", type=int, default=1000)
    p.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--out", default=os.environ.get("UDH_OUT", "."))
    a = p.parse_args()

    names, pts1, gt = load_split(a.data)
    if a.num:
        names, pts1, gt = names[:a.num], pts1[:a.num], gt[:a.num]
    t0 = time.time()
    I, Ip = prepare(a.data, names, a.seed, a.do_augment)
    print("[eval] %d test pairs loaded (rho=%d, do_augment=%.2f, seed=%d) in %.1fs"
          % (len(names), a.rho, a.do_augment, a.seed, time.time() - t0), flush=True)
    results = []
    for spec in a.ckpt:
        name, d = spec.split("=", 1)
        preds, t, ck = run_network(d, I, Ip, pts1, gt, a.batch)
        print("[eval] %s restored %s" % (name, ck))
        results.append(summarise(name, preds, gt, t=t))
        if a.baseline_num:
            results.append(summarise(name + "@%d" % a.baseline_num, preds[:a.baseline_num], gt[:a.baseline_num]))
    nb = a.baseline_num or len(names)
    for m in [x for x in a.baselines.split(",") if x]:
        t0 = time.time()
        preds, nf, t = run_baseline(m, I[:nb], Ip[:nb], pts1[:nb], gt[:nb], a.rho, a.ecc_iters, a.procs)
        results.append(summarise(m + ("@%d" % nb if a.baseline_num else ""), preds, gt[:nb], nf, t))
        print("[eval] %s wall %.0fs" % (m, time.time() - t0), flush=True)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "eval_rho%d.json" % a.rho), "w") as f:
        json.dump(results, f, indent=1)
    return results


if __name__ == "__main__":
    main()
