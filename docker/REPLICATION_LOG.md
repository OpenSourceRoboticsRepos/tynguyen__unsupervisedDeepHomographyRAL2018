---
venue: RAL
year: 2018
repo: tynguyen__unsupervisedDeepHomographyRAL2018
url: https://github.com/tynguyen/unsupervisedDeepHomographyRAL2018
commit: 402248e
paper: "Unsupervised Deep Homography: A Fast and Robust Homography Estimation Model"
languages: Python
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, .dockerignore, docker/port_py3.sh, docker/fetch_coco.py, docker/gen_data.sh, docker/gen_shard.py, docker/train.sh, docker/eval_synthetic.py, docker/run_demo.sh
base_image: nvcr.io/nvidia/tensorflow:23.03-tf1-py3
gpu_required: optional
data: downloaded MS-COCO 2014 subset from the official server (25,000 train2014 + 2,500 test2014 images, 4.4 GB) -> 50,000 train / 5,000 test synthetic pairs at rho 45 (3.7 GB)
demo: fetches 100 COCO test2014 images, generates 200 rho-45 pairs and evaluates identity, SIFT+RANSAC and ECC (and the unsupervised/supervised networks when checkpoints are mounted at /ckpt), bounded 4pt-homography RMSE
run_command: docker build -t osrr/tynguyen__unsuperviseddeephomographyral2018:demo . && docker run --rm --gpus all [-v <ckpt>/unsup:/ckpt/unsup:ro -v <ckpt>/sup:/ckpt/sup:ro] osrr/tynguyen__unsuperviseddeephomographyral2018:demo
result: partial
result_detail: "released checkpoints are dead Drive links (404); retrained 8k of 300k steps, rho 45, 5000 pairs: unsupervised mean bounded RMSE 20.08 vs supervised 14.40, identity 25.99, SIFT 9.99, ECC 16.17 (1000 pairs); batch-128 bins unsup 19.2/20.0/20.7, sup 13.7/14.4/14.9 vs paper Fig. 3 ~13.5/13.8/14.5 and ~11/11.8/12.5; pre-set criterion not met (unsup worse than ECC, 39 % worse than supervised); identity and SIFT bins agree with Fig. 3, ECC bins do not (0.8/15.8/43.3 vs ~14/22.5/35.5)"
fixes: Python 2 -> 3 port of a copy (print statements, text-mode file list); cv2.xfeatures2d.SIFT_create -> cv2.SIFT_create; stty size at import fails without a TTY; numpy expand_dims(1-D, 2) rejected by numpy >= 1.18; author paths and the hard-coded 150k step count -> environment variables; checkpoint saved as <model_dir>/model.ckpt via --model_name /model.ckpt; --num_gpus 1; deterministic evaluator instead of the multithreaded random test queue; COCO subset fetched by HTTP range requests
image_size: 16.5 GB
build_minutes: 16
work_minutes: 170
date: "2026-12-22"
---

## Summary

The paper trains a VGG-style network to regress the 4-point homography (corner offsets)
between two 128x128 patches. The unsupervised version learns from an L1 photometric loss
through a differentiable DLT and spatial transformer. The comparison methods are the
supervised network of DeTone et al. (same architecture, corner-offset loss), SIFT/ORB with
RANSAC, ECC, and the identity. The claim tested here is the synthetic MS-COCO result
(Fig. 3): the unsupervised network is comparable to the supervised one and better than the
traditional methods, especially at large displacement (65 % overlap).

The released checkpoints are gone: both Google Drive folders in the README return HTTP 404,
and upstream issue #34 (2024) reports the same. The aerial dataset was never public
(company privacy, README). So both networks were retrained from scratch on a reduced
schedule. Each got 8,000 steps at batch 128 on one RTX 3080 Laptop, on 50,000 COCO pairs.
The paper used 300,000 steps on 2 GPUs (~30 h) and 100,000 pairs; supervised was stopped
at 150k.

What the reduced run shows:

- The pipeline works end to end: data generation, both trainings, DLT and spatial
  transformer, and evaluation.
- The identity and SIFT percentile bins agree with Fig. 3. The ECC bins do not: ours are
  0.79/15.75/43.28 (unbounded) against ~14/22.5/35.5 read off the figure.
- At 2.7 % of the paper's schedule, the unsupervised network beats identity but is worse
  than ECC and 39 % worse than the supervised network.
- The criterion written before the run is not met. Undertraining is a plausible cause, not a
  demonstrated one: the unsupervised loss was still falling at the end.

Result: partial.

Earlier status: none. This is the first log for this repository; it came from the
`nn_training` queue.

## Repository

- `code/homography_CNN_synthetic.py`: train or test on synthetic pairs (`--loss_type l1_loss`
  for unsupervised, `h_loss` for supervised). `code/homography_model.py` holds the network,
  tensor DLT, spatial transformer and losses. `code/dataloader.py` is a TF1 queue loader
  with standardisation and illumination augmentation.
- `code/utils/gen_synthetic_data.py`: pair generator (DeTone et al. protocol: 240x320 image,
  128x128 patch, corners perturbed by up to rho pixels, 2 pairs per COCO image).
- `code/homography_conventional_synthetic.py` with `utils/RANSAC_homography.py` and
  `utils/direct_homography.py`: SIFT, ORB and ECC baselines.
- Upstream stack: Python 2.7, TensorFlow 1.4, OpenCV 3.4, two GPUs (`--num_gpus 2` default).
  No Dockerfile.

## Steps

1. **Paper and target.** Took the arXiv v3 PDF and its text. The target is Fig. 3, 65 %
   overlap panel, which is rho = 45 (the repo default). Two facts support that mapping: the
   identity curve matches this panel, and upstream issue #26 reports the released models at
   rho 45 in this range. Values read off the plot (approximate, ±0.5), as RMSE for the
   0-30 / 30-60 / 60-100 % performance-percentile bins:

   | Method | 0-30 % | 30-60 % | 60-100 % |
   |---|---|---|---|
   | Identity | 21 | 25.5 | 30 |
   | SIFT | 0.5 | 1.5 | 55 |
   | ECC | 14 | 22.5 | 35.5 |
   | Supervised | 11 | 11.8 | 12.5 |
   | Unsupervised | 13.5 | 13.8 | 14.5 |

   Issue #26 (2020, with the then-available released checkpoints, rho 45) gives:

   | Released model | Mean bounded RMSE | Bins (0-30 / 30-60 / 60-100 %) |
   |---|---|---|
   | Supervised | 12.24 | 11.57 / 12.17 / 12.80 |
   | Unsupervised | 14.20 | 13.36 / 14.08 / 14.91 |

2. **Pass criterion, written before training.** The reduced-schedule unsupervised model must:
   - have a mean bounded RMSE below ECC and below identity;
   - be within about 20 % of the supervised model trained on the same schedule;
   - beat SIFT in the 60-100 % bin.

   Absolute numbers were expected to be worse than Fig. 3 (partial in that case).
3. **Weights.** `gdown` failed, so I tried the folder, embedded-view and open URLs with curl.
   All return 404 for both folder IDs. No other copy is linked from the repo or its issues.
4. **Image.** Base `nvcr.io/nvidia/tensorflow:23.03-tf1-py3` (TF 1.15.5, Python 3.8, CUDA 12,
   supports sm_86), plus `opencv-python-headless==4.7.0.72` and `scikit-image==0.19.3`.
   `docker/port_py3.sh` copies `code/` to `/opt/udh/code` and patches only the copy:
   - `lib2to3` print/except fixes;
   - `open(..., 'ab')` changed to `'a'` for the text file list;
   - `cv2.SIFT_create`;
   - `DATA_PATH`/`MAIN_LOG_PATH`/step count read from `UDH_DATA`/`UDH_OUT`/`UDH_NUM_STEPS`.

   Errors found while running, each fixed in the port script:
   - `utils.py:126` runs `stty size` at import: `ValueError: not enough values to unpack`
     without a TTY.
   - `gen_synthetic_data.py` creates `/Earthbyte/...` at start-up:
     `PermissionError: '/Earthbyte'`.
   - `numpy_spatial_transformer.py:88` `np.expand_dims(wa, 2)` on a 1-D array:
     `numpy.AxisError` (numpy 1.14 treated it as the last axis; patched to `-1`).

   Training saves to `model_dir + model_name` without a separator, so `--model_name
   /model.ckpt` is passed. With that, the checkpoint lands in the folder the test code reads.
5. **Data.** The COCO S3 server gave ~15 KB/s per connection, so whole zips (13 GB train)
   were impractical. `docker/fetch_coco.py` reads the image names from the official zip
   central directory with HTTP range requests and fetches the first N sorted images in 48
   threads (~3 MB/s): 2,500 test2014 and 25,000 train2014 images, 4.4 GB, no failures.
   `docker/gen_data.sh` runs the upstream generator in seeded parallel shards: 5,000 test
   pairs (45 s) and 50,000 train pairs (~6 min), rho 45, 240x320 images, 128 patch.
6. **Evaluator.** The upstream test loop draws from a 20-thread shuffle queue with random
   augmentation, so methods never see the same pairs. Its network percentiles are taken over
   **batch means**, while the conventional script uses per-sample values.
   `docker/eval_synthetic.py` instead:
   - rebuilds the test-mode pipeline in numpy with a fixed seed (disjoint gamma, brightness
     and colour shift with probability 0.5, then global standardisation), so every method
     sees identical inputs;
   - runs the upstream `HomographyModel` through placeholders;
   - runs the upstream SIFT/ORB/ECC functions in a 12-process pool;
   - reports the bounded RMSE (an estimate worse than identity is replaced by identity, as
     upstream does) and the unbounded RMSE, each as per-sample bins and as batch-128 bins.

   ECC uses 1,000 iterations, as in the paper (the upstream default is 8). SIFT and ORB use
   all matches with a RANSAC threshold of 5 px, as upstream does.
   Smoke test on 200 pairs: identity 20.27/25.10/29.92 (Fig. 3: 21/25.5/30).
7. **Speed test.** A 600-step unsupervised run took ~0.53 s/step (1.9 it/s, GPU at 100 %,
   8.4 GB). The GPU reached 80 °C within ~2 min. A host watcher pauses the container at
   ≥80 °C and resumes it at ≤65 °C, polling every 10 s; the effective rate was ~1.3 it/s.
   The 4 GPU-hour cap allowed about 8k steps per model, hence 8,000 steps each. LR decay
   follows the upstream formula compressed to 8k steps: unsupervised 1e-4 to 9.2e-5,
   supervised from 5e-4.
8. **Full run, first container (`osrr_udh_full`).**
   - Unsupervised training: 20:44:32Z to 22:22:35Z, exit 0, checkpoint `model.ckpt-7999`.
   - The container then lost the GPU between phases. `train_sup.log` at 22:22:39Z shows
     `failed call to cuInit: CUDA_ERROR_NO_DEVICE`, and `nvidia-smi` inside the container
     gave `Failed to initialize NVML: Unknown Error`, while the host's `nvidia-smi` worked.
     TF fell back silently to the CPU (~570 % CPU, 3 progress lines in 14 min). Is the cause
     a device cgroup reset (for example a systemd daemon-reload)? Not confirmed.
   - The supervised phase was stopped; its CPU log was kept as `train_sup_cpu_aborted.log`.
9. **Second container (`osrr_udh_full2`).** Started at 22:36:57Z with `--gpus all` plus
   explicit `--device` flags for `/dev/nvidia0`, `nvidiactl`, `nvidia-uvm` and
   `nvidia-uvm-tools`. Its script checks `nvidia-smi` and TF GPU availability before each
   phase and exits with code 3 if the GPU is missing. All three checks passed. Supervised
   training ran 22:36:57Z to 00:05:54Z (exit 0), then the evaluations (EXIT 0 at 00:19:25Z).
10. **Thermal pauses.** 48 in the first container and 37 in the second. The watcher paused
    at 80-83 °C (80 °C ×35, 81 ×29, 82 ×16, 83 ×5) and always resumed at 64-65 °C. Total
    GPU training time was about 3.2 h of wall clock including pauses.
11. **Training curves.** Cumulative-average train losses every 1,000 steps:
    - Unsupervised h_loss: 26.0 → 24.4 → 23.4 → 23.0 → 22.4 → 22.0 → 21.6 → 21.3 → 21.0 at
      7,901. L1 went from 0.594 to 0.437 and was still falling.
    - Supervised h_loss: 25.7 → 20.7 → 18.6 → 17.4 → 16.5 → 15.9 → 15.4 → 14.9.
12. **Demo.** `docker/run_demo.sh` is evaluation-only: no training in the demo. It ran with
    the two checkpoints mounted, and again without checkpoints (baselines only, 100 pairs);
    both PASS (see Result).

## Result

Test set: 5,000 rho-45 pairs from COCO test2014. Values are the mean bounded 4pt-homography
RMSE and the 0-30 / 30-60 / 60-100 % bins (source: `docker logs osrr_udh_full2`, kept in
`runs/full2_summary.log` in the scratch dir).

| Method | Mean (bounded) | Fail % | Per-sample bins (bounded) | Per-sample bins (unbounded) | Batch-128 bins (bounded) | Paper Fig. 3, 65 % |
|---|---|---|---|---|---|---|
| Unsupervised (8k steps) | 20.08 | 33.3 | 11.65 / 19.35 / 26.96 | 11.67 / 20.07 / 34.73 | 19.23 / 19.99 / 20.72 | ~13.5 / 13.8 / 14.5 |
| Supervised (8k steps) | 14.40 | 9.3 | 7.45 / 12.41 / 21.11 | 7.45 / 12.42 / 22.24 | 13.69 / 14.35 / 14.93 | ~11 / 11.8 / 12.5 |
| Identity | 25.99 | 100 | 21.01 / 25.55 / 30.06 | same | 25.50 / 25.96 / 26.35 | ~21 / 25.5 / 30 |
| SIFT + RANSAC | 9.99 | 25.8 | 0.59 / 1.33 / 23.55 | 0.59 / 1.33 / 53.57 | 8.68 / 9.78 / 11.03 | ~0.5 / 1.5 / 55 |
| ORB + RANSAC | 10.24 | 20.0 | 0.90 / 2.77 / 22.85 | 0.90 / 2.77 / 43.28 | 8.81 / 10.15 / 11.28 | not plotted |
| ECC, 1000 it. (first 1,000 pairs) | 16.17 | 46.2 | 0.79 / 15.14 / 28.48 | 0.79 / 15.75 / 43.28 | 15.84 / 16.32 / 16.64 | ~14 / 22.5 / 35.5 |

On the same first 1,000 pairs: unsupervised 20.04, supervised 14.47, identity 25.94,
SIFT 9.51.

Time per pair: GPU networks 2.3 ms (unsupervised) and 1.0 ms (supervised) for the forward
pass at batch 50; SIFT 0.15 s, ORB 0.047 s, ECC 6.0 s on one CPU core. The ordering matches
Fig. 4, which is on aerial data.

**Which metric variant is closest to the paper's figure?**
- For the networks, the batch-128 bins: their curves in Fig. 3 are almost flat (13.5-14.5),
  and the released models give the same flat profile under the upstream code (issue #26:
  13.36/14.08/14.91). That code averages the network percentiles over batch means.
- For SIFT, the per-sample unbounded bins: Fig. 3's SIFT 60-100 % value (~55) is
  above the identity (~30), which is only possible without the identity bound. Ours gives
  53.57.
- Identity matches with per-sample bins (bounding does not change it).
- For ECC, no variant matches: per-sample unbounded gives 0.79/15.75/43.28, much better than
  the figure on the easy pairs and worse on the hard ones, and the batch-128 bins are flat.
  The cause was not investigated.

So the paper's figure appears to mix batch-level bins for the networks with per-sample bins
for SIFT and the identity. The percentile curves of the two groups are therefore not directly
comparable; the mean RMSE is the fairest single number.

**Pre-set criterion (unchanged): not met.**
- Unsupervised vs identity: 20.08 < 25.99. Met.
- Unsupervised vs ECC: 20.04 vs 16.17 on the same 1,000 pairs. **Not met.**
- Unsupervised vs supervised: 20.08 / 14.40 = 1.39, i.e. 39 % worse (limit 20 %). **Not met.**
  The paper has the unsupervised model about 8-20 % worse at 65 % overlap; the released
  models were 16 % worse (14.20 / 12.24).
- 60-100 % bin vs SIFT: bounded 26.96 vs 23.55, **not met**. Unbounded 34.73 vs 53.57 is
  met, but that is not the metric fixed in advance.

Compared with the paper's network numbers (batch-128 bins), our supervised model reaches
13.7-14.9 against the paper's ~11-12.5 and the released 11.6-12.8. Our unsupervised model
reaches 19.2-20.7 against ~13.5-14.5. The supervised loss converges much faster per step;
the unsupervised one was still falling at 8k steps. Whether 300k steps would close the gap
is not shown here.

Demo, with the checkpoints mounted (200 pairs from the first 100 COCO test2014 images):

```
[eval] unsupervised   n=200 mean=19.728 fail=30.5% ...
[eval] supervised     n=200 mean=13.417 fail=4.5% ...
[eval] ECC            n=200 mean=15.696 fail=43.5% ... t=6.4347s
[demo] mean bounded 4pt RMSE: unsupervised 19.73, supervised 13.42, identity 26.07, SIFT 9.21, ECC 15.70
[demo] RESULT: PASS (unsupervised < identity)
```

Demo without checkpoints (`DEMO_TEST=50`, 72 s):

```
[demo] no checkpoints mounted at /ckpt: evaluating the baselines only (train with docker/train.sh)
[demo] mean bounded 4pt RMSE: identity 25.94, SIFT 8.15, ECC 14.80
[demo] RESULT: PASS (SIFT < identity)
```

The demo PASS checks only that things run (network or SIFT better than identity). It is
not the replication criterion, which failed.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/tynguyen__unsupervisedDeepHomographyRAL2018.git
cd tynguyen__unsupervisedDeepHomographyRAL2018
IMG=osrr/tynguyen__unsuperviseddeephomographyral2018:demo
docker build -t $IMG .
docker run --rm --gpus all $IMG                      # baseline demo, ~1-2 min
# data (<data> is a writable host folder; ~8 GB)
docker run --rm -v <data>:/data $IMG python3 /src/docker/fetch_coco.py test2014 /data/coco/test2014 2500
docker run --rm -v <data>:/data $IMG python3 /src/docker/fetch_coco.py train2014 /data/coco/train2014 25000
docker run --rm -v <data>:/data $IMG bash /src/docker/gen_data.sh test /data/coco/test2014 /data/synthetic/45 5000 45 10
docker run --rm -v <data>:/data $IMG bash /src/docker/gen_data.sh train /data/coco/train2014 /data/synthetic/45 50000 45 14
# training (8000 steps each here; 150000 is the upstream default, the paper ran 300000)
docker run --rm --gpus all --shm-size=2g -v <data>:/data $IMG bash /src/docker/train.sh l1_loss 8000 /data/runs/unsup
docker run --rm --gpus all --shm-size=2g -v <data>:/data $IMG bash /src/docker/train.sh h_loss 8000 /data/runs/sup
# evaluation
docker run --rm --gpus all -v <data>:/data $IMG python3 /src/docker/eval_synthetic.py --data /data/synthetic/45/ \
  --ckpt unsupervised=/data/runs/unsup/models/l1_loss_normalize --ckpt supervised=/data/runs/sup/models/h_loss_normalize \
  --baselines identity,SIFT,ORB --out /data/eval_all
docker run --rm --gpus all -v <data>:/data $IMG python3 /src/docker/eval_synthetic.py --data /data/synthetic/45/ \
  --ckpt unsupervised=/data/runs/unsup/models/l1_loss_normalize --baselines identity,SIFT,ECC --baseline_num 1000 --out /data/eval_1000
# demo on trained checkpoints
docker run --rm --gpus all -v <data>/runs/unsup/models/l1_loss_normalize:/ckpt/unsup:ro \
  -v <data>/runs/sup/models/h_loss_normalize:/ckpt/sup:ro $IMG
```

The `checkpoint` index file written by TF stores absolute paths. To mount a checkpoint
folder elsewhere, edit it to relative names (`model_checkpoint_path: "model.ckpt-7999"`).
If a container loses the GPU mid-run (see Steps 8 and 9), add explicit
`--device /dev/nvidia*` flags.

## Limitations / notes

- **Released checkpoints and aerial data are unavailable.** The Drive links return 404 and
  the aerial set was never released. So Fig. 4 and Fig. 6 (aerial accuracy and speed) and
  the paper's headline "unsupervised beats supervised on real data" were not tested. The
  synthetic result rests on a retrain at 2.7 % of the paper's schedule.
- **Single seed.** One training run per model, not seeded: the upstream TF graph and
  20-thread queue are not deterministic. Train set: 50k pairs (paper 100k).
- **Hardware differences.** Batch 128 on one GPU instead of 64+64 split over two (same
  effective batch). TF 1.15 and CUDA 12 instead of TF 1.4. OpenCV 4.7 SIFT instead of
  3.4 xfeatures2d. Upstream SIFT casts float descriptors to uint8; that is kept.
- **Only one overlap level.** Only rho 45 (65 % overlap) was evaluated; the 85 % and 75 %
  panels were not.
- **Batch-128 bins.** Our evaluator computes them over fixed consecutive batches of the
  seeded test set, not over the upstream random queue (3 passes).
- **GPU loss and restart.** The first container lost GPU access after the unsupervised
  phase, and TF silently ran on the CPU. The supervised phase was restarted in a new
  container with explicit device nodes and a GPU check before each phase. The unsupervised
  checkpoint from the first container was kept (it finished on the GPU).
- **Thermal pauses.** 85 pauses in total kept the GPU at or below 83 °C. They lengthen wall
  time but do not change the computation.
- **CPU-only path.** It exists (TF soft placement): the baseline demo needs no GPU, and
  evaluating the networks on CPU should work, though it was not timed. Training on CPU is
  impractical (~3 progress lines in 14 min in the aborted run).
- **Image size.** 16.5 GB, almost all of it the NGC base.
- **Scratch.** Checkpoints and data stay in the scratch dir, not in the fork. Only scripts to
  fetch and regenerate them are published.
