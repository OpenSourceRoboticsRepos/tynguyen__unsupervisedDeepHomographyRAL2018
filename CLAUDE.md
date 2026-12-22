# CLAUDE.md

## What this is

Code for "Unsupervised Deep Homography: A Fast and Robust Homography Estimation Model"
(Nguyen, Chen, Shivakumar, Taylor, Kumar; RA-L 2018, arXiv 1709.03966). A VGG-style network
regresses the 4-point homography (corner offsets) between two 128x128 patches; the
unsupervised variant is trained with an L1 photometric loss through a differentiable DLT and
spatial transformer, the supervised baseline (DeTone et al.) with the corner-offset L2 loss.
Baselines: identity, SIFT/ORB + RANSAC, ECC (OpenCV).

Upstream stack: Python 2.7, TensorFlow 1.4 (tf.contrib.slim, queue runners), OpenCV 3.4.
The released checkpoints (Google Drive) and the aerial dataset are no longer available.

## Layout

- `code/homography_CNN_synthetic.py` train/test on synthetic MS-COCO pairs (`--loss_type l1_loss`
  unsupervised, `h_loss` supervised); `homography_CNN_real.py` the aerial (private) data.
- `code/homography_model.py` network, tensor DLT, spatial transformer, losses.
- `code/dataloader.py` queue-based loader, standardisation and illumination augmentation.
- `code/utils/gen_synthetic_data.py` makes pairs from raw images (rho = max corner shift).
- `code/homography_conventional_synthetic.py`, `code/utils/RANSAC_homography.py`,
  `code/utils/direct_homography.py` feature-based and ECC baselines.

## Docker (replication files, all outside the upstream tree except this file)

- `Dockerfile`: `nvcr.io/nvidia/tensorflow:23.03-tf1-py3` (TF 1.15, Python 3.8, works on Ampere),
  OpenCV 4.7 headless, scikit-image 0.19. `docker/port_py3.sh` copies `code/` to
  `/opt/udh/code` and patches the copy only: print statements, text-mode file list,
  `cv2.SIFT_create`, author paths -> `UDH_DATA`/`UDH_OUT`, step count -> `UDH_NUM_STEPS`,
  `stty size` at import, numpy `expand_dims` axis.
- `docker/fetch_coco.py SPLIT OUT N`: first N images (sorted names) of an official COCO 2014
  split; names come from the zip central directory by HTTP range requests.
- `docker/gen_data.sh MODE RAW OUT NUM [RHO SHARDS SEED]`: upstream generator in parallel
  seeded shards (2 pairs per image).
- `docker/train.sh LOSS STEPS OUT`: upstream training script on one GPU (`--num_gpus 1`).
- `docker/eval_synthetic.py`: deterministic evaluation of checkpoints and baselines on the
  same augmented test pairs; bounded 4pt RMSE, 0-30/30-60/60-100 % percentile means
  (per sample and, as upstream does for networks, over batch-of-128 means).
- `docker/run_demo.sh` (default CMD): small end-to-end demo, prints `[demo] RESULT: PASS|FAIL`.

```bash
docker build -t osrr/tynguyen__unsuperviseddeephomographyral2018:demo .
docker run --rm --gpus all --shm-size=2g osrr/tynguyen__unsuperviseddeephomographyral2018:demo
# full pipeline, data in <data>:
docker run --rm -v <data>:/data IMG python3 /src/docker/fetch_coco.py train2014 /data/coco/train2014 25000
docker run --rm -v <data>:/data IMG bash /src/docker/gen_data.sh train /data/coco/train2014 /data/synthetic/45 50000 45 12
docker run --rm --gpus all --shm-size=2g -v <data>:/data IMG bash /src/docker/train.sh l1_loss 10000 /data/runs/unsup
docker run --rm --gpus all -v <data>:/data IMG python3 /src/docker/eval_synthetic.py --data /data/synthetic/45/ \
  --ckpt unsup=/data/runs/unsup/models/l1_loss_normalize --baselines identity,SIFT,ORB,ECC
```

A CPU-only path exists (TF falls back to CPU with soft placement) but training is impractical.
