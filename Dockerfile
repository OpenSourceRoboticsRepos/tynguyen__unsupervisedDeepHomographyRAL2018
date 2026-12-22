# Replication image for "Unsupervised Deep Homography" (Nguyen et al., RA-L 2018).
#
# The upstream code targets Python 2.7 + TensorFlow 1.4. This image uses NVIDIA's
# TF 1.15 container (works on Ampere GPUs) and a minimally ported copy of code/ in
# /opt/udh/code (docker/port_py3.sh; the repository files are not modified).
#
# Build:  docker build -t osrr/tynguyen__unsuperviseddeephomographyral2018:demo .
# Demo:   docker run --rm --gpus all osrr/tynguyen__unsuperviseddeephomographyral2018:demo
#         (downloads ~15 MB of MS-COCO 2014 test images, generates 200 synthetic
#          pairs (rho 45) and evaluates identity, SIFT+RANSAC and ECC on them;
#          prints "[demo] RESULT: PASS|FAIL")
#         Add -v <ckpts>:/ckpt:ro with subfolders unsup/ and sup/ (TF checkpoints)
#         (made with docker/train.sh) to evaluate the networks as well.
# Full pipeline (see CLAUDE.md): docker/fetch_coco.py ->
#         docker/gen_data.sh -> docker/train.sh -> docker/eval_synthetic.py
FROM nvcr.io/nvidia/tensorflow:23.03-tf1-py3

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 MPLBACKEND=Agg \
    TF_CPP_MIN_LOG_LEVEL=2 UDH_CODE=/opt/udh/code UDH_DATA=/data/synthetic/

RUN pip install --no-cache-dir opencv-python-headless==4.7.0.72 scikit-image==0.19.3

COPY . /src
RUN mkdir -p /opt/udh && bash /src/docker/port_py3.sh /opt/udh/code /src/code \
    && useradd -m -u 1000 udh && mkdir -p /data /work && chown udh:udh /data /work

USER udh
WORKDIR /work
CMD ["bash", "/src/docker/run_demo.sh"]
