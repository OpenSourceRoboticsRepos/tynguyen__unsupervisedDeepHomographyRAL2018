#!/usr/bin/env bash
# Copy the upstream code to $1 and port it minimally to Python 3 / TF 1.15 / OpenCV 4.
# The upstream files in the repository are never modified; only the copy is patched.
set -euo pipefail
SRC=${2:-/src/code}
DST=$1
cp -r "$SRC" "$DST"
cd "$DST"
# Python 2 print statements etc. (gen_*_data.py, direct_homography.py)
python3 -m lib2to3 -w -n -f print -f except -f xrange utils/gen_synthetic_data.py utils/gen_real_data.py utils/direct_homography.py >/dev/null 2>&1
# Python 3: the file list is text, the numeric files stay binary for np.savetxt
sed -i "s/f_file_list = open(args.filenames_file, 'ab')/f_file_list = open(args.filenames_file, 'a')/; s/f_file_list = open(args.test_filenames_file, 'ab')/f_file_list = open(args.test_filenames_file, 'a')/" utils/gen_synthetic_data.py
# OpenCV >= 4.4 has SIFT in the main module
sed -i 's/cv2.xfeatures2d.SIFT_create()/cv2.SIFT_create()/' utils/RANSAC_homography.py
# Hard-coded author paths and step count -> environment variables
sed -i 's|^DATA_PATH = "/home/tynguyen/pose_estimation/data/synthetic/" + str(RHO) + ./.|DATA_PATH = os.environ.get("UDH_DATA", "/data/synthetic/") + str(RHO) + "/"|' homography_CNN_synthetic.py homography_conventional_synthetic.py
sed -i "s|^MAIN_LOG_PATH = '../'|MAIN_LOG_PATH = os.environ.get('UDH_OUT', '../')|" homography_CNN_synthetic.py
sed -i 's|^    num_total_steps = 150000|    num_total_steps = int(os.environ.get("UDH_NUM_STEPS", "150000"))|' homography_CNN_synthetic.py
grep -q 'UDH_DATA' homography_CNN_synthetic.py
grep -q 'UDH_NUM_STEPS' homography_CNN_synthetic.py
grep -q "UDH_OUT" homography_CNN_synthetic.py
python3 -m py_compile ./*.py utils/*.py
# utils.py asks `stty size` at import, which fails without a terminal (docker run without -t)
sed -i "s|^_, term_width = os.popen('stty size', 'r').read().split()|term_width = str(__import__('shutil').get_terminal_size((100, 24)).columns)|" utils/utils.py
grep -q "get_terminal_size" utils/utils.py
# gen_synthetic_data.py creates its default output folder under /Earthbyte at start-up
sed -i 's|^  DATA_PATH = "/Earthbyte/tynguyen/docker_folder/pose_estimation/data/synthetic/" + str(RHO) + ./.|  DATA_PATH = os.environ.get("UDH_DATA", "/data/synthetic/") + str(RHO) + "/"|' utils/gen_synthetic_data.py
grep -q 'UDH_DATA' utils/gen_synthetic_data.py
# numpy >= 1.18 rejects expand_dims(1-D, 2); numpy 1.14 treated it as the last axis
sed -i 's/np.expand_dims(\(w[abcd]\), 2)/np.expand_dims(\1, -1)/' utils/numpy_spatial_transformer.py
grep -q 'np.expand_dims(wd, -1)' utils/numpy_spatial_transformer.py
