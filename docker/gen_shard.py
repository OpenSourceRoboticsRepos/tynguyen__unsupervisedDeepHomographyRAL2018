#!/usr/bin/env python3
"""Run upstream utils/gen_synthetic_data.py with a fixed random seed.

usage: gen_shard.py SEED [gen_synthetic_data.py arguments...]
"""
import os
import random
import runpy
import sys

import numpy as np

CODE = os.environ.get("UDH_CODE", "/opt/udh/code")
seed = int(sys.argv[1])
random.seed(seed)
np.random.seed(seed)
sys.path.insert(0, os.path.join(CODE, "utils"))
sys.argv = ["gen_synthetic_data.py"] + sys.argv[2:]
runpy.run_path(os.path.join(CODE, "utils", "gen_synthetic_data.py"), run_name="__main__")
