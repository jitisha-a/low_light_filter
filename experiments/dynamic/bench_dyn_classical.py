#!/usr/bin/env python3
"""
Dynamic-bag benchmark: classical pipeline only (no model) - the baseline.

    python3 experiments/dynamic/bench_dyn_classical.py ~/exp_bags/exp_dyn_dim_1cms_01 --condition dim
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'static'))  # shared bench_* modules

import bench_common as bc
import bench_dyn_common as dyn

if __name__ == '__main__':
    dyn.main(lambda dev, th: bc.ModelStage(),
             'Dynamic-bag benchmark: classical only (baseline)', default_device='cpu')
