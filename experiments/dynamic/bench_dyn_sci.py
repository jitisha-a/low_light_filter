#!/usr/bin/env python3
"""
Dynamic-bag benchmark: SCI + classical.

    python3 experiments/dynamic/bench_dyn_sci.py ~/exp_bags/exp_dyn_dim_1cms_01 --condition dim [--device cuda]
"""
import bench_dyn_common as dyn
from bench_sci import SCIStage

if __name__ == '__main__':
    dyn.main(lambda dev, th: SCIStage(dev, th),
             'Dynamic-bag benchmark: SCI + classical', default_device='cpu')
