#!/usr/bin/env python3
"""
Dynamic-bag benchmark: MobileIE + classical.

    python3 experiments/dynamic/bench_dyn_mobileie.py ~/exp_bags/exp_dyn_dim_1cms_01 --condition dim [--device cuda]
"""
import bench_dyn_common as dyn
from bench_mobileie import MobileIEStage

if __name__ == '__main__':
    dyn.main(lambda dev, th: MobileIEStage(dev, th),
             'Dynamic-bag benchmark: MobileIE + classical', default_device='auto')
