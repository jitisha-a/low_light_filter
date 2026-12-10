#!/usr/bin/env python3
"""
Static-bag benchmark: classical pipeline only (no model) - the baseline that the
"model adds X ms" numbers are measured against.  Needs no torch.

    python3 experiments/static/bench_classical.py ~/bags/static_dark_01 --condition dark --id 23
"""
import bench_common as bc

if __name__ == '__main__':
    bc.main(lambda dev, th: bc.ModelStage(),
            'Static-bag benchmark: classical only (baseline)', default_device='cpu')
