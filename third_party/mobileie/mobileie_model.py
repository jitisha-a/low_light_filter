"""
MobileIE low-light enhancement network -- inference-only (re-parameterized) version.

Vendored from AVC2-UESTC/MobileIE (Apache-2.0, see LICENSE in this folder),
commit 7030d12, files model/lle.py (MobileIELLENetS) and model/utils.py (FSTS).
Nothing about the maths is changed. Only the two classes needed to run the
pretrained *_best_slim.pkl checkpoints are kept, so none of the training-only
code (MBRConv branches, IWO, DropBlock) has to be copied over.

Why only the "S" (slim) class: during training MobileIE uses multi-branch
convs (MBRConv). After training, each multi-branch block is folded into one
ordinary nn.Conv2d ("re-parameterization"). The pretrained .pkl files in
pretrain/ are already folded, so they load straight into this plain-conv
network (~4K parameters).

Named mobileie_model.py (not model.py) on purpose, so it can't shadow the
vendored model.py files from Zero-DCE++ and SCI on sys.path.
"""
import torch
import torch.nn as nn


class FSTS(nn.Module):
    """Feature Self-Transform (slim). Output = (w1 * f(x)) * (w2 * f(x)) + bias,
    i.e. a learned square of the features, which adds non-linearity cheaply."""

    def __init__(self, block1, channels):
        super(FSTS, self).__init__()
        self.block1 = block1
        self.weight1 = nn.Parameter(torch.randn(1))
        self.weight2 = nn.Parameter(torch.randn(1))
        self.bias = nn.Parameter(torch.randn((1, channels, 1, 1)))

    def forward(self, x):
        x1 = self.block1(x)
        weighted_block1 = self.weight1 * x1
        weighted_block2 = self.weight2 * x1
        return weighted_block1 * weighted_block2 + self.bias


class MobileIELLENetS(nn.Module):
    """Input: RGB tensor (N, 3, H, W) in [0, 1].
    Output: enhanced RGB tensor (N, 3, H, W), NOT clamped -- clamp to [0, 1]
    after (the original test/demo code does .clip(0, 1)).
    All convs are same-padded and the attention uses global pooling, so any
    H/W works (no crop or resize needed)."""

    def __init__(self, channels=12):
        super(MobileIELLENetS, self).__init__()
        self.head = FSTS(
            nn.Sequential(
                nn.Conv2d(3, channels, 5, 1, 2),
                nn.PReLU(channels),
                nn.Conv2d(channels, channels, 3, 1, 1)
            ),
            channels
        )
        self.body = FSTS(
            nn.Conv2d(channels, channels, 3, 1, 1),
            channels
        )
        self.att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels, 1),
            nn.Sigmoid()
        )
        self.att1 = nn.Sequential(
            nn.Conv2d(1, channels, 1, 1),
            nn.Sigmoid()
        )
        self.tail = nn.Conv2d(channels, 3, 3, 1, 1)

    def forward(self, x):
        x0 = self.head(x)
        x1 = self.body(x0)
        x2 = self.att(x1)                                           # global (channel) attention
        max_out, _ = torch.max(x2 * x1, dim=1, keepdim=True)        # local (spatial) cue
        x3 = self.att1(max_out)                                     # local attention
        x4 = torch.mul(x3, x2) * x1
        return self.tail(x4)
