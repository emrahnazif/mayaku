"""Auxiliary dense heads: instance masks and keypoints on one shared stride-8 trunk.

Masks follow the dynamic-kernel design of CondInst (Tian et al. 2020, arXiv
2003.05664) and RTMDet-Ins (Lyu et al. 2022, arXiv 2212.07784): the graph emits
a small stride-8 mask feature and, per anchor, the weights of a tiny per-instance
network that the host runs over that feature. Keypoints are regressed per anchor
and refined on the host against a stride-8 heatmap (CenterNet, Zhou et al. 2019,
arXiv 1904.07850). Everything in the graph stays inside the five-op contract.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from mayaku.model.blocks import STRIDES, ConvBN, ConvBNReLU, up2x
from mayaku.model.quant import ResidualQuant

MASK_CH = 16         # channels of the mask feature
COORD_CH = 2         # relative-coordinate channels the host prepends
AUX_STRIDE = STRIDES[0]   # the shared trunk's: keypoint heatmaps, stride-8 masks
MASK4_CH = 16        # width of the stride-4 mask path (`mask_stride` 4)
# the checkpoint prefix of every mask-feature weight (mask_conv / mask, or
# mask_up / mask_skip / mask4): what a change of mask stride replaces
MASK_KEYS = "aux.mask"
# Per-instance mask head applied on the host: three 1x1 layers
# (MASK_CH + COORD_CH) -> 8 -> 8 -> 1 with biases, ReLU between. The kernel
# controller emits exactly this many numbers per anchor.
KERNEL_LAYOUT = ((MASK_CH + COORD_CH, 8), (8, 8), (8, 1))
KERNEL_PARAMS = sum(i * o + o for i, o in KERNEL_LAYOUT)   # 233


class AuxBranch(nn.Module):
    """Instance masks and keypoints on one shared stride-8 trunk.

    Trunk: P5 through a 1x1 and 2x nearest upsampling added to P4's 1x1, then
    2x nearest upsampling added to P3's 3x3, one ReLU.

      mask   (B, 16, H/s, W/s)     raw mask feature at the mask stride s; the
                                   host applies each detection's 233 kernel
                                   numbers to it
      ker_l  (B, 233, h_l, w_l)    dynamic-kernel controller per level
      heat   (B, K+2, H/8, W/8)    K keypoint heatmaps + 2 offset channels
      kpt_l  (B, 3K, h_l, w_l)     per-anchor (dx, dy, visibility) x K

    `arm` says where the per-anchor outputs (ker, kpt) read from: the
    detection head's box tower ("box_tower"), or a separate one-conv tower per
    level ("tower").

    `mask_stride` 4 builds the mask feature a level finer, U-Net style: the
    trunk through a 1x1, 2x nearest upsampling, plus a 1x1 of the backbone's
    stride-4 stem output (`stem` channels), one ReLU, and a 3x3 readout. Only
    contract ops (`mayaku.model.contract`): conv 1x1 / 3x3, nearest resize,
    add, ReLU. Its readout is `mask4`, so a stride-8 checkpoint's `mask`
    weights never load into it with the wrong shape.

    A plain container, so `fuse_tree` folds its ConvBNs; the output 1x1s are
    biased convolutions with no norm. The branch is detachable: a checkpoint
    with it loads into a model without it and back, see `load_weights`.
    """

    def __init__(self, cin, head_in, seg=True, kpt=0, arm="box_tower", width=64,
                 mask_stride=AUX_STRIDE, stem=0):
        super().__init__()
        self.seg, self.kpt, self.arm = seg, kpt, arm
        c3, c4, c5 = cin[:3]   # the trunk reads strides 8-32; a stride-64 level only adds a kernel map
        self.p3 = ConvBN(c3, width, 3)
        self.p4 = ConvBN(c4, width, 1)
        self.p5 = ConvBN(c5, width, 1)
        # Top-down FPN order (`up2x` distributes over `+`): every add is
        # conv + quantized upsampled skip, as in `FPGStage`, so int8 runtimes
        # fuse both adds into `p4` and `p3` with one fewer Resize.
        self.rq_p4, self.rq_p5 = ResidualQuant(), ResidualQuant()
        # two 1x1s on the same trunk output (a runtime may merge them into
        # one conv, by the same block-separability SPPFAdd relies on)
        self.mask_conv = ConvBNReLU(width, width, 3) if seg else None
        self.mask = self.mask4 = self.mask_up = self.mask_skip = None
        if seg and mask_stride == AUX_STRIDE:
            self.mask = nn.Conv2d(width, MASK_CH, 1)
        elif seg:
            assert mask_stride == AUX_STRIDE // 2 and stem > 0, (mask_stride, stem)
            self.mask_up = ConvBN(width, MASK4_CH, 1)
            self.mask_skip = ConvBN(stem, MASK4_CH, 1)
            self.mask4 = nn.Conv2d(MASK4_CH, MASK_CH, 3, padding=1)
            self.rq_mask = ResidualQuant()
        self.heat = nn.Conv2d(width, kpt + 2, 1) if kpt else None
        self.tower = None
        if arm == "tower":
            self.tower = nn.ModuleList(ConvBNReLU(c, width, 3) for c in cin)
        pin = [width] * len(cin) if arm == "tower" else list(head_in)
        self.ker = nn.ModuleList(nn.Conv2d(c, KERNEL_PARAMS, 1) for c in pin) if seg else None
        self.kp = nn.ModuleList(nn.Conv2d(c, 3 * kpt, 1) for c in pin) if kpt else None
        for ml in (self.ker, self.kp):
            for m in ml or []:
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)
        if kpt:
            # heatmap channels start at a low prior, like the classifier
            with torch.no_grad():
                self.heat.bias[:kpt].fill_(math.log(0.01 / 0.99))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys,
                              unexpected_keys, error_msgs):
        # Checkpoints trained before top-down trunk association kept the
        # (p4 + up2x(p5)) range on `rq_sum`; `rq_p4` now quantizes that sum.
        if self.rq_p4.act_fq is not None:
            for s in ("mn", "mx"):
                old = prefix + "rq_sum.act_fq." + s
                if old in state_dict:
                    state_dict[prefix + "rq_p4.act_fq." + s] = state_dict.pop(old)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys,
                                      unexpected_keys, error_msgs)

    def forward(self, feats, boxes, stem):
        """Outputs in `mayaku.model.detector.output_names` order.

        feats: neck outputs fine to coarse; boxes: per-level box-tower
        outputs (unused when `arm` is "tower"); stem: the backbone's stride-4
        output (read by stride-4 masks only)."""
        p4 = self.p4(feats[1]) + self.rq_p5(up2x(self.p5(feats[2])))
        f = F.relu(self.p3(feats[0]) + self.rq_p4(up2x(p4)))
        per = boxes if self.tower is None else [t(x) for t, x in zip(self.tower, feats, strict=True)]
        out = []
        if self.seg:
            mf = self.mask_conv(f)
            if self.mask4 is None:
                m = self.mask(mf)
            else:
                m = self.mask4(F.relu(self.mask_skip(stem) + self.rq_mask(up2x(self.mask_up(mf)))))
            out += [m] + [k(x) for k, x in zip(self.ker, per, strict=True)]
        if self.kpt:
            out += [self.heat(f)] + [k(x) for k, x in zip(self.kp, per, strict=True)]
        return out

    def readouts(self):
        return ([m for m in (self.mask, self.mask4, self.heat) if m is not None]
                + list(self.ker or []) + list(self.kp or []))
