"""Exact deployed form of the legacy three-branch TBNRV0d4_fp network."""

import torch

from .tbnr_arch import TBNRV0d4
from utils.registry import ARCH_REGISTRY


@ARCH_REGISTRY.register()
class TBNRV0d4ReparamExact(TBNRV0d4):
    """Merged RepConv branches with source zero padding and bilinear upsampling."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for module in self.modules():
            if hasattr(module, 'padding_mode'):
                module.padding_mode = 'zeros'

    def forward(self, x_cur, hidden0):
        x_c = self.inc_c(x_cur)
        d0_c = self.dconv0_c(x_c)
        if hidden0 is None:
            hidden0 = torch.zeros(
                (d0_c.shape[0], 32, d0_c.shape[2], d0_c.shape[3]),
                device=d0_c.device, dtype=d0_c.dtype)
        cat_c = torch.cat((d0_c, hidden0), 1)
        d1_c = self.dconv1_c(cat_c)
        up1 = self.up(self.conv2(d1_c))
        hidden0_cur = self.conv3(torch.cat((cat_c, up1), 1))
        up0 = self.up(hidden0_cur)
        conv4 = self.conv4(torch.cat((x_c, up0), 1))
        out = self.outc(conv4)
        out = self.act(out * (1 - self.addback_ratio) + x_cur)
        return out, hidden0_cur
