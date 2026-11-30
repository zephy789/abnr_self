import torch
import torch.nn as nn

from .arch_util import default_init_weights
from utils.registry import ARCH_REGISTRY

def _fake_quant_tensor(x, bits):
    if not bits:
        return x
    qmax = float(2 ** (bits - 1) - 1)
    scale = x.detach().abs().amax().clamp_min(1e-8) / qmax
    return (torch.round(x / scale).clamp(-qmax, qmax) * scale).detach() + x - x.detach()

class TensorQuantizer(nn.Module):
    """Stateless signed STE fake quantizer used by DorefaQuantizerAdv."""
    def __init__(self, bits=8):
        super().__init__()
        self.bits = int(bits)

    def forward(self, x):
        return _fake_quant_tensor(x, self.bits)

def _adv_q(x, owner, bits=None):
    bits = bits if bits is not None else getattr(owner, 'adv_tensor_quant_bits', 0)
    return _fake_quant_tensor(x, bits)

class RepConvAct(nn.Module):
    """Three-branch train-time conv, fusable to one Conv2d for deployment."""
    def __init__(self, in_ch, out_ch, kernel=3, padding=1, stride=1):
        super().__init__()
        self.conv_a = nn.Conv2d(in_ch, out_ch, kernel, stride, padding)
        self.conv_b = nn.Conv2d(in_ch, out_ch, kernel, stride, padding)
        self.conv_c = nn.Conv2d(in_ch, out_ch, kernel, stride, padding)
        self.act = nn.ReLU(inplace=True)
        default_init_weights([self.conv_a, self.conv_b, self.conv_c], 0.25)

    def forward(self, x):
        return self.act(_adv_q(_fake_quant_tensor(_adv_q(self.conv_a(x), self) + _adv_q(self.conv_b(x), self) + _adv_q(self.conv_c(x), self), getattr(self, "tensor_quant_bits", 0)), self))

class RepConvLinear(nn.Module):
    """Three-branch train-time conv without activation, for residual block tails."""
    def __init__(self, in_ch, out_ch, kernel=3, padding=1, stride=1):
        super().__init__()
        self.conv_a = nn.Conv2d(in_ch, out_ch, kernel, stride, padding)
        self.conv_b = nn.Conv2d(in_ch, out_ch, kernel, stride, padding)
        self.conv_c = nn.Conv2d(in_ch, out_ch, kernel, stride, padding)
        default_init_weights([self.conv_a, self.conv_b, self.conv_c], 0.25)

    def forward(self, x):
        return _adv_q(_fake_quant_tensor(_adv_q(self.conv_a(x), self) + _adv_q(self.conv_b(x), self) + _adv_q(self.conv_c(x), self), getattr(self, "tensor_quant_bits", 0)), self)

class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, hidden, 1)
        self.fc2 = nn.Conv2d(hidden, channels, 1)
        self.act = nn.ReLU(inplace=True)
        self.gate = nn.Sigmoid()
        default_init_weights([self.fc1, self.fc2], 0.25)

    def forward(self, x):
        w = _adv_q(self.pool(x), self)
        w = _adv_q(self.act(_adv_q(self.fc1(w), self)), self)
        w = _adv_q(self.gate(_adv_q(self.fc2(w), self)), self)
        return _adv_q(x * w, self)

class ResidualConvCA(nn.Module):
    """conv + ReLU + conv + channel attention, followed by residual addition."""
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.conv1 = RepConvAct(channels, channels)
        self.conv2 = RepConvLinear(channels, channels)
        self.ca = ChannelAttention(channels, reduction)
        self.out_act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.out_act(_adv_q(_fake_quant_tensor(x + self.ca(self.conv2(self.conv1(x))), getattr(self, "tensor_quant_bits", 0)), self))

class LightweightResConvCA(nn.Module):
    """Depthwise-separable residual refinement with channel attention."""
    def __init__(self, channels):
        super().__init__()
        self.depthwise = nn.Conv2d(
            channels, channels, 3, stride=1, padding=1, groups=channels)
        self.pointwise = nn.Conv2d(channels, channels, 1)
        self.act = nn.ReLU(inplace=True)
        self.ca = ChannelAttention(channels)
        default_init_weights([self.depthwise, self.pointwise], 0.25)

    def forward(self, x):
        residual = self.pointwise(self.act(self.depthwise(x)))
        return self.act(x + self.ca(residual))

class SymmetricDownsample(nn.Module):
    """Learned downsampling followed by the same refinement used by decoding."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.down = RepConvAct(in_ch, out_ch, stride=2)
        self.refine = LightweightResConvCA(out_ch)

    def forward(self, x):
        return self.refine(self.down(x))

class SymmetricUpsample(nn.Module):
    """Learned upsampling, skip fusion, and decoder refinement."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear')
        self.project = RepConvAct(in_ch, out_ch)
        self.fuse = RepConvAct(out_ch * 2, out_ch, kernel=1, padding=0)
        self.refine = LightweightResConvCA(out_ch)

    def forward(self, x, skip):
        x = self.project(self.up(x))
        x = self.fuse(torch.cat((x, skip), dim=1))
        return self.refine(x)

class DenseLayer(nn.Module):
    def __init__(self, in_ch, growth_ch):
        super().__init__()
        self.conv = RepConvAct(in_ch, growth_ch)

    def forward(self, x):
        return torch.cat((x, self.conv(x)), dim=1)

class DenseCA(nn.Module):
    def __init__(self, in_ch, growth_ch, num_layers, out_ch):
        super().__init__()
        layers = []
        channels = in_ch
        for _ in range(num_layers):
            layers.append(DenseLayer(channels, growth_ch))
            channels += growth_ch
        self.layers = nn.Sequential(*layers)
        self.compress = RepConvAct(channels, out_ch, kernel=1, padding=0)
        self.ca = ChannelAttention(out_ch)

    def forward(self, x):
        return self.ca(self.compress(self.layers(x)))

class _TBNRABCBase(nn.Module):
    hidden_ch = 32

    def __init__(self):
        super().__init__()
        self.adv_tensor_quant_bits = 0
        self.final_add_quant = TensorQuantizer(0)
        self.final_output_quant = TensorQuantizer(0)

    def _forward_backbone(self, x_cur, x_pre, hidden0):
        x_c = self.inc_c(x_cur)
        x_p = self.inc_p(x_pre)
        x_p1 = torch.zeros_like(x_p)
        d0_c = self.dconv0_c(x_c)
        if hidden0 is None:
            hidden0 = torch.zeros(
                (d0_c.shape[0], self.hidden_ch, d0_c.shape[2], d0_c.shape[3]),
                device=d0_c.device, dtype=d0_c.dtype)
        cat_c = _adv_q(torch.cat((d0_c, hidden0), dim=1), self)
        d1_c = self.dconv1_c(cat_c)
        up1 = _adv_q(self.up(self.conv2(d1_c)), self)
        if hasattr(self, "up1_refine"):
            up1 = self.up1_refine(up1)
        hidden0_cur = self.conv3(_adv_q(torch.cat((cat_c, up1), dim=1), self))
        up0 = _adv_q(self.up(hidden0_cur), self)
        if hasattr(self, "up0_refine"):
            up0 = self.up0_refine(up0)
        fused = _adv_q(torch.cat((x_c, x_p1, up0), dim=1), self)
        out = self.outc(self.conv4(fused))
        out = self.final_add_quant(out + x_cur)
        return self.final_output_quant(self.act(out)), _adv_q(hidden0_cur, self)

    def forward(self, x_cur, x_pre=None, hidden0=None):
        # Quantized deployment training calls (x_cur, hidden0); the legacy
        # three-input path remains supported for float training.
        if hidden0 is None:
            if x_pre is None or x_pre.shape[1] != x_cur.shape[1]:
                hidden0 = x_pre
                x_pre = torch.zeros_like(x_cur)
            else:
                hidden0 = None
        return self._forward_backbone(x_cur, x_pre, hidden0)

@ARCH_REGISTRY.register()
class TBNRV0d4A_CA_fp(_TBNRABCBase):
    """A: baseline topology with SE channel attention and mildly reduced widths."""
    def __init__(self, addback_ratio=0, skip_en=1):
        super().__init__()
        stem, bottleneck, mid = 16, 120, 60
        self.inc_p = RepConvAct(4, stem)
        self.inc_c = RepConvAct(4, stem)
        self.dconv0_c = RepConvAct(stem, self.hidden_ch, stride=2)
        self.dconv1_c = RepConvAct(self.hidden_ch * 2, bottleneck, stride=2)
        self.conv2 = nn.Sequential(
            RepConvAct(bottleneck, bottleneck), RepConvAct(bottleneck, bottleneck),
            RepConvAct(bottleneck, bottleneck), RepConvAct(bottleneck, bottleneck),
            RepConvAct(bottleneck, mid), ChannelAttention(mid))
        self.conv3 = nn.Sequential(
            RepConvAct(self.hidden_ch * 2 + mid, mid, kernel=1, padding=0),
            RepConvAct(mid, mid), RepConvAct(mid, mid), RepConvAct(mid, mid),
            RepConvAct(mid, self.hidden_ch), ChannelAttention(self.hidden_ch))
        self.conv4 = nn.Sequential(
            RepConvAct(stem * 2 + self.hidden_ch, 30),
            RepConvAct(30, 30), RepConvAct(30, 30),
            RepConvAct(30, 16), ChannelAttention(16))
        self.outc = RepConvLinear(16, 4)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear')
        self.act = nn.ReLU(inplace=True)

@ARCH_REGISTRY.register()
class TBNRV0d4B_ResConvCA_fp(_TBNRABCBase):
    """B: A-style attention with conv+ReLU+conv+CA residual blocks."""
    def __init__(self, addback_ratio=0, skip_en=1, quant_tensor_en=False):
        super().__init__()
        stem, bottleneck, mid = 16, 120, 60
        self.inc_p = RepConvAct(4, stem)
        self.inc_c = RepConvAct(4, stem)
        self.dconv0_c = RepConvAct(stem, self.hidden_ch, stride=2)
        self.dconv1_c = RepConvAct(self.hidden_ch * 2, bottleneck, stride=2)
        self.conv2 = nn.Sequential(
            ResidualConvCA(bottleneck), ResidualConvCA(bottleneck),
            RepConvAct(bottleneck, mid), ChannelAttention(mid))
        self.conv3 = nn.Sequential(
            RepConvAct(self.hidden_ch * 2 + mid, mid, kernel=1, padding=0),
            ResidualConvCA(mid), ResidualConvCA(mid),
            RepConvAct(mid, self.hidden_ch), ChannelAttention(self.hidden_ch))
        self.conv4 = nn.Sequential(
            RepConvAct(stem * 2 + self.hidden_ch, 30),
            ResidualConvCA(30), RepConvAct(30, 16), ChannelAttention(16))
        self.outc = RepConvLinear(16, 4)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear')
        self.act = nn.ReLU(inplace=True)
        if quant_tensor_en:
            for n, m in self.named_modules():
                if isinstance(m, (RepConvAct, RepConvLinear, ResidualConvCA)):
                    m.tensor_quant_bits = 16 if (n.startswith("conv4") or n == "outc") else 8

@ARCH_REGISTRY.register()
class TBNRV0d4B_Symmetric_ResConvCA_fp(nn.Module):
    """Standalone recurrent symmetric encoder-decoder.

    Feature widths are mirrored around the bottleneck: 16 -> 32 -> 120 ->
    32 -> 16. Every encoder stage has a decoder peer, and every resolution
    change includes learned projection and local refinement.
    """
    hidden_ch = 32

    def __init__(self, addback_ratio=0, skip_en=1, quant_tensor_en=False):
        super().__init__()
        stem_ch, bottleneck_ch = 16, 120

        self.cur_stem = RepConvAct(4, stem_ch)
        self.pre_stem = RepConvAct(4, stem_ch)
        self.temporal_fuse = RepConvAct(stem_ch * 2, stem_ch, kernel=1, padding=0)

        self.enc_stage0 = nn.Sequential(
            ResidualConvCA(stem_ch), ResidualConvCA(stem_ch))
        self.enc_down1 = SymmetricDownsample(stem_ch, self.hidden_ch)
        self.hidden_fuse = RepConvAct(self.hidden_ch * 2, self.hidden_ch, kernel=1, padding=0)
        self.enc_stage1 = nn.Sequential(
            ResidualConvCA(self.hidden_ch), ResidualConvCA(self.hidden_ch))
        self.enc_down2 = SymmetricDownsample(self.hidden_ch, bottleneck_ch)

        self.bottleneck = nn.Sequential(
            ResidualConvCA(bottleneck_ch), ResidualConvCA(bottleneck_ch),
            ResidualConvCA(bottleneck_ch))

        self.dec_up1 = SymmetricUpsample(bottleneck_ch, self.hidden_ch)
        self.dec_stage1 = nn.Sequential(
            ResidualConvCA(self.hidden_ch), ResidualConvCA(self.hidden_ch))
        self.dec_up0 = SymmetricUpsample(self.hidden_ch, stem_ch)
        self.dec_stage0 = nn.Sequential(
            ResidualConvCA(stem_ch), ResidualConvCA(stem_ch))

        self.output = RepConvLinear(stem_ch, 4)
        self.out_act = nn.ReLU(inplace=True)

        if quant_tensor_en:
            for name, module in self.named_modules():
                if isinstance(module, (RepConvAct, RepConvLinear, ResidualConvCA)):
                    module.tensor_quant_bits = 16 if (name.startswith('dec_stage0') or name == 'output') else 8

    def forward(self, x_cur, x_pre=None, hidden0=None):
        # Support float training (current, previous, hidden) and the
        # two-input deployment path (current, hidden).
        if hidden0 is None and x_pre is not None and x_pre.shape[1] != x_cur.shape[1]:
            hidden0, x_pre = x_pre, None
        if x_pre is None:
            x_pre = torch.zeros_like(x_cur)

        enc0 = self.temporal_fuse(torch.cat((
            self.cur_stem(x_cur), self.pre_stem(x_pre)), dim=1))
        enc0 = self.enc_stage0(enc0)

        enc1 = self.enc_down1(enc0)
        if hidden0 is None:
            hidden0 = torch.zeros_like(enc1)
        enc1 = self.hidden_fuse(torch.cat((enc1, hidden0), dim=1))
        enc1 = self.enc_stage1(enc1)

        latent = self.bottleneck(self.enc_down2(enc1))
        dec1 = self.dec_stage1(self.dec_up1(latent, enc1))
        hidden0_cur = dec1
        dec0 = self.dec_stage0(self.dec_up0(dec1, enc0))
        output = self.output(dec0)
        return self.out_act(output + x_cur), hidden0_cur

@ARCH_REGISTRY.register()
class TBNRV0d4C_DenseCA_fp(_TBNRABCBase):
    """C: A-style attention with Dense feature reuse and compressed widths."""
    def __init__(self, addback_ratio=0, skip_en=1):
        super().__init__()
        stem, bottleneck, mid = 16, 128, 64
        self.inc_p = RepConvAct(4, stem)
        self.inc_c = RepConvAct(4, stem)
        self.dconv0_c = RepConvAct(stem, self.hidden_ch, stride=2)
        self.dconv1_c = RepConvAct(self.hidden_ch * 2, bottleneck, stride=2)
        self.conv2 = DenseCA(bottleneck, growth_ch=44, num_layers=7, out_ch=mid)
        self.conv3 = DenseCA(self.hidden_ch * 2 + mid, growth_ch=24, num_layers=4, out_ch=self.hidden_ch)
        self.conv4 = DenseCA(stem * 2 + self.hidden_ch, growth_ch=12, num_layers=3, out_ch=16)
        self.outc = RepConvLinear(16, 4)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear')
        self.act = nn.ReLU(inplace=True)
