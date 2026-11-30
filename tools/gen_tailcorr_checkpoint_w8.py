import argparse
import copy
from pathlib import Path

import torch

QMIN = -128.0
QMAX = 127.0

def load_state_dict_container(checkpoint):
    if isinstance(checkpoint, dict) and 'params' in checkpoint and isinstance(checkpoint['params'], dict):
        return checkpoint, 'params', checkpoint['params']
    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint and isinstance(checkpoint['state_dict'], dict):
        return checkpoint, 'state_dict', checkpoint['state_dict']
    if isinstance(checkpoint, dict):
        return checkpoint, None, checkpoint
    raise TypeError(f'Unsupported checkpoint type: {type(checkpoint)!r}')

def qdq_minmax_s8_per_tensor(tensor: torch.Tensor) -> torch.Tensor:
    work = tensor.detach().to(torch.float32)
    x_min = work.min()
    x_max = work.max()
    if float((x_max - x_min).item()) == 0.0:
        return work.to(tensor.dtype)
    scale = (x_max - x_min) / (QMAX - QMIN)
    zero_point = torch.round(QMIN - x_min / scale)
    zero_point = torch.clamp(zero_point, QMIN, QMAX)
    quant = torch.round(work / scale + zero_point)
    quant = torch.clamp(quant, QMIN, QMAX)
    dequant = (quant - zero_point) * scale
    return dequant.to(tensor.dtype)

def qdq_minmax_s8_per_channel(tensor: torch.Tensor, axis: int = 0) -> torch.Tensor:
    work = tensor.detach().to(torch.float32)
    moved = torch.moveaxis(work, axis, 0)
    flat = moved.reshape(moved.shape[0], -1)
    x_min = flat.min(dim=1).values
    x_max = flat.max(dim=1).values
    span = torch.clamp(x_max - x_min, min=1e-8)
    scale = span / (QMAX - QMIN)
    zero_point = torch.round(QMIN - x_min / scale)
    zero_point = torch.clamp(zero_point, QMIN, QMAX)
    view_shape = [moved.shape[0]] + [1] * (moved.ndim - 1)
    scale_view = scale.reshape(view_shape)
    zp_view = zero_point.reshape(view_shape)
    quant = torch.round(moved / scale_view + zp_view)
    quant = torch.clamp(quant, QMIN, QMAX)
    dequant = (quant - zp_view) * scale_view
    dequant = torch.moveaxis(dequant, 0, axis)
    return dequant.to(tensor.dtype)

def solve_channel_map(ref_w: torch.Tensor, q_w: torch.Tensor, reg: float = 1e-4) -> torch.Tensor:
    ref = ref_w.detach().to(torch.float32).reshape(ref_w.shape[0], -1)
    q = q_w.detach().to(torch.float32).reshape(q_w.shape[0], -1)
    gram = q @ q.t()
    eye = torch.eye(gram.shape[0], dtype=gram.dtype)
    corr = ref @ q.t()
    a = corr @ torch.linalg.inv(gram + reg * eye)
    return a

def make_identity_conv(channels: int):
    w = torch.zeros(channels, channels, 1, 1, dtype=torch.float32)
    b = torch.zeros(channels, dtype=torch.float32)
    for i in range(channels):
        w[i, i, 0, 0] = 1.0
    return w, b

def copy_and_quantize_common(sd_in):
    sd_out = {}
    for key, value in sd_in.items():
        if 'float_weight' in key:
            continue
        if not isinstance(value, torch.Tensor):
            sd_out[key] = value
            continue
        if key.startswith('conv4_corr.') or key.startswith('outc_corr.'):
            continue
        if key.endswith('.weight') and value.ndim >= 2:
            sd_out[key] = qdq_minmax_s8_per_channel(value, axis=0)
        else:
            sd_out[key] = value.detach().clone()
    return sd_out

def build_tailcorr_ckpt(base_sd, quant_sd, enable_conv4_corr: bool, enable_outc_corr: bool):
    out_sd = copy_and_quantize_common(quant_sd)

    conv4_w, conv4_b = make_identity_conv(16)
    outc_w, outc_b = make_identity_conv(4)

    if enable_conv4_corr:
        a = solve_channel_map(base_sd['conv4.3.conv_a.weight'], quant_sd['conv4.3.conv_a.weight'])
        b = base_sd['conv4.3.conv_a.bias'].detach().to(torch.float32) - a @ quant_sd['conv4.3.conv_a.bias'].detach().to(torch.float32)
        conv4_w = a.reshape(16, 16, 1, 1)
        conv4_b = b

    if enable_outc_corr:
        c = solve_channel_map(base_sd['outc.conv.weight'], quant_sd['outc.conv.weight'])
        d = base_sd['outc.conv.bias'].detach().to(torch.float32) - c @ quant_sd['outc.conv.bias'].detach().to(torch.float32)
        outc_w = c.reshape(4, 4, 1, 1)
        outc_b = d

    out_sd['conv4_corr.weight'] = qdq_minmax_s8_per_channel(conv4_w, axis=0)
    out_sd['conv4_corr.bias'] = conv4_b.to(base_sd['conv4.3.conv_a.bias'].dtype)
    out_sd['outc_corr.weight'] = qdq_minmax_s8_per_channel(outc_w, axis=0)
    out_sd['outc_corr.bias'] = outc_b.to(base_sd['outc.conv.bias'].dtype)
    return out_sd

def main():
    parser = argparse.ArgumentParser(description='Generate low-cost tail correction checkpoints on top of full W8 MaxMin model.')
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--quant', type=Path, required=True)
    parser.add_argument('--out-outc', type=Path, required=True)
    parser.add_argument('--out-both', type=Path, required=True)
    args = parser.parse_args()

    base_ckpt = torch.load(args.base, map_location='cpu')
    quant_ckpt = torch.load(args.quant, map_location='cpu')
    base_container, base_key, base_sd = load_state_dict_container(base_ckpt)
    quant_container, quant_key, quant_sd = load_state_dict_container(quant_ckpt)

    outc_only_sd = build_tailcorr_ckpt(base_sd, quant_sd, enable_conv4_corr=False, enable_outc_corr=True)
    both_sd = build_tailcorr_ckpt(base_sd, quant_sd, enable_conv4_corr=True, enable_outc_corr=True)

    outc_only_ckpt = copy.deepcopy(quant_container)
    outc_only_ckpt[quant_key] = outc_only_sd
    torch.save(outc_only_ckpt, args.out_outc)
    print(f'saved_outc_only={args.out_outc}')

    both_ckpt = copy.deepcopy(quant_container)
    both_ckpt[quant_key] = both_sd
    torch.save(both_ckpt, args.out_both)
    print(f'saved_both={args.out_both}')

if __name__ == '__main__':
    main()
