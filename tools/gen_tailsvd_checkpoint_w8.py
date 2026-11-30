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

def factorize_conv_weight(weight: torch.Tensor, rank: int):
    out_ch, in_ch, kh, kw = weight.shape
    flat = weight.detach().to(torch.float32).reshape(out_ch, -1)
    u, s, vh = torch.linalg.svd(flat, full_matrices=False)
    rank = min(rank, s.numel())
    u_r = u[:, :rank]
    s_r = s[:rank]
    vh_r = vh[:rank, :]
    s_sqrt = torch.sqrt(s_r)
    conv_a = (s_sqrt[:, None] * vh_r).reshape(rank, in_ch, kh, kw)
    conv_b = (u_r * s_sqrt[None, :]).reshape(out_ch, rank, 1, 1)
    return conv_a.to(weight.dtype), conv_b.to(weight.dtype)

def copy_common_from_quant(base_sd, quant_sd):
    out_sd = {}
    for key, value in quant_sd.items():
        if 'float_weight' in key:
            continue
        if not isinstance(value, torch.Tensor):
            out_sd[key] = value
            continue
        if key.startswith('conv4.3.') or key.startswith('outc.conv'):
            continue
        if key.endswith('.weight') and value.ndim >= 2:
            out_sd[key] = qdq_minmax_s8_per_channel(value, axis=0)
        else:
            out_sd[key] = value.detach().clone()

    # remap conv4[0:2] names because the new arch does not keep them inside Sequential
    for idx in range(3):
        prefix_old = f'conv4.{idx}.'
        prefix_new = f'conv4_{idx}.'
        for suffix in ('conv_a.weight', 'conv_a.bias'):
            old_key = prefix_old + suffix
            if old_key in out_sd:
                out_sd[prefix_new + suffix] = out_sd.pop(old_key)
    return out_sd

def main():
    parser = argparse.ArgumentParser(description='Generate low-overhead tailsvd checkpoint for full W8 MaxMin deployment.')
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--quant', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    base_ckpt = torch.load(args.base, map_location='cpu')
    quant_ckpt = torch.load(args.quant, map_location='cpu')
    base_container, base_key, base_sd = load_state_dict_container(base_ckpt)
    quant_container, quant_key, quant_sd = load_state_dict_container(quant_ckpt)

    out_sd = copy_common_from_quant(base_sd, quant_sd)

    conv43_a, conv43_b = factorize_conv_weight(base_sd['conv4.3.conv_a.weight'], rank=16)
    outc_a, outc_b = factorize_conv_weight(base_sd['outc.conv.weight'], rank=4)

    out_sd['conv4_3.conv_a.weight'] = qdq_minmax_s8_per_channel(conv43_a, axis=0)
    out_sd['conv4_3.conv_a.bias'] = torch.zeros(conv43_a.shape[0], dtype=base_sd['conv4.3.conv_a.bias'].dtype)
    out_sd['conv4_3.conv_b.weight'] = qdq_minmax_s8_per_channel(conv43_b, axis=0)
    out_sd['conv4_3.conv_b.bias'] = base_sd['conv4.3.conv_a.bias'].detach().clone()

    out_sd['outc.conv_a.weight'] = qdq_minmax_s8_per_channel(outc_a, axis=0)
    out_sd['outc.conv_a.bias'] = torch.zeros(outc_a.shape[0], dtype=base_sd['outc.conv.bias'].dtype)
    out_sd['outc.conv_b.weight'] = qdq_minmax_s8_per_channel(outc_b, axis=0)
    out_sd['outc.conv_b.bias'] = base_sd['outc.conv.bias'].detach().clone()

    out_ckpt = copy.deepcopy(quant_container)
    out_ckpt[quant_key] = out_sd
    torch.save(out_ckpt, args.output)
    print(f'saved={args.output}')

if __name__ == '__main__':
    main()
