import argparse
import copy
from pathlib import Path

import torch
import torch.nn.functional as F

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

def split_weight_iterative(weight: torch.Tensor, percentiles):
    residual = weight.detach().to(torch.float32)
    parts = []
    for p in percentiles:
        flat_abs = residual.abs().reshape(residual.shape[0], -1)
        clip_vals = torch.quantile(flat_abs, p, dim=1)
        view = [residual.shape[0]] + [1] * (residual.ndim - 1)
        clip_view = clip_vals.reshape(view)
        part = torch.clamp(residual, min=-clip_view, max=clip_view)
        residual = residual - part
        parts.append(part)
    parts.append(residual)
    return [p.to(weight.dtype) for p in parts]

def make_tail_modules(sd):
    layers = [
        (sd['conv4.0.conv_a.weight'].float(), sd['conv4.0.conv_a.bias'].float(), 1),
        (sd['conv4.1.conv_a.weight'].float(), sd['conv4.1.conv_a.bias'].float(), 1),
        (sd['conv4.2.conv_a.weight'].float(), sd['conv4.2.conv_a.bias'].float(), 1),
        (sd['conv4.3.conv_a.weight'].float(), sd['conv4.3.conv_a.bias'].float(), 1),
        (sd['outc.conv.weight'].float(), sd['outc.conv.bias'].float(), 1),
    ]
    return layers

def apply_tail(layers, x):
    y = x
    for w, b, padding in layers:
        y = F.conv2d(y, w, b, stride=1, padding=padding)
    return y

def fuse_tail_via_impulse(sd):
    layers = make_tail_modules(sd)
    in_ch = layers[0][0].shape[1]
    out_ch = layers[-1][0].shape[0]
    kernel = 11
    pad = kernel // 2
    size = 33
    center = size // 2
    fused_w = torch.zeros(out_ch, in_ch, kernel, kernel, dtype=torch.float32)
    zero_x = torch.zeros(1, in_ch, size, size, dtype=torch.float32)
    zero_y = apply_tail(layers, zero_x)
    for ch in range(in_ch):
        x = torch.zeros(1, in_ch, size, size, dtype=torch.float32)
        x[0, ch, center, center] = 1.0
        y = apply_tail(layers, x)
        impulse = y - zero_y
        fused_w[:, ch] = torch.flip(
            impulse[0, :, center - pad:center + pad + 1, center - pad:center + pad + 1],
            dims=(-2, -1))
    fused_b = zero_y[0, :, center, center]
    return fused_w, fused_b

def build_common_quantized(sd):
    out_sd = {}
    for key, value in sd.items():
        if 'float_weight' in key:
            continue
        if not isinstance(value, torch.Tensor):
            out_sd[key] = value
            continue
        if key.startswith('conv4.') or key.startswith('outc.'):
            continue
        if key.endswith('.weight') and value.ndim >= 2:
            out_sd[key] = qdq_minmax_s8_per_channel(value, axis=0)
        else:
            out_sd[key] = value.detach().clone()
    return out_sd

def save_variant(base_ckpt, wrapped_key, sd, fused_w, fused_b, output, split_branches):
    out_sd = build_common_quantized(sd)
    if split_branches == 1:
        out_sd['tail.conv.weight'] = qdq_minmax_s8_per_channel(fused_w, axis=0)
        out_sd['tail.conv.bias'] = fused_b.to(sd['outc.conv.bias'].dtype)
    elif split_branches == 2:
        parts = split_weight_iterative(fused_w, (0.95,))
        out_sd['tail.conv_a.weight'] = qdq_minmax_s8_per_channel(parts[0], axis=0)
        out_sd['tail.conv_b.weight'] = qdq_minmax_s8_per_channel(parts[1], axis=0)
        out_sd['tail.conv_a.bias'] = fused_b.to(sd['outc.conv.bias'].dtype)
        out_sd['tail.conv_b.bias'] = torch.zeros_like(fused_b).to(sd['outc.conv.bias'].dtype)
    elif split_branches == 4:
        parts = split_weight_iterative(fused_w, (0.85, 0.98, 0.997))
        out_sd['tail.conv_a.weight'] = qdq_minmax_s8_per_channel(parts[0], axis=0)
        out_sd['tail.conv_b.weight'] = qdq_minmax_s8_per_channel(parts[1], axis=0)
        out_sd['tail.conv_c.weight'] = qdq_minmax_s8_per_channel(parts[2], axis=0)
        out_sd['tail.conv_d.weight'] = qdq_minmax_s8_per_channel(parts[3], axis=0)
        out_sd['tail.conv_a.bias'] = fused_b.to(sd['outc.conv.bias'].dtype)
        z = torch.zeros_like(fused_b).to(sd['outc.conv.bias'].dtype)
        out_sd['tail.conv_b.bias'] = z.clone()
        out_sd['tail.conv_c.bias'] = z.clone()
        out_sd['tail.conv_d.bias'] = z.clone()
    else:
        raise ValueError(split_branches)

    out_ckpt = copy.deepcopy(base_ckpt)
    if wrapped_key is None:
        out_ckpt = out_sd
    else:
        out_ckpt[wrapped_key] = out_sd
    torch.save(out_ckpt, output)
    print(f'saved split{split_branches}: {output}')

def main():
    parser = argparse.ArgumentParser(description='Fuse conv4+outc into a single linear 11x11 tail and export W8 variants.')
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--out1', type=Path, required=True)
    parser.add_argument('--out2', type=Path, required=True)
    parser.add_argument('--out4', type=Path, required=True)
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location='cpu')
    container, wrapped_key, sd = load_state_dict_container(ckpt)
    fused_w, fused_b = fuse_tail_via_impulse(sd)
    print('fused tail weight shape', tuple(fused_w.shape))
    print('fused tail bias shape', tuple(fused_b.shape))
    save_variant(container, wrapped_key, sd, fused_w, fused_b, args.out1, 1)
    save_variant(container, wrapped_key, sd, fused_w, fused_b, args.out2, 2)
    save_variant(container, wrapped_key, sd, fused_w, fused_b, args.out4, 4)

if __name__ == '__main__':
    main()
