import argparse
import copy
from pathlib import Path

import torch

QMIN = -128.0
QMAX = 127.0
DEFAULT_PERCENTILES = {
    'conv4.3.conv_a.weight': (0.85, 0.98, 0.997),
    'outc.conv.weight': (0.85, 0.98, 0.997),
}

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

def split_weight_iterative_per_channel(weight: torch.Tensor, percentiles):
    work = weight.detach().to(torch.float32)
    residual = work
    parts = []
    clip_list = []
    for percentile in percentiles:
        flat_abs = residual.abs().reshape(residual.shape[0], -1)
        clip_vals = torch.quantile(flat_abs, percentile, dim=1)
        clip_view = clip_vals.reshape([residual.shape[0]] + [1] * (residual.ndim - 1))
        base = torch.clamp(residual, min=-clip_view, max=clip_view)
        residual = residual - base
        parts.append(base.to(weight.dtype))
        clip_list.append(clip_vals)
    parts.append(residual.to(weight.dtype))
    return parts, clip_list

def split_target(state_dict, base_key, branch_weight_keys, percentiles, quantize_bias):
    new_items = {}
    parts, clip_vals = split_weight_iterative_per_channel(state_dict[base_key], percentiles)
    for branch_key, part in zip(branch_weight_keys, parts):
        new_items[branch_key] = qdq_minmax_s8_per_channel(part, axis=0)
    bias_key = base_key[:-len('weight')] + 'bias'
    if bias_key in state_dict:
        bias = state_dict[bias_key].detach().clone()
        branch_bias_keys = [key[:-len('weight')] + 'bias' for key in branch_weight_keys]
        new_items[branch_bias_keys[0]] = qdq_minmax_s8_per_tensor(bias) if quantize_bias else bias
        zero_bias = torch.zeros_like(bias)
        for key in branch_bias_keys[1:]:
            new_items[key] = qdq_minmax_s8_per_tensor(zero_bias) if quantize_bias else zero_bias
    clip_desc = ', '.join(f'p{i + 1}_max={float(v.max().item()):.6f}/mean={float(v.mean().item()):.6f}' for i, v in enumerate(clip_vals))
    print(f'split4 {base_key} percentiles={percentiles} {clip_desc}')
    return new_items

def main():
    parser = argparse.ArgumentParser(description='Split conv4.3 and outc into four parallel branches and apply MaxMin S8 QDQ.')
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--quantize-bias', action='store_true')
    args = parser.parse_args()

    in_path = args.checkpoint
    out_path = args.output or in_path.with_name(f'{in_path.stem}_conv43_outcsplit4_w8_maxmin_qdq.pth')
    checkpoint = torch.load(in_path, map_location='cpu')
    container, wrapped_key, state_dict = load_state_dict_container(checkpoint)
    new_sd = {}

    split_map = {
        'conv4.3.conv_a.weight': (
            ('conv4.3.conv_a.weight', 'conv4.3.conv_b.weight', 'conv4.3.conv_c.weight', 'conv4.3.conv_d.weight'),
            DEFAULT_PERCENTILES['conv4.3.conv_a.weight'],
        ),
        'outc.conv.weight': (
            ('outc.conv_a.weight', 'outc.conv_b.weight', 'outc.conv_c.weight', 'outc.conv_d.weight'),
            DEFAULT_PERCENTILES['outc.conv.weight'],
        ),
    }

    split_bias_keys = set()
    for split_key, (branch_keys, _) in split_map.items():
        split_bias_keys.add(split_key[:-len('weight')] + 'bias')
        for key in branch_keys[1:]:
            split_bias_keys.add(key[:-len('weight')] + 'bias')

    for key, value in state_dict.items():
        if 'float_weight' in key:
            continue
        if not isinstance(value, torch.Tensor):
            new_sd[key] = value
            continue
        if key in split_map or key in split_bias_keys:
            continue
        if key.endswith('.weight') and value.ndim >= 2:
            new_sd[key] = qdq_minmax_s8_per_channel(value, axis=0)
        elif key.endswith('.bias') and args.quantize_bias:
            new_sd[key] = qdq_minmax_s8_per_tensor(value)
        else:
            new_sd[key] = value.detach().clone()

    for base_key, (branch_keys, percentiles) in split_map.items():
        new_sd.update(split_target(state_dict, base_key, branch_keys, percentiles, args.quantize_bias))

    if wrapped_key is None:
        output_checkpoint = new_sd
    else:
        output_checkpoint = copy.deepcopy(container)
        output_checkpoint[wrapped_key] = new_sd

    torch.save(output_checkpoint, out_path)
    print(f'saved={out_path}')

if __name__ == '__main__':
    main()
