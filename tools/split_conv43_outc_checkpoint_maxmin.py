import argparse
import copy
from pathlib import Path

import torch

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
    qmin, qmax = -128.0, 127.0
    scale = (x_max - x_min) / (qmax - qmin)
    zero_point = torch.round(qmin - x_min / scale)
    zero_point = torch.clamp(zero_point, qmin, qmax)
    quant = torch.round(work / scale + zero_point)
    quant = torch.clamp(quant, qmin, qmax)
    dequant = (quant - zero_point) * scale
    return dequant.to(tensor.dtype)

def qdq_minmax_s8_per_channel(tensor: torch.Tensor, axis: int = 0) -> torch.Tensor:
    work = tensor.detach().to(torch.float32)
    moved = torch.moveaxis(work, axis, 0)
    flat = moved.reshape(moved.shape[0], -1)
    x_min = flat.min(dim=1).values
    x_max = flat.max(dim=1).values
    qmin, qmax = -128.0, 127.0
    span = torch.clamp(x_max - x_min, min=1e-8)
    scale = span / (qmax - qmin)
    zero_point = torch.round(qmin - x_min / scale)
    zero_point = torch.clamp(zero_point, qmin, qmax)
    view_shape = [moved.shape[0]] + [1] * (moved.ndim - 1)
    scale_view = scale.reshape(view_shape)
    zp_view = zero_point.reshape(view_shape)
    quant = torch.round(moved / scale_view + zp_view)
    quant = torch.clamp(quant, qmin, qmax)
    dequant = (quant - zp_view) * scale_view
    dequant = torch.moveaxis(dequant, 0, axis)
    return dequant.to(tensor.dtype)

def split_weight_per_channel(weight: torch.Tensor, percentile: float):
    work = weight.detach().to(torch.float32)
    flat_abs = work.abs().reshape(work.shape[0], -1)
    clip_vals = torch.quantile(flat_abs, percentile, dim=1)
    clip_view = clip_vals.reshape([work.shape[0]] + [1] * (work.ndim - 1))
    base = torch.clamp(work, min=-clip_view, max=clip_view)
    residual = work - base
    return base.to(weight.dtype), residual.to(weight.dtype), clip_vals

def split_target(state_dict, base_key, branch_a_key, branch_b_key, percentile, quantize_bias):
    new_items = {}
    base_w, residual_w, clip_vals = split_weight_per_channel(state_dict[base_key], percentile)
    new_items[branch_a_key] = qdq_minmax_s8_per_channel(base_w, axis=0)
    new_items[branch_b_key] = qdq_minmax_s8_per_channel(residual_w, axis=0)
    bias_key = base_key[:-len('weight')] + 'bias'
    if bias_key in state_dict:
        bias = state_dict[bias_key].detach().clone()
        new_items[branch_a_key[:-len('weight')] + 'bias'] = qdq_minmax_s8_per_tensor(bias) if quantize_bias else bias
        zero_bias = torch.zeros_like(bias)
        new_items[branch_b_key[:-len('weight')] + 'bias'] = qdq_minmax_s8_per_tensor(zero_bias) if quantize_bias else zero_bias
    print(f'split {base_key} clip_abs_max={float(clip_vals.max().item()):.6f} clip_abs_mean={float(clip_vals.mean().item()):.6f}')
    return new_items

def main():
    parser = argparse.ArgumentParser(description='Split conv4.3 and outc into parallel branches and apply MaxMin S8 QDQ.')
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--split-percentile', type=float, default=0.999)
    parser.add_argument('--quantize-bias', action='store_true')
    args = parser.parse_args()

    in_path = args.checkpoint
    out_path = args.output or in_path.with_name(f'{in_path.stem}_conv43_outcsplit_w8_maxmin_qdq.pth')
    checkpoint = torch.load(in_path, map_location='cpu')
    container, wrapped_key, state_dict = load_state_dict_container(checkpoint)
    new_sd = {}

    split_map = {
        'conv4.3.conv_a.weight': ('conv4.3.conv_a.weight', 'conv4.3.conv_b.weight'),
        'outc.conv.weight': ('outc.conv_a.weight', 'outc.conv_b.weight'),
    }

    for key, value in state_dict.items():
        if 'float_weight' in key:
            continue
        if not isinstance(value, torch.Tensor):
            new_sd[key] = value
            continue
        if key in split_map:
            continue
        bias_of_split = any(key == split_key[:-len('weight')] + 'bias' for split_key in split_map)
        if bias_of_split:
            continue
        if key.endswith('.weight') and value.ndim >= 2:
            new_sd[key] = qdq_minmax_s8_per_channel(value, axis=0)
        elif key.endswith('.bias') and args.quantize_bias:
            new_sd[key] = qdq_minmax_s8_per_tensor(value)
        else:
            new_sd[key] = value.detach().clone()

    new_sd.update(split_target(
        state_dict,
        'conv4.3.conv_a.weight',
        'conv4.3.conv_a.weight',
        'conv4.3.conv_b.weight',
        args.split_percentile,
        args.quantize_bias,
    ))
    new_sd.update(split_target(
        state_dict,
        'outc.conv.weight',
        'outc.conv_a.weight',
        'outc.conv_b.weight',
        args.split_percentile,
        args.quantize_bias,
    ))

    if wrapped_key is None:
        output_checkpoint = new_sd
    else:
        output_checkpoint = copy.deepcopy(container)
        output_checkpoint[wrapped_key] = new_sd

    torch.save(output_checkpoint, out_path)
    print(f'saved={out_path}')

if __name__ == '__main__':
    main()
