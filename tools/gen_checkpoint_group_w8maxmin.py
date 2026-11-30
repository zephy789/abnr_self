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

def should_quantize_key(key: str, prefixes: list[str], quantize_bias: bool) -> bool:
    if any(key.startswith(prefix) for prefix in prefixes):
        if key.endswith('.weight'):
            return True
        if quantize_bias and key.endswith('.bias'):
            return True
    return False

def main():
    parser = argparse.ArgumentParser(description='Quantize only selected conv groups with MaxMin S8; others stay float.')
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--group', type=str, required=True, choices=['conv2', 'conv3', 'conv4'])
    parser.add_argument('--quantize-bias', action='store_true')
    args = parser.parse_args()

    prefixes = [f'{args.group}.']
    in_path = args.checkpoint
    out_path = args.output or in_path.with_name(f'{in_path.stem}_{args.group}_w8maxmin_only.pth')

    checkpoint = torch.load(in_path, map_location='cpu')
    container, wrapped_key, state_dict = load_state_dict_container(checkpoint)
    new_sd = {}
    quantized = []
    kept = []

    for key, value in state_dict.items():
        if 'float_weight' in key:
            continue
        if not isinstance(value, torch.Tensor):
            new_sd[key] = value
            continue
        if should_quantize_key(key, prefixes, args.quantize_bias):
            if key.endswith('.weight') and value.ndim >= 2:
                new_sd[key] = qdq_minmax_s8_per_channel(value, axis=0)
            else:
                new_sd[key] = qdq_minmax_s8_per_tensor(value)
            quantized.append(key)
        else:
            new_sd[key] = value.detach().clone()
            kept.append(key)

    if wrapped_key is None:
        output_checkpoint = new_sd
    else:
        output_checkpoint = copy.deepcopy(container)
        output_checkpoint[wrapped_key] = new_sd

    torch.save(output_checkpoint, out_path)
    print(f'saved={out_path}')
    print(f'group={args.group}')
    print(f'quantized_count={len(quantized)}')
    for key in quantized:
        print(f'quantized {key}')

if __name__ == '__main__':
    main()
