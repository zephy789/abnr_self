import argparse
import copy
import json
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

def qdq_minmax_s8_per_tensor(tensor: torch.Tensor):
    work = tensor.detach().to(torch.float32)
    x_min = work.min()
    x_max = work.max()
    if float((x_max - x_min).item()) == 0.0:
        return work.to(tensor.dtype), {
            'mode': 'per_tensor',
            'scale_min': 0.0,
            'scale_max': 0.0,
            'zero_point_min': 0.0,
            'zero_point_max': 0.0,
        }

    qmin, qmax = -128.0, 127.0
    scale = (x_max - x_min) / (qmax - qmin)
    zero_point = torch.round(qmin - x_min / scale)
    zero_point = torch.clamp(zero_point, qmin, qmax)
    quant = torch.round(work / scale + zero_point)
    quant = torch.clamp(quant, qmin, qmax)
    dequant = (quant - zero_point) * scale
    return dequant.to(tensor.dtype), {
        'mode': 'per_tensor',
        'scale_min': float(scale.item()),
        'scale_max': float(scale.item()),
        'zero_point_min': float(zero_point.item()),
        'zero_point_max': float(zero_point.item()),
    }

def qdq_minmax_s8_per_channel(tensor: torch.Tensor, axis: int = 0):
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
    return dequant.to(tensor.dtype), {
        'mode': 'per_channel',
        'axis': axis,
        'channels': int(moved.shape[0]),
        'scale_min': float(scale.min().item()),
        'scale_max': float(scale.max().item()),
        'zero_point_min': float(zero_point.min().item()),
        'zero_point_max': float(zero_point.max().item()),
    }

def should_quantize(key: str, value: torch.Tensor, quantize_bias: bool) -> bool:
    if 'float_weight' in key:
        return False
    if key.endswith('.weight') and value.ndim >= 2:
        return True
    if quantize_bias and key.endswith('.bias'):
        return True
    return False

def main():
    parser = argparse.ArgumentParser(
        description='Quantize all conv/linear-like weights with asymmetric max-min signed int8 QDQ.'
    )
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--report', type=Path, default=None)
    parser.add_argument('--quantize-bias', action='store_true')
    args = parser.parse_args()

    in_path = args.checkpoint
    out_path = args.output or in_path.with_name(f'{in_path.stem}_all_w8maxmin_asym_qdq.pth')
    report_path = args.report or out_path.with_suffix('.json')

    checkpoint = torch.load(in_path, map_location='cpu')
    container, wrapped_key, state_dict = load_state_dict_container(checkpoint)
    new_sd = {}
    report = {
        'input': str(in_path),
        'output': str(out_path),
        'quantize_bias': bool(args.quantize_bias),
        'quantized': {},
        'kept': [],
    }

    for key, value in state_dict.items():
        if not isinstance(value, torch.Tensor):
            new_sd[key] = value
            continue

        if should_quantize(key, value, args.quantize_bias):
            if key.endswith('.weight') and value.ndim >= 2:
                qdq, info = qdq_minmax_s8_per_channel(value, axis=0)
            else:
                qdq, info = qdq_minmax_s8_per_tensor(value)
            new_sd[key] = qdq
            err = (qdq.float() - value.float()).abs()
            info.update({
                'shape': list(value.shape),
                'mae': float(err.mean().item()),
                'maxae': float(err.max().item()),
            })
            report['quantized'][key] = info
        else:
            new_sd[key] = value.detach().clone()
            report['kept'].append(key)

    if wrapped_key is None:
        output_checkpoint = new_sd
    else:
        output_checkpoint = copy.deepcopy(container)
        output_checkpoint[wrapped_key] = new_sd

    out_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output_checkpoint, out_path)
    report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'saved={out_path}')
    print(f'report={report_path}')
    print(f'quantized_count={len(report["quantized"])}')

if __name__ == '__main__':
    main()
