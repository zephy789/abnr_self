import argparse
import copy
import json
from pathlib import Path

import torch

QMAX = 127.0

def load_state_dict_container(checkpoint):
    if isinstance(checkpoint, dict) and isinstance(checkpoint.get('params'), dict):
        return checkpoint, 'params', checkpoint['params']
    if isinstance(checkpoint, dict) and isinstance(checkpoint.get('state_dict'), dict):
        return checkpoint, 'state_dict', checkpoint['state_dict']
    if isinstance(checkpoint, dict):
        return checkpoint, None, checkpoint
    raise TypeError(f'Unsupported checkpoint type: {type(checkpoint)!r}')

def qdq_sym_s8_per_channel(tensor, axis=0):
    work = tensor.detach().to(torch.float32)
    moved = torch.moveaxis(work, axis, 0)
    flat = moved.reshape(moved.shape[0], -1)
    absmax = flat.abs().amax(dim=1)
    scale = torch.clamp(absmax / QMAX, min=1e-8)
    scale_view = scale.reshape([moved.shape[0]] + [1] * (moved.ndim - 1))
    quant = torch.round(moved / scale_view).clamp(-QMAX, QMAX)
    dequant = torch.moveaxis(quant * scale_view, 0, axis)
    return dequant.to(tensor.dtype), scale

def clone_value(value):
    if torch.is_tensor(value):
        return value.detach().clone()
    return copy.deepcopy(value)

def quantize_state_dict(state_dict, keep_float_weight=False):
    output = {}
    report = {'quantized': {}, 'kept': [], 'removed_float_weight': []}

    for key, value in state_dict.items():
        if key.endswith('.float_weight') and not keep_float_weight:
            report['removed_float_weight'].append(key)
            continue

        if torch.is_tensor(value) and key.endswith('.weight') and value.ndim >= 2:
            float_key = key[:-len('.weight')] + '.float_weight'
            source_key = float_key if float_key in state_dict else key
            source = state_dict[source_key]
            qdq, scale = qdq_sym_s8_per_channel(source, axis=0)
            output[key] = qdq

            error = qdq.float() - source.float()
            report['quantized'][key] = {
                'source': source_key,
                'shape': list(source.shape),
                'axis': 0,
                'channels': int(source.shape[0]),
                'scale_min': float(scale.min().item()),
                'scale_max': float(scale.max().item()),
                'mae': float(error.abs().mean().item()),
                'rmse': float(error.pow(2).mean().sqrt().item()),
                'max_abs_error': float(error.abs().max().item()),
            }
        else:
            output[key] = clone_value(value)
            report['kept'].append(key)

    return output, report

def main():
    parser = argparse.ArgumentParser(
        description='Apply signed W8 symmetric per-channel QDQ to checkpoint weights.'
    )
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--report', type=Path, default=None)
    parser.add_argument('--keep-float-weight', action='store_true')
    args = parser.parse_args()

    output_path = args.output or args.checkpoint.with_name(
        f'{args.checkpoint.stem}_w8sym_perchannel_qdq.pth'
    )
    report_path = args.report or output_path.with_suffix('.json')

    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    container, wrapped_key, state_dict = load_state_dict_container(checkpoint)
    quantized_state, report = quantize_state_dict(
        state_dict, keep_float_weight=args.keep_float_weight
    )

    if wrapped_key is None:
        output_checkpoint = quantized_state
    else:
        output_checkpoint = copy.deepcopy(container)
        output_checkpoint[wrapped_key] = quantized_state

    report.update({
        'input': str(args.checkpoint),
        'output': str(output_path),
        'quantization': 'signed_w8_symmetric_per_channel_qdq',
        'qrange': [-127, 127],
        'axis': 0,
        'keep_float_weight': bool(args.keep_float_weight),
    })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output_checkpoint, output_path)
    report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')

    print(f'saved={output_path}')
    print(f'report={report_path}')
    print(f'quantized_count={len(report["quantized"])}')
    print(f'removed_float_weight_count={len(report["removed_float_weight"])}')

if __name__ == '__main__':
    main()
