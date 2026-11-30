import argparse
import copy
import json
from pathlib import Path

import torch

TAIL_LAYERS = [
    ('conv4.0.conv_a.weight', 'conv4.0.conv_a.bias'),
    ('conv4.1.conv_a.weight', 'conv4.1.conv_a.bias'),
    ('conv4.2.conv_a.weight', 'conv4.2.conv_a.bias'),
    ('conv4.3.conv_a.weight', 'conv4.3.conv_a.bias'),
    ('outc.conv.weight', 'outc.conv.bias'),
]

def load_state_dict_container(checkpoint):
    if isinstance(checkpoint, dict) and 'params' in checkpoint and isinstance(checkpoint['params'], dict):
        return checkpoint, 'params', checkpoint['params']
    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint and isinstance(checkpoint['state_dict'], dict):
        return checkpoint, 'state_dict', checkpoint['state_dict']
    if isinstance(checkpoint, dict):
        return checkpoint, None, checkpoint
    raise TypeError(f'Unsupported checkpoint type: {type(checkpoint)!r}')

def extract_tail(state_dict):
    weights = []
    biases = []
    for weight_key, bias_key in TAIL_LAYERS:
        weights.append(state_dict[weight_key].detach().float().clone())
        biases.append(state_dict[bias_key].detach().float().clone())
    return weights, biases

def tensor_absmax_per_out_channel(weight):
    return weight.detach().float().abs().reshape(weight.shape[0], -1).max(dim=1).values

def tail_stats(weights):
    stats = {}
    for (weight_key, _), weight in zip(TAIL_LAYERS, weights):
        absmax = tensor_absmax_per_out_channel(weight)
        stats[weight_key] = {
            'shape': list(weight.shape),
            'absmax_min': float(absmax.min().item()),
            'absmax_max': float(absmax.max().item()),
            'absmax_mean': float(absmax.mean().item()),
        }
    return stats

def apply_cle_once(weights, biases, eps=1e-8):
    # Ignore nonlinearities between conv4.* and outc, matching the previous tail-CLE experiments.
    for idx in range(len(weights) - 1):
        w1 = weights[idx]
        b1 = biases[idx]
        w2 = weights[idx + 1]

        prev_out = w1.abs().reshape(w1.shape[0], -1).max(dim=1).values
        next_in = w2.abs().permute(1, 0, 2, 3).reshape(w2.shape[1], -1).max(dim=1).values
        scale = torch.sqrt((next_in + eps) / (prev_out + eps))
        scale = torch.clamp(scale, 1e-3, 1e3)

        weights[idx] = w1 * scale.view(-1, 1, 1, 1)
        biases[idx] = b1 * scale
        weights[idx + 1] = w2 / scale.view(1, -1, 1, 1)

    return weights, biases

def apply_cle(weights, biases, num_iters):
    for _ in range(num_iters):
        weights, biases = apply_cle_once(weights, biases)
    return weights, biases

def main():
    parser = argparse.ArgumentParser(description='Apply no-ReLU cross-layer equalization to conv4.* + outc weights.')
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, default=None)
    parser.add_argument('--iters', type=int, default=20)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    container, wrapped_key, state_dict = load_state_dict_container(checkpoint)

    weights, biases = extract_tail(state_dict)
    before = tail_stats(weights)
    weights, biases = apply_cle(weights, biases, args.iters)
    after = tail_stats(weights)

    new_state_dict = {}
    for key, value in state_dict.items():
        if 'float_weight' in key:
            continue
        new_state_dict[key] = value.detach().clone() if isinstance(value, torch.Tensor) else value

    for (weight_key, bias_key), weight, bias in zip(TAIL_LAYERS, weights, biases):
        new_state_dict[weight_key] = weight.to(state_dict[weight_key].dtype)
        new_state_dict[bias_key] = bias.to(state_dict[bias_key].dtype)

    if wrapped_key is None:
        output_checkpoint = new_state_dict
    else:
        output_checkpoint = copy.deepcopy(container)
        output_checkpoint[wrapped_key] = new_state_dict

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output_checkpoint, args.output)

    report_path = args.report or args.output.with_suffix('.json')
    report = {
        'input': str(args.checkpoint),
        'output': str(args.output),
        'cle_iters': args.iters,
        'tail_layers': [weight_key for weight_key, _ in TAIL_LAYERS],
        'before': before,
        'after': after,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')

    print(f'saved={args.output}')
    print(f'report={report_path}')

if __name__ == '__main__':
    main()
