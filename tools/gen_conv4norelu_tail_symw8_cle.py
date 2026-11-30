import argparse
import copy
from pathlib import Path

import torch

QMAX = 127.0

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

def qdq_sym_s8_per_channel(tensor: torch.Tensor, axis: int = 0) -> torch.Tensor:
    work = tensor.detach().to(torch.float32)
    moved = torch.moveaxis(work, axis, 0)
    flat = moved.reshape(moved.shape[0], -1)
    absmax = torch.clamp(flat.abs().max(dim=1).values, min=1e-8)
    scale = absmax / QMAX
    view_shape = [moved.shape[0]] + [1] * (moved.ndim - 1)
    scale_view = scale.reshape(view_shape)
    quant = torch.round(moved / scale_view)
    quant = torch.clamp(quant, -QMAX, QMAX)
    dequant = quant * scale_view
    dequant = torch.moveaxis(dequant, 0, axis)
    return dequant.to(tensor.dtype)

def is_tail_key(key: str) -> bool:
    return any(key.startswith(prefix.split('.weight')[0]) for prefix, _ in TAIL_LAYERS)

def copy_common(sd, quantize_common=False):
    out_sd = {}
    for key, value in sd.items():
        if 'float_weight' in key or is_tail_key(key):
            continue
        if not isinstance(value, torch.Tensor):
            out_sd[key] = value
        elif quantize_common and key.endswith('.weight') and value.ndim >= 2:
            out_sd[key] = qdq_sym_s8_per_channel(value, axis=0)
        else:
            out_sd[key] = value.detach().clone()
    return out_sd

def extract_tail(sd):
    pairs = [(sd[wk].detach().float().clone(), sd[bk].detach().float().clone()) for wk, bk in TAIL_LAYERS]
    weights, biases = zip(*pairs)
    return list(weights), list(biases)

def apply_cle_once(weights, biases, eps=1e-8):
    for idx in range(len(weights) - 1):
        w1 = weights[idx]
        b1 = biases[idx]
        w2 = weights[idx + 1]

        left = w1.abs().reshape(w1.shape[0], -1).max(dim=1).values
        right = w2.abs().permute(1, 0, 2, 3).reshape(w2.shape[1], -1).max(dim=1).values
        scale = torch.sqrt((right + eps) / (left + eps))
        scale = torch.clamp(scale, 1e-3, 1e3)

        weights[idx] = w1 * scale.view(-1, 1, 1, 1)
        biases[idx] = b1 * scale
        weights[idx + 1] = w2 / scale.view(1, -1, 1, 1)
    return weights, biases

def apply_cle(weights, biases, num_iters=20):
    for _ in range(num_iters):
        weights, biases = apply_cle_once(weights, biases)
    return weights, biases

def build_checkpoint(base_ckpt, wrapped_key, sd, use_cle=True, quantize_common=False):
    out_sd = copy_common(sd, quantize_common=quantize_common)
    weights, biases = extract_tail(sd)
    if use_cle:
        weights, biases = apply_cle(weights, biases, num_iters=20)

    for (wk, bk), w, b in zip(TAIL_LAYERS, weights, biases):
        out_sd[wk] = qdq_sym_s8_per_channel(w.to(sd[wk].dtype), axis=0)
        out_sd[bk] = b.to(sd[bk].dtype)

    out_ckpt = copy.deepcopy(base_ckpt)
    if wrapped_key is None:
        out_ckpt = out_sd
    else:
        out_ckpt[wrapped_key] = out_sd
    return out_ckpt

def main():
    parser = argparse.ArgumentParser(description='Generate conv4(no ReLU)+outc CLE checkpoints with symmetric S8 per-channel weight QDQ.')
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--output-tail-cle', type=Path, required=True)
    parser.add_argument('--output-full-cle', type=Path, required=True)
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location='cpu')
    container, wrapped_key, sd = load_state_dict_container(ckpt)

    tail_ckpt = build_checkpoint(container, wrapped_key, sd, use_cle=True, quantize_common=False)
    torch.save(tail_ckpt, args.output_tail_cle)
    print(f'saved_tail_cle={args.output_tail_cle}')

    full_ckpt = build_checkpoint(container, wrapped_key, sd, use_cle=True, quantize_common=True)
    torch.save(full_ckpt, args.output_full_cle)
    print(f'saved_full_cle={args.output_full_cle}')

if __name__ == '__main__':
    main()
