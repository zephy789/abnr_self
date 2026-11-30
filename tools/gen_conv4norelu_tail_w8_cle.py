import argparse
import copy
from pathlib import Path

import torch

QMIN = -128.0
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

def copy_common(sd):
    out_sd = {}
    for key, value in sd.items():
        if 'float_weight' in key:
            continue
        if any(key.startswith(prefix.split('.weight')[0]) for prefix, _ in TAIL_LAYERS):
            continue
        out_sd[key] = value.detach().clone() if isinstance(value, torch.Tensor) else value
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

        a = w1.abs().reshape(w1.shape[0], -1).max(dim=1).values
        b = w2.abs().permute(1, 0, 2, 3).reshape(w2.shape[1], -1).max(dim=1).values
        scale = torch.sqrt((b + eps) / (a + eps))
        scale = torch.clamp(scale, 1e-3, 1e3)

        weights[idx] = w1 * scale.view(-1, 1, 1, 1)
        biases[idx] = b1 * scale
        weights[idx + 1] = w2 / scale.view(1, -1, 1, 1)
    return weights, biases

def apply_cle(weights, biases, num_iters=20):
    for _ in range(num_iters):
        weights, biases = apply_cle_once(weights, biases)
    return weights, biases

def build_quantized_tail_checkpoint(base_ckpt, wrapped_key, sd, use_cle=False):
    out_sd = copy_common(sd)
    weights, biases = extract_tail(sd)
    if use_cle:
        weights, biases = apply_cle(weights, biases, num_iters=20)

    for (wk, bk), w, b in zip(TAIL_LAYERS, weights, biases):
        out_sd[wk] = qdq_minmax_s8_per_channel(w.to(sd[wk].dtype), axis=0)
        out_sd[bk] = b.to(sd[bk].dtype)

    out_ckpt = copy.deepcopy(base_ckpt)
    if wrapped_key is None:
        out_ckpt = out_sd
    else:
        out_ckpt[wrapped_key] = out_sd
    return out_ckpt

def main():
    parser = argparse.ArgumentParser(description='Generate conv4(no relu)+outc tail-only W8 checkpoints with and without cross-layer equalization.')
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--output-direct', type=Path, required=True)
    parser.add_argument('--output-cle', type=Path, required=True)
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location='cpu')
    container, wrapped_key, sd = load_state_dict_container(ckpt)

    direct_ckpt = build_quantized_tail_checkpoint(container, wrapped_key, sd, use_cle=False)
    torch.save(direct_ckpt, args.output_direct)
    print(f'saved_direct={args.output_direct}')

    cle_ckpt = build_quantized_tail_checkpoint(container, wrapped_key, sd, use_cle=True)
    torch.save(cle_ckpt, args.output_cle)
    print(f'saved_cle={args.output_cle}')

if __name__ == '__main__':
    main()
