import argparse
import copy
from pathlib import Path

import torch
import torch.nn.functional as F

def load_state_dict_container(checkpoint):
    if isinstance(checkpoint, dict) and 'params' in checkpoint and isinstance(checkpoint['params'], dict):
        return checkpoint, 'params', checkpoint['params']
    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint and isinstance(checkpoint['state_dict'], dict):
        return checkpoint, 'state_dict', checkpoint['state_dict']
    if isinstance(checkpoint, dict):
        return checkpoint, None, checkpoint
    raise TypeError(f'Unsupported checkpoint type: {type(checkpoint)!r}')

def make_tail_modules(sd):
    return [
        (sd['conv4.0.conv_a.weight'].float(), sd['conv4.0.conv_a.bias'].float(), 1),
        (sd['conv4.1.conv_a.weight'].float(), sd['conv4.1.conv_a.bias'].float(), 1),
        (sd['conv4.2.conv_a.weight'].float(), sd['conv4.2.conv_a.bias'].float(), 1),
        (sd['conv4.3.conv_a.weight'].float(), sd['conv4.3.conv_a.bias'].float(), 1),
        (sd['outc.conv.weight'].float(), sd['outc.conv.bias'].float(), 1),
    ]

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

def main():
    parser = argparse.ArgumentParser(description='Generate float fused11 checkpoint for conv4(no relu)+outc tail.')
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location='cpu')
    container, wrapped_key, sd = load_state_dict_container(ckpt)
    fused_w, fused_b = fuse_tail_via_impulse(sd)

    out_sd = {}
    for key, value in sd.items():
        if 'float_weight' in key:
            continue
        if key.startswith('conv4.') or key.startswith('outc.'):
            continue
        out_sd[key] = value.detach().clone() if isinstance(value, torch.Tensor) else value

    out_sd['tail.conv.weight'] = fused_w.to(sd['outc.conv.weight'].dtype)
    out_sd['tail.conv.bias'] = fused_b.to(sd['outc.conv.bias'].dtype)

    out_ckpt = copy.deepcopy(container)
    if wrapped_key is None:
        out_ckpt = out_sd
    else:
        out_ckpt[wrapped_key] = out_sd
    torch.save(out_ckpt, args.output)
    print(f'saved={args.output}')

if __name__ == '__main__':
    main()
