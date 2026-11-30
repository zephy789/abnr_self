import argparse
import copy
import json
from pathlib import Path

import torch

QMAX = 127.0
TAIL_WEIGHTS = [
    'conv4.0.conv_a.weight',
    'conv4.1.conv_a.weight',
    'conv4.2.conv_a.weight',
    'conv4.3.conv_a.weight',
    'outc.conv.weight',
]
TAIL_BIASES = [
    'conv4.0.conv_a.bias',
    'conv4.1.conv_a.bias',
    'conv4.2.conv_a.bias',
    'conv4.3.conv_a.bias',
    'outc.conv.bias',
]

def load_state_dict_container(checkpoint):
    if isinstance(checkpoint, dict) and 'params' in checkpoint and isinstance(checkpoint['params'], dict):
        return checkpoint, 'params', checkpoint['params']
    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint and isinstance(checkpoint['state_dict'], dict):
        return checkpoint, 'state_dict', checkpoint['state_dict']
    if isinstance(checkpoint, dict):
        return checkpoint, None, checkpoint
    raise TypeError(f'Unsupported checkpoint type: {type(checkpoint)!r}')

def fake_quant_sym_s8_per_channel_ste(tensor, axis=0):
    moved = torch.moveaxis(tensor, axis, 0)
    flat = moved.reshape(moved.shape[0], -1)
    absmax = flat.abs().amax(dim=1).clamp_min(1e-8)
    scale = absmax / QMAX
    view_shape = [moved.shape[0]] + [1] * (moved.ndim - 1)
    q = torch.round(moved / scale.reshape(view_shape)).clamp(-QMAX, QMAX) * scale.reshape(view_shape)
    q = torch.moveaxis(q, 0, axis)
    return tensor + (q - tensor).detach()

def qdq_sym_s8_per_channel(tensor, axis=0):
    with torch.no_grad():
        return fake_quant_sym_s8_per_channel_ste(tensor.float(), axis=axis).to(tensor.dtype)

def apply_scales_to_weights(weights, biases, log_scales):
    s0, s1, s2, s3 = [x.exp() for x in log_scales]
    out_w = []
    out_b = []
    out_w.append(weights[0] * s0.view(-1, 1, 1, 1))
    out_b.append(biases[0] * s0)
    out_w.append(weights[1] * s1.view(-1, 1, 1, 1) / s0.view(1, -1, 1, 1))
    out_b.append(biases[1] * s1)
    out_w.append(weights[2] * s2.view(-1, 1, 1, 1) / s1.view(1, -1, 1, 1))
    out_b.append(biases[2] * s2)
    out_w.append(weights[3] * s3.view(-1, 1, 1, 1) / s2.view(1, -1, 1, 1))
    out_b.append(biases[3] * s3)
    out_w.append(weights[4] / s3.view(1, -1, 1, 1))
    out_b.append(biases[4])
    return out_w, out_b

def dc_product(weights):
    mats = [w.sum(dim=(2, 3)) for w in weights]
    prod = mats[-1]
    for mat in reversed(mats[:-1]):
        prod = prod @ mat
    return prod

def optimize_scales(weights, biases, steps, lr, scale_reg, range_reg):
    log_scales = [
        torch.zeros(32, dtype=torch.float32, requires_grad=True),
        torch.zeros(32, dtype=torch.float32, requires_grad=True),
        torch.zeros(32, dtype=torch.float32, requires_grad=True),
        torch.zeros(16, dtype=torch.float32, requires_grad=True),
    ]
    opt = torch.optim.Adam(log_scales, lr=lr)
    target = dc_product(weights).detach()
    history = []
    for step in range(steps):
        opt.zero_grad()
        sw, _ = apply_scales_to_weights(weights, biases, log_scales)
        qsw = [fake_quant_sym_s8_per_channel_ste(w, axis=0) for w in sw]
        pred = dc_product(qsw)
        row_loss = ((pred - target) ** 2).mean()
        reg = sum((x ** 2).mean() for x in log_scales) * scale_reg
        # Softly avoid extreme re-balancing that would make real ReLU behavior fragile.
        range_penalty = sum(torch.relu(x.abs() - 1.5).pow(2).mean() for x in log_scales) * range_reg
        loss = row_loss + reg + range_penalty
        loss.backward()
        opt.step()
        if step in {0, steps // 4, steps // 2, steps - 1}:
            with torch.no_grad():
                history.append({
                    'step': step,
                    'loss': float(loss),
                    'dc_rmse': float(torch.sqrt(((pred - target) ** 2).mean())),
                    'scale_absmax': float(max(x.abs().max() for x in log_scales)),
                })
    return [x.detach() for x in log_scales], history

def quantize_all_weights(sd):
    out = {}
    quantized = []
    for key, value in sd.items():
        if torch.is_tensor(value) and key.endswith('.weight') and value.ndim >= 2:
            out[key] = qdq_sym_s8_per_channel(value, axis=0)
            quantized.append(key)
        else:
            out[key] = value.detach().clone() if torch.is_tensor(value) else copy.deepcopy(value)
    return out, quantized

def build_checkpoint(base_ckpt, wrapped_key, sd):
    out_ckpt = copy.deepcopy(base_ckpt)
    if wrapped_key is None:
        return sd
    out_ckpt[wrapped_key] = sd
    if isinstance(out_ckpt, dict) and 'params_ema' in out_ckpt and isinstance(out_ckpt['params_ema'], dict):
        out_ckpt['params_ema'] = copy.deepcopy(sd)
    return out_ckpt

def main():
    parser = argparse.ArgumentParser(description='Optimize ReLU-safe diagonal tail equalization for W8 DC/color response.')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-float', type=Path, required=True)
    parser.add_argument('--output-w8sym', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--lr', type=float, default=0.03)
    parser.add_argument('--scale-reg', type=float, default=1e-5)
    parser.add_argument('--range-reg', type=float, default=1e-3)
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location='cpu')
    container, wrapped_key, sd = load_state_dict_container(ckpt)
    weights = [sd[key].detach().float().clone() for key in TAIL_WEIGHTS]
    biases = [sd[key].detach().float().clone() for key in TAIL_BIASES]

    log_scales, history = optimize_scales(weights, biases, args.steps, args.lr, args.scale_reg, args.range_reg)
    scaled_weights, scaled_biases = apply_scales_to_weights(weights, biases, log_scales)

    float_sd = {key: value.detach().clone() if torch.is_tensor(value) else copy.deepcopy(value)
                for key, value in sd.items()}
    for key, value in zip(TAIL_WEIGHTS, scaled_weights):
        float_sd[key] = value.to(float_sd[key].dtype)
    for key, value in zip(TAIL_BIASES, scaled_biases):
        float_sd[key] = value.to(float_sd[key].dtype)

    args.output_float.parent.mkdir(parents=True, exist_ok=True)
    torch.save(build_checkpoint(container, wrapped_key, float_sd), args.output_float)
    w8_sd, quantized = quantize_all_weights(float_sd)
    args.output_w8sym.parent.mkdir(parents=True, exist_ok=True)
    torch.save(build_checkpoint(container, wrapped_key, w8_sd), args.output_w8sym)

    with torch.no_grad():
        target = dc_product(weights)
        base_q = dc_product([qdq_sym_s8_per_channel(w, axis=0).float() for w in weights])
        opt_q = dc_product([qdq_sym_s8_per_channel(w, axis=0).float() for w in scaled_weights])
        report = {
            'checkpoint': str(args.checkpoint),
            'output_float': str(args.output_float),
            'output_w8sym': str(args.output_w8sym),
            'history': history,
            'dc_rmse_base': float(torch.sqrt(((base_q - target) ** 2).mean())),
            'dc_rmse_optimized': float(torch.sqrt(((opt_q - target) ** 2).mean())),
            'scale_stats': [
                {
                    'name': f'scale_after_conv4.{idx}',
                    'min': float(s.exp().min()),
                    'max': float(s.exp().max()),
                    'mean': float(s.exp().mean()),
                    'log_absmax': float(s.abs().max()),
                }
                for idx, s in enumerate(log_scales)
            ],
            'quantized_weight_tensors': quantized,
            'note': 'Positive diagonal channel scaling is exactly ReLU-safe and function-preserving before W8 QDQ.',
        }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
