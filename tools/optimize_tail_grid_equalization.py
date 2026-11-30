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

def qdq_sym_s8_per_channel(tensor, axis=0):
    work = tensor.detach().float()
    moved = torch.moveaxis(work, axis, 0)
    flat = moved.reshape(moved.shape[0], -1)
    absmax = flat.abs().amax(dim=1).clamp_min(1e-8)
    scale = absmax / QMAX
    view_shape = [moved.shape[0]] + [1] * (moved.ndim - 1)
    scale_view = scale.reshape(view_shape)
    q = torch.round(moved / scale_view).clamp(-QMAX, QMAX)
    dq = q * scale_view
    return torch.moveaxis(dq, 0, axis).to(tensor.dtype)

def fake_quant_sym_s8_ste(tensor, axis=0):
    with torch.no_grad():
        node = qdq_sym_s8_per_channel(tensor, axis=axis).float()
    return tensor + (node - tensor).detach()

def per_out_scale_detached(weight):
    flat = weight.detach().float().reshape(weight.shape[0], -1)
    return flat.abs().amax(dim=1).clamp_min(1e-8) / QMAX

def weight_grid_loss(weight):
    moved = weight.float()
    scale = per_out_scale_detached(moved).reshape(-1, 1, 1, 1)
    qint = torch.round((moved.detach() / scale).clamp(-QMAX, QMAX))
    node = (qint * scale).detach()
    # Unit is quantization step, so this directly measures distance to int8 grid nodes.
    return (((moved - node) / scale.detach()) ** 2).mean()

def bias_grid_loss(bias, weight):
    scale = per_out_scale_detached(weight).detach()
    qint = torch.round(bias.detach().float() / scale)
    node = (qint * scale).detach()
    return (((bias.float() - node) / scale) ** 2).mean()

def apply_scales_to_tail(weights, biases, log_scales):
    s0, s1, s2, s3 = [x.exp() for x in log_scales]
    out_w = [
        weights[0] * s0.view(-1, 1, 1, 1),
        weights[1] * s1.view(-1, 1, 1, 1) / s0.view(1, -1, 1, 1),
        weights[2] * s2.view(-1, 1, 1, 1) / s1.view(1, -1, 1, 1),
        weights[3] * s3.view(-1, 1, 1, 1) / s2.view(1, -1, 1, 1),
        weights[4] / s3.view(1, -1, 1, 1),
    ]
    out_b = [
        biases[0] * s0,
        biases[1] * s1,
        biases[2] * s2,
        biases[3] * s3,
        biases[4],
    ]
    return out_w, out_b

def fold_linear_tail(weights, biases):
    mats = [w.float().sum(dim=(2, 3)) for w in weights]
    prod = mats[0]
    bias = biases[0].float()
    for mat, cur_bias in zip(mats[1:], biases[1:]):
        prod = mat @ prod
        bias = mat @ bias + cur_bias.float()
    return prod, bias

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
    if wrapped_key is None:
        return sd
    out_ckpt = copy.deepcopy(base_ckpt)
    out_ckpt[wrapped_key] = sd
    if isinstance(out_ckpt, dict) and isinstance(out_ckpt.get('params_ema'), dict):
        out_ckpt['params_ema'] = copy.deepcopy(sd)
    return out_ckpt

def hard_metrics(weights, biases, target_prod, target_bias):
    qweights = [qdq_sym_s8_per_channel(w, axis=0).float() for w in weights]
    qprod, qbias = fold_linear_tail(qweights, biases)
    prod_den = target_prod.pow(2).mean().clamp_min(1e-12)
    bias_den = target_bias.pow(2).mean().clamp_min(1e-12)
    grid = torch.stack([weight_grid_loss(w).detach() for w in weights]).mean()
    bgrid = torch.stack([bias_grid_loss(b, w).detach() for b, w in zip(biases, weights)]).mean()
    return {
        'grid_loss_step2': float(grid),
        'bias_grid_loss_step2': float(bgrid),
        'dc_matrix_rel_rmse': float(torch.sqrt(((qprod - target_prod) ** 2).mean() / prod_den)),
        'dc_bias_rel_rmse': float(torch.sqrt(((qbias - target_bias) ** 2).mean() / bias_den)),
        'dc_bias_abs_error': (qbias - target_bias).tolist(),
    }

def optimize(weights, biases, args):
    params = [
        torch.zeros(32, dtype=torch.float32, requires_grad=True),
        torch.zeros(32, dtype=torch.float32, requires_grad=True),
        torch.zeros(32, dtype=torch.float32, requires_grad=True),
        torch.zeros(16, dtype=torch.float32, requires_grad=True),
    ]
    opt = torch.optim.Adam(params, lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.steps, 1), eta_min=args.lr * 0.05)
    target_prod, target_bias = fold_linear_tail(weights, biases)
    target_prod = target_prod.detach()
    target_bias = target_bias.detach()
    prod_den = target_prod.pow(2).mean().clamp_min(1e-12)
    bias_den = target_bias.pow(2).mean().clamp_min(1e-12)
    history = []

    for step in range(args.steps):
        opt.zero_grad()
        log_scales = [torch.clamp(p, -args.max_log_scale, args.max_log_scale) for p in params]
        sw, sb = apply_scales_to_tail(weights, biases, log_scales)
        qsw = [fake_quant_sym_s8_ste(w, axis=0) for w in sw]
        qprod, qbias = fold_linear_tail(qsw, sb)

        grid_loss = torch.stack([weight_grid_loss(w) for w in sw]).mean()
        bias_grid = torch.stack([bias_grid_loss(b, w) for b, w in zip(sb, sw)]).mean()
        dc_mat = ((qprod - target_prod) ** 2).mean() / prod_den
        dc_bias = ((qbias - target_bias) ** 2).mean() / bias_den
        reg = sum((x ** 2).mean() for x in log_scales)
        range_penalty = sum(torch.relu(p.abs() - args.max_log_scale).pow(2).mean() for p in params)
        loss = (args.grid_weight * grid_loss + args.bias_grid_weight * bias_grid +
                args.dc_matrix_weight * dc_mat + args.dc_bias_weight * dc_bias +
                args.scale_reg * reg + args.range_reg * range_penalty)
        loss.backward()
        opt.step()
        scheduler.step()

        if step in {0, args.steps // 4, args.steps // 2, args.steps - 1}:
            with torch.no_grad():
                history.append({
                    'step': step,
                    'loss': float(loss),
                    'grid_loss_step2': float(grid_loss),
                    'bias_grid_loss_step2': float(bias_grid),
                    'dc_matrix_rel_rmse': float(torch.sqrt(dc_mat)),
                    'dc_bias_rel_rmse': float(torch.sqrt(dc_bias)),
                    'scale_log_absmax': float(max(x.abs().max() for x in log_scales)),
                })

    log_scales = [torch.clamp(p.detach(), -args.max_log_scale, args.max_log_scale) for p in params]
    return log_scales, history

def main():
    parser = argparse.ArgumentParser(description='Optimize conv4/outc equivalent channel scales toward symmetric W8 quantization grid nodes.')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-float', type=Path, required=True)
    parser.add_argument('--output-w8sym', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--lr', type=float, default=0.03)
    parser.add_argument('--grid-weight', type=float, default=0.05)
    parser.add_argument('--bias-grid-weight', type=float, default=0.01)
    parser.add_argument('--dc-matrix-weight', type=float, default=1.0)
    parser.add_argument('--dc-bias-weight', type=float, default=2.0)
    parser.add_argument('--scale-reg', type=float, default=1e-4)
    parser.add_argument('--range-reg', type=float, default=1.0)
    parser.add_argument('--max-log-scale', type=float, default=1.0)
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location='cpu')
    container, wrapped_key, sd = load_state_dict_container(ckpt)
    weights = [sd[key].detach().float().clone() for key in TAIL_WEIGHTS]
    biases = [sd[key].detach().float().clone() for key in TAIL_BIASES]
    target_prod, target_bias = fold_linear_tail(weights, biases)
    before = hard_metrics(weights, biases, target_prod, target_bias)

    log_scales, history = optimize(weights, biases, args)
    scaled_weights, scaled_biases = apply_scales_to_tail(weights, biases, log_scales)
    after = hard_metrics(scaled_weights, scaled_biases, target_prod, target_bias)

    float_sd = {key: value.detach().clone() if torch.is_tensor(value) else copy.deepcopy(value)
                for key, value in sd.items() if 'float_weight' not in key}
    for key, value in zip(TAIL_WEIGHTS, scaled_weights):
        float_sd[key] = value.to(sd[key].dtype)
    for key, value in zip(TAIL_BIASES, scaled_biases):
        float_sd[key] = value.to(sd[key].dtype)

    args.output_float.parent.mkdir(parents=True, exist_ok=True)
    torch.save(build_checkpoint(container, wrapped_key, float_sd), args.output_float)
    w8_sd, quantized = quantize_all_weights(float_sd)
    args.output_w8sym.parent.mkdir(parents=True, exist_ok=True)
    torch.save(build_checkpoint(container, wrapped_key, w8_sd), args.output_w8sym)

    report = {
        'checkpoint': str(args.checkpoint),
        'output_float': str(args.output_float),
        'output_w8sym': str(args.output_w8sym),
        'objective': {
            'steps': args.steps,
            'lr': args.lr,
            'grid_weight': args.grid_weight,
            'bias_grid_weight': args.bias_grid_weight,
            'dc_matrix_weight': args.dc_matrix_weight,
            'dc_bias_weight': args.dc_bias_weight,
            'scale_reg': args.scale_reg,
            'max_log_scale': args.max_log_scale,
        },
        'before': before,
        'after': after,
        'history': history,
        'scale_stats': [
            {
                'name': name,
                'min': float(s.exp().min()),
                'max': float(s.exp().max()),
                'mean': float(s.exp().mean()),
                'log_absmax': float(s.abs().max()),
            }
            for name, s in zip(['after_conv4.0', 'after_conv4.1', 'after_conv4.2', 'after_conv4.3'], log_scales)
        ],
        'quantized_weight_tensors': quantized,
        'note': 'The float tail is equivalent to the original linear conv4/outc chain when intermediate ReLU is ignored. The objective pulls transformed weights/biases toward symmetric int8 per-output-channel grid nodes and preserves folded DC response after W8 QDQ.',
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
