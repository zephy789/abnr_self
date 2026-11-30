import argparse
import copy
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from archs.tbnr_conv4relu_arch import TBNRV0d4_qdq_sim_conv4reluablation  # noqa: E402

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
    scale = per_out_scale_detached(weight).reshape(-1, 1, 1, 1)
    qint = torch.round((weight.detach().float() / scale).clamp(-QMAX, QMAX))
    node = (qint * scale).detach()
    return (((weight.float() - node) / scale.detach()) ** 2).mean()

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

def tail_forward(x, weights, biases):
    y = x
    for idx in range(4):
        y = F.conv2d(y, weights[idx], biases[idx], padding=1)
    y = F.conv2d(y, weights[4], biases[4], padding=1)
    return y

def quantize_all_weights(sd):
    out = {}
    quantized = []
    for key, value in sd.items():
        if torch.is_tensor(value) and key.endswith('.weight') and value.ndim >= 2:
            out[key] = qdq_sym_s8_per_channel(value, axis=0).cpu()
            quantized.append(key)
        else:
            out[key] = value.detach().cpu().clone() if torch.is_tensor(value) else copy.deepcopy(value)
    return out, quantized

def build_checkpoint(base_ckpt, wrapped_key, sd):
    if wrapped_key is None:
        return sd
    out_ckpt = copy.deepcopy(base_ckpt)
    out_ckpt[wrapped_key] = sd
    if isinstance(out_ckpt, dict) and isinstance(out_ckpt.get('params_ema'), dict):
        out_ckpt['params_ema'] = copy.deepcopy(sd)
    return out_ckpt

def load_lq_sequence(raw_path, height, width, white_level, frm_count, frm_start, frm_end, blc):
    raw = np.fromfile(raw_path, dtype=np.uint16).astype(np.float32).reshape(frm_count, height, width)
    raw = raw[frm_start:frm_end]
    raw = (raw - blc) / white_level
    frames = frm_end - frm_start
    hei_pad = int(np.floor((height // 2) / 4 + 0.5) * 4)
    wid_pad = int(np.floor((width // 2) / 4 + 0.5) * 4)
    rggb = np.zeros((frames, hei_pad, wid_pad, 4), dtype=np.float32)
    rggb[:, :height // 2, :width // 2, 0] = raw[:, 0::2, 0::2]
    rggb[:, :height // 2, :width // 2, 1] = raw[:, 0::2, 1::2]
    rggb[:, :height // 2, :width // 2, 2] = raw[:, 1::2, 0::2]
    rggb[:, :height // 2, :width // 2, 3] = raw[:, 1::2, 1::2]
    if frames < 100:
        rggb = np.concatenate((rggb, rggb, rggb), axis=0)
    return torch.from_numpy(rggb.transpose(0, 3, 1, 2))

def collect_conv4_crops(sd, args, device):
    net = TBNRV0d4_qdq_sim_conv4reluablation(conv4_relu_upto=-1, quant=args.net_quant, output_relu=args.output_relu)
    missing, unexpected = net.load_state_dict(sd, strict=False)
    net.to(device).eval()
    captured = {'x': None}

    def pre_hook(_module, inputs):
        captured['x'] = inputs[0].detach()

    handle = net.conv4.register_forward_pre_hook(pre_hook)
    raw_files = sorted(Path(args.raw_dir).glob('*.raw'))
    if not raw_files:
        raise FileNotFoundError(f'No raw files under {args.raw_dir}')
    lq_seq = load_lq_sequence(raw_files[0], args.height, args.width, args.white_level,
                              args.frm_count, args.frm_start, args.frm_end, args.blc).to(device)
    rng = random.Random(args.seed)
    selected = set(args.frames)
    crops = []
    with torch.no_grad():
        hidden = torch.zeros((1, 32, lq_seq.shape[-2] // 2, lq_seq.shape[-1] // 2), device=device)
        for idx in range(lq_seq.shape[0]):
            _, hidden = net(lq_seq[idx:idx + 1], hidden)
            if idx in selected:
                x = captured['x']
                if x is None:
                    raise RuntimeError('conv4 input hook did not capture tensor')
                _, _, h, w = x.shape
                for _ in range(args.crops_per_frame):
                    top = rng.randrange(0, max(1, h - args.crop_size + 1))
                    left = rng.randrange(0, max(1, w - args.crop_size + 1))
                    crops.append(x[:, :, top:top + args.crop_size, left:left + args.crop_size].detach().cpu())
    handle.remove()
    if not crops:
        raise RuntimeError('No crops collected; check --frames')
    return crops, {'missing_keys': list(missing), 'unexpected_keys': list(unexpected), 'raw': str(raw_files[0])}

def optimize(weights, biases, crops, args, device):
    params = [
        torch.zeros(32, dtype=torch.float32, device=device, requires_grad=True),
        torch.zeros(32, dtype=torch.float32, device=device, requires_grad=True),
        torch.zeros(32, dtype=torch.float32, device=device, requires_grad=True),
        torch.zeros(16, dtype=torch.float32, device=device, requires_grad=True),
    ]
    opt = torch.optim.Adam(params, lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.steps, 1), eta_min=args.lr * 0.05)
    crops = [c.to(device) for c in crops]
    with torch.no_grad():
        targets = [tail_forward(c, weights, biases).detach() for c in crops]
        den = torch.stack([t.pow(2).mean() for t in targets]).mean().clamp_min(1e-10)
    history = []

    for step in range(args.steps):
        opt.zero_grad()
        log_scales = [torch.clamp(p, -args.max_log_scale, args.max_log_scale) for p in params]
        sw, sb = apply_scales_to_tail(weights, biases, log_scales)
        qsw = [fake_quant_sym_s8_ste(w, axis=0) for w in sw]
        mse = 0.0
        mean_loss = 0.0
        for crop, target in zip(crops, targets):
            pred = tail_forward(crop, qsw, sb)
            diff = pred - target
            mse = mse + diff.pow(2).mean() / den
            mean_loss = mean_loss + diff.mean(dim=(0, 2, 3)).pow(2).mean() / den
        mse = mse / len(crops)
        mean_loss = mean_loss / len(crops)
        grid = torch.stack([weight_grid_loss(w) for w in sw]).mean()
        bgrid = torch.stack([bias_grid_loss(b, w) for b, w in zip(sb, sw)]).mean()
        reg = sum(x.pow(2).mean() for x in log_scales)
        range_penalty = sum(torch.relu(p.abs() - args.max_log_scale).pow(2).mean() for p in params)
        loss = (args.output_weight * mse + args.mean_weight * mean_loss +
                args.grid_weight * grid + args.bias_grid_weight * bgrid +
                args.scale_reg * reg + args.range_reg * range_penalty)
        loss.backward()
        opt.step()
        scheduler.step()
        if step in {0, args.steps // 4, args.steps // 2, args.steps - 1}:
            history.append({
                'step': step,
                'loss': float(loss.detach()),
                'tail_rel_mse': float(mse.detach()),
                'tail_mean_rel_mse': float(mean_loss.detach()),
                'grid_loss_step2': float(grid.detach()),
                'bias_grid_loss_step2': float(bgrid.detach()),
                'scale_log_absmax': float(max(torch.clamp(p.detach(), -args.max_log_scale, args.max_log_scale).abs().max() for p in params)),
            })
    return [torch.clamp(p.detach(), -args.max_log_scale, args.max_log_scale).cpu() for p in params], history

def evaluate_tail(weights, biases, log_scales, crops, device):
    weights = [w.to(device) for w in weights]
    biases = [b.to(device) for b in biases]
    crops = [c.to(device) for c in crops]
    with torch.no_grad():
        targets = [tail_forward(c, weights, biases) for c in crops]
        den = torch.stack([t.pow(2).mean() for t in targets]).mean().clamp_min(1e-10)
        base_qw = [qdq_sym_s8_per_channel(w, axis=0).float().to(device) for w in weights]
        base_mse = []
        base_mean = []
        for c, t in zip(crops, targets):
            d = tail_forward(c, base_qw, biases) - t
            base_mse.append(d.pow(2).mean() / den)
            base_mean.append(d.mean(dim=(0, 2, 3)).pow(2).mean() / den)
        sw, sb = apply_scales_to_tail(weights, biases, [s.to(device) for s in log_scales])
        qsw = [qdq_sym_s8_per_channel(w, axis=0).float().to(device) for w in sw]
        opt_mse = []
        opt_mean = []
        for c, t in zip(crops, targets):
            d = tail_forward(c, qsw, sb) - t
            opt_mse.append(d.pow(2).mean() / den)
            opt_mean.append(d.mean(dim=(0, 2, 3)).pow(2).mean() / den)
    return {
        'base_tail_rel_mse': float(torch.stack(base_mse).mean().cpu()),
        'base_tail_mean_rel_mse': float(torch.stack(base_mean).mean().cpu()),
        'optimized_tail_rel_mse': float(torch.stack(opt_mse).mean().cpu()),
        'optimized_tail_mean_rel_mse': float(torch.stack(opt_mean).mean().cpu()),
    }

def main():
    parser = argparse.ArgumentParser(description='Data-aware equivalent channel scale optimization for conv4/outc W8 weights.')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--raw-dir', type=Path, required=True)
    parser.add_argument('--output-float', type=Path, required=True)
    parser.add_argument('--output-w8sym', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--height', type=int, default=1080)
    parser.add_argument('--width', type=int, default=1920)
    parser.add_argument('--white-level', type=float, default=4095.0)
    parser.add_argument('--frm-count', type=int, default=50)
    parser.add_argument('--frm-start', type=int, default=0)
    parser.add_argument('--frm-end', type=int, default=50)
    parser.add_argument('--blc', type=float, default=0.0)
    parser.add_argument('--frames', type=int, nargs='+', default=[30])
    parser.add_argument('--crops-per-frame', type=int, default=16)
    parser.add_argument('--crop-size', type=int, default=96)
    parser.add_argument('--steps', type=int, default=1200)
    parser.add_argument('--lr', type=float, default=0.02)
    parser.add_argument('--output-weight', type=float, default=1.0)
    parser.add_argument('--mean-weight', type=float, default=8.0)
    parser.add_argument('--grid-weight', type=float, default=0.01)
    parser.add_argument('--bias-grid-weight', type=float, default=0.005)
    parser.add_argument('--scale-reg', type=float, default=1e-4)
    parser.add_argument('--range-reg', type=float, default=1.0)
    parser.add_argument('--max-log-scale', type=float, default=0.7)
    parser.add_argument('--net-quant', type=int, default=0)
    parser.add_argument('--output-relu', action='store_true')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(args.checkpoint, map_location='cpu')
    container, wrapped_key, sd = load_state_dict_container(ckpt)
    crops, collect_report = collect_conv4_crops(sd, args, device)
    weights = [sd[key].detach().float().to(device) for key in TAIL_WEIGHTS]
    biases = [sd[key].detach().float().to(device) for key in TAIL_BIASES]
    log_scales, history = optimize(weights, biases, crops, args, device)
    eval_report = evaluate_tail(weights, biases, log_scales, crops, device)
    scaled_weights, scaled_biases = apply_scales_to_tail(
        [w.cpu() for w in weights], [b.cpu() for b in biases], log_scales)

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
        'raw_dir': str(args.raw_dir),
        'output_float': str(args.output_float),
        'output_w8sym': str(args.output_w8sym),
        'device': str(device),
        'collect': collect_report,
        'objective': {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        'history': history,
        'tail_eval': eval_report,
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
        'note': 'Equivalent diagonal channel scaling is optimized on real conv4 input crops. Float tail is equivalent to original linear conv4/outc chain when conv4 ReLU and activation QDQ are disabled.',
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
