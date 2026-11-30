import argparse
import copy
import json
import sys
from pathlib import Path

import torch

TOOL_DIR = Path(__file__).resolve().parent
if str(TOOL_DIR) not in sys.path:
    sys.path.insert(0, str(TOOL_DIR))

import optimize_tail_activation_equalization as base

TAIL_WEIGHTS = base.TAIL_WEIGHTS
TAIL_BIASES = base.TAIL_BIASES

def apply_matrix_boundary(weights, biases, a_mat, boundary):
    out_w = [w for w in weights]
    out_b = [b for b in biases]
    m = torch.matrix_exp(a_mat)
    minv = torch.matrix_exp(-a_mat)

    left_w = out_w[boundary]
    left_b = out_b[boundary]
    right_w = out_w[boundary + 1]

    out_w[boundary] = torch.einsum('oc,cihw->oihw', m, left_w)
    out_b[boundary] = m @ left_b
    out_w[boundary + 1] = torch.einsum('oihw,ij->ojhw', right_w, minv)
    return out_w, out_b, m

def matrix_regularization(m, a_mat):
    eye = torch.eye(m.shape[0], dtype=m.dtype, device=m.device)
    sv = torch.linalg.svdvals(m).clamp_min(1e-8)
    return {
        'a_l2': a_mat.pow(2).mean(),
        'identity_l2': (m - eye).pow(2).mean(),
        'log_sv_l2': torch.log(sv).pow(2).mean(),
        'cond': sv.max() / sv.min(),
    }

def optimize_matrix(weights, biases, crops, args, device):
    c = weights[args.boundary].shape[0]
    a_mat = torch.zeros((c, c), dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.Adam([a_mat], lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.steps, 1), eta_min=args.lr * 0.05)
    crops = [crop.to(device) for crop in crops]

    with torch.no_grad():
        targets = [base.tail_forward(crop, weights, biases).detach() for crop in crops]
        den = torch.stack([t.pow(2).mean() for t in targets]).mean().clamp_min(1e-10)

    history = []
    for step in range(args.steps):
        opt.zero_grad()
        sw, sb, m = apply_matrix_boundary(weights, biases, a_mat, args.boundary)
        qsw = [base.fake_quant_sym_s8_ste(w, axis=0) for w in sw]
        mse = 0.0
        mean_loss = 0.0
        for crop, target in zip(crops, targets):
            pred = base.tail_forward(crop, qsw, sb)
            diff = pred - target
            mse = mse + diff.pow(2).mean() / den
            mean_loss = mean_loss + diff.mean(dim=(0, 2, 3)).pow(2).mean() / den
        mse = mse / len(crops)
        mean_loss = mean_loss / len(crops)
        grid = torch.stack([base.weight_grid_loss(w) for w in sw]).mean()
        bgrid = torch.stack([base.bias_grid_loss(b, w) for b, w in zip(sb, sw)]).mean()
        reg = matrix_regularization(m, a_mat)
        loss = (args.output_weight * mse + args.mean_weight * mean_loss +
                args.grid_weight * grid + args.bias_grid_weight * bgrid +
                args.a_reg * reg['a_l2'] + args.identity_reg * reg['identity_l2'] +
                args.cond_reg * reg['log_sv_l2'])
        loss.backward()
        torch.nn.utils.clip_grad_norm_([a_mat], args.grad_clip)
        opt.step()
        with torch.no_grad():
            a_mat.clamp_(-args.max_a, args.max_a)
        scheduler.step()

        if step in {0, args.steps // 4, args.steps // 2, args.steps - 1}:
            history.append({
                'step': step,
                'loss': float(loss.detach().cpu()),
                'tail_rel_mse': float(mse.detach().cpu()),
                'tail_mean_rel_mse': float(mean_loss.detach().cpu()),
                'grid_loss_step2': float(grid.detach().cpu()),
                'bias_grid_loss_step2': float(bgrid.detach().cpu()),
                'a_absmax': float(a_mat.detach().abs().max().cpu()),
                'm_cond': float(reg['cond'].detach().cpu()),
                'm_identity_l2': float(reg['identity_l2'].detach().cpu()),
            })
    return a_mat.detach().cpu(), history

def evaluate_matrix(weights, biases, crops, a_mat, args, device):
    weights = [w.to(device) for w in weights]
    biases = [b.to(device) for b in biases]
    crops = [c.to(device) for c in crops]
    a_mat = a_mat.to(device)
    with torch.no_grad():
        targets = [base.tail_forward(c, weights, biases) for c in crops]
        den = torch.stack([t.pow(2).mean() for t in targets]).mean().clamp_min(1e-10)
        base_qw = [base.qdq_sym_s8_per_channel(w, axis=0).float().to(device) for w in weights]
        base_mse = []
        base_mean = []
        for c, t in zip(crops, targets):
            d = base.tail_forward(c, base_qw, biases) - t
            base_mse.append(d.pow(2).mean() / den)
            base_mean.append(d.mean(dim=(0, 2, 3)).pow(2).mean() / den)
        sw, sb, m = apply_matrix_boundary(weights, biases, a_mat, args.boundary)
        qsw = [base.qdq_sym_s8_per_channel(w, axis=0).float().to(device) for w in sw]
        opt_mse = []
        opt_mean = []
        for c, t in zip(crops, targets):
            d = base.tail_forward(c, qsw, sb) - t
            opt_mse.append(d.pow(2).mean() / den)
            opt_mean.append(d.mean(dim=(0, 2, 3)).pow(2).mean() / den)
        reg = matrix_regularization(m, a_mat)
    return {
        'base_tail_rel_mse': float(torch.stack(base_mse).mean().cpu()),
        'base_tail_mean_rel_mse': float(torch.stack(base_mean).mean().cpu()),
        'optimized_tail_rel_mse': float(torch.stack(opt_mse).mean().cpu()),
        'optimized_tail_mean_rel_mse': float(torch.stack(opt_mean).mean().cpu()),
        'm_cond': float(reg['cond'].cpu()),
        'm_identity_l2': float(reg['identity_l2'].cpu()),
    }

def main():
    parser = argparse.ArgumentParser(description='Full invertible matrix equalization between two conv4 layers, folded into adjacent W8 weights.')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--raw-dir', type=Path, required=True)
    parser.add_argument('--output-float', type=Path, required=True)
    parser.add_argument('--output-w8sym', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--boundary', type=int, default=2, help='Insert M after TAIL_WEIGHTS[boundary], e.g. 2 means conv4.2 -> conv4.3.')
    parser.add_argument('--height', type=int, default=1080)
    parser.add_argument('--width', type=int, default=1920)
    parser.add_argument('--white-level', type=float, default=4095.0)
    parser.add_argument('--frm-count', type=int, default=50)
    parser.add_argument('--frm-start', type=int, default=0)
    parser.add_argument('--frm-end', type=int, default=50)
    parser.add_argument('--blc', type=float, default=0.0)
    parser.add_argument('--frames', type=int, nargs='+', default=[0, 30, 60, 90, 120])
    parser.add_argument('--crops-per-frame', type=int, default=8)
    parser.add_argument('--crop-size', type=int, default=96)
    parser.add_argument('--steps', type=int, default=1200)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--output-weight', type=float, default=1.0)
    parser.add_argument('--mean-weight', type=float, default=30.0)
    parser.add_argument('--grid-weight', type=float, default=0.01)
    parser.add_argument('--bias-grid-weight', type=float, default=0.005)
    parser.add_argument('--a-reg', type=float, default=0.001)
    parser.add_argument('--identity-reg', type=float, default=0.01)
    parser.add_argument('--cond-reg', type=float, default=0.1)
    parser.add_argument('--max-a', type=float, default=0.25)
    parser.add_argument('--grad-clip', type=float, default=1.0)
    parser.add_argument('--net-quant', type=int, default=0)
    parser.add_argument('--output-relu', action='store_true')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    if args.boundary < 0 or args.boundary >= len(TAIL_WEIGHTS) - 1:
        raise ValueError(f'Invalid boundary={args.boundary}')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(args.checkpoint, map_location='cpu')
    container, wrapped_key, sd = base.load_state_dict_container(ckpt)
    crops, collect_report = base.collect_conv4_crops(sd, args, device)
    weights = [sd[key].detach().float().to(device) for key in TAIL_WEIGHTS]
    biases = [sd[key].detach().float().to(device) for key in TAIL_BIASES]

    a_mat, history = optimize_matrix(weights, biases, crops, args, device)
    eval_report = evaluate_matrix(weights, biases, crops, a_mat, args, device)
    scaled_weights, scaled_biases, m = apply_matrix_boundary(
        [w.detach().cpu() for w in weights], [b.detach().cpu() for b in biases], a_mat, args.boundary)

    float_sd = {key: value.detach().clone() if torch.is_tensor(value) else copy.deepcopy(value)
                for key, value in sd.items() if 'float_weight' not in key}
    for key, value in zip(TAIL_WEIGHTS, scaled_weights):
        float_sd[key] = value.to(sd[key].dtype)
    for key, value in zip(TAIL_BIASES, scaled_biases):
        float_sd[key] = value.to(sd[key].dtype)

    args.output_float.parent.mkdir(parents=True, exist_ok=True)
    torch.save(base.build_checkpoint(container, wrapped_key, float_sd), args.output_float)
    w8_sd, quantized = base.quantize_all_weights(float_sd)
    args.output_w8sym.parent.mkdir(parents=True, exist_ok=True)
    torch.save(base.build_checkpoint(container, wrapped_key, w8_sd), args.output_w8sym)

    with torch.no_grad():
        sv = torch.linalg.svdvals(m).clamp_min(1e-8)
    report = {
        'checkpoint': str(args.checkpoint),
        'raw_dir': str(args.raw_dir),
        'output_float': str(args.output_float),
        'output_w8sym': str(args.output_w8sym),
        'device': str(device),
        'boundary': {
            'index': args.boundary,
            'left_weight': TAIL_WEIGHTS[args.boundary],
            'right_weight': TAIL_WEIGHTS[args.boundary + 1],
        },
        'collect': collect_report,
        'objective': {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        'history': history,
        'tail_eval': eval_report,
        'matrix_stats': {
            'shape': list(m.shape),
            'cond': float((sv.max() / sv.min()).cpu()),
            'sv_min': float(sv.min().cpu()),
            'sv_max': float(sv.max().cpu()),
            'a_absmax': float(a_mat.abs().max()),
            'm_absmax': float(m.abs().max()),
            'm_identity_l2': float((m - torch.eye(m.shape[0])).pow(2).mean()),
        },
        'quantized_weight_tensors': quantized,
        'note': 'M=exp(A) is folded into left conv output channels and exp(-A) into right conv input channels. This is exactly equivalent before W8 when conv4 intermediate ReLU/activation QDQ are disabled.',
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
