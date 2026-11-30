import argparse
import copy
import json
from pathlib import Path

import numpy as np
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

def qdq_sym_s8_per_channel(tensor, axis=0):
    work = tensor.detach().to(torch.float32)
    moved = torch.moveaxis(work, axis, 0)
    flat = moved.reshape(moved.shape[0], -1)
    absmax = torch.clamp(flat.abs().amax(dim=1), min=1e-8)
    scale = absmax / QMAX
    scale_view = scale.reshape([moved.shape[0]] + [1] * (moved.ndim - 1))
    quant = torch.round(moved / scale_view).clamp(-QMAX, QMAX)
    dequant = torch.moveaxis(quant * scale_view, 0, axis)
    return dequant.to(tensor.dtype)

def sample_bayer_pairs(ref_dir, src_dir, sample_count, frames, height, width, white_level, seed):
    rng = np.random.default_rng(seed)
    files = sorted(set(p.name for p in ref_dir.glob('*.raw')) & set(p.name for p in src_dir.glob('*.raw')))
    if not files:
        raise FileNotFoundError(f'No common raw files in {ref_dir} and {src_dir}')

    samples_per_file = [sample_count // len(files)] * len(files)
    for idx in range(sample_count % len(files)):
        samples_per_file[idx] += 1

    xs = []
    ys = []
    hh = height // 2
    ww = width // 2
    for name, n in zip(files, samples_per_file):
        ref = np.memmap(ref_dir / name, dtype=np.uint16, mode='r', shape=(frames, height, width))
        src = np.memmap(src_dir / name, dtype=np.uint16, mode='r', shape=(frames, height, width))
        fi = rng.integers(0, frames, size=n)
        yi = rng.integers(0, hh, size=n)
        xi = rng.integers(0, ww, size=n)

        def gather(raw):
            return np.stack([
                raw[fi, 2 * yi, 2 * xi],
                raw[fi, 2 * yi, 2 * xi + 1],
                raw[fi, 2 * yi + 1, 2 * xi],
                raw[fi, 2 * yi + 1, 2 * xi + 1],
            ], axis=1).astype(np.float64) / white_level

        ys.append(gather(ref))
        xs.append(gather(src))
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0), files

def fit_affine(src, ref, mode):
    if mode == 'full':
        design = np.concatenate([src, np.ones((src.shape[0], 1), dtype=src.dtype)], axis=1)
        coef, *_ = np.linalg.lstsq(design, ref, rcond=None)
        matrix = coef[:4].T
        bias = coef[4]
    elif mode == 'diag':
        matrix = np.zeros((4, 4), dtype=np.float64)
        bias = np.zeros((4,), dtype=np.float64)
        for c in range(4):
            design = np.stack([src[:, c], np.ones((src.shape[0],), dtype=src.dtype)], axis=1)
            coef, *_ = np.linalg.lstsq(design, ref[:, c], rcond=None)
            matrix[c, c] = coef[0]
            bias[c] = coef[1]
    elif mode == 'bias':
        matrix = np.eye(4, dtype=np.float64)
        bias = (ref - src).mean(axis=0)
    else:
        raise ValueError(f'Unsupported mode: {mode}')
    pred = src @ matrix.T + bias.reshape(1, 4)
    err_before = src - ref
    err_after = pred - ref
    return matrix, bias, {
        'mode': mode,
        'sample_count': int(src.shape[0]),
        'mean_error_before_dn': ((src - ref).mean(axis=0) * 4095.0).tolist(),
        'mae_before_dn': (np.abs(err_before).mean(axis=0) * 4095.0).tolist(),
        'mean_error_after_dn': (err_after.mean(axis=0) * 4095.0).tolist(),
        'mae_after_dn': (np.abs(err_after).mean(axis=0) * 4095.0).tolist(),
        'matrix': matrix.tolist(),
        'bias_norm': bias.tolist(),
        'bias_dn': (bias * 4095.0).tolist(),
    }

def fold_affine_into_outc(sd, matrix, bias):
    w_key = 'outc.conv.weight'
    b_key = 'outc.conv.bias'
    weight = sd[w_key].detach().float()
    old_bias = sd[b_key].detach().float() if b_key in sd else torch.zeros(4, dtype=weight.dtype)
    mat = torch.as_tensor(matrix, dtype=weight.dtype)
    vec = torch.as_tensor(bias, dtype=weight.dtype)
    new_weight = torch.einsum('oj,jchw->ochw', mat, weight)
    new_bias = torch.einsum('oj,j->o', mat, old_bias) + vec
    sd[w_key] = new_weight.to(sd[w_key].dtype)
    sd[b_key] = new_bias.to(sd[b_key].dtype)

def apply_cle_once(weights, biases, eps=1e-8):
    for idx in range(len(weights) - 1):
        w1 = weights[idx]
        b1 = biases[idx]
        w2 = weights[idx + 1]
        left = w1.abs().reshape(w1.shape[0], -1).amax(dim=1)
        right = w2.abs().permute(1, 0, 2, 3).reshape(w2.shape[1], -1).amax(dim=1)
        scale = torch.sqrt((right + eps) / (left + eps)).clamp(1e-3, 1e3)
        weights[idx] = w1 * scale.view(-1, 1, 1, 1)
        biases[idx] = b1 * scale
        weights[idx + 1] = w2 / scale.view(1, -1, 1, 1)
    return weights, biases

def apply_tail_cle(sd, num_iters):
    weights = [sd[w].detach().float().clone() for w, _ in TAIL_LAYERS]
    biases = [sd[b].detach().float().clone() for _, b in TAIL_LAYERS]
    for _ in range(num_iters):
        weights, biases = apply_cle_once(weights, biases)
    for (w_key, b_key), weight, bias in zip(TAIL_LAYERS, weights, biases):
        sd[w_key] = weight.to(sd[w_key].dtype)
        sd[b_key] = bias.to(sd[b_key].dtype)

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
    ckpt = copy.deepcopy(base_ckpt)
    if wrapped_key is None:
        return sd
    ckpt[wrapped_key] = sd
    if isinstance(ckpt, dict) and 'params_ema' in ckpt and isinstance(ckpt['params_ema'], dict):
        ckpt['params_ema'] = copy.deepcopy(sd)
    return ckpt

def main():
    parser = argparse.ArgumentParser(description='Fold RGGB affine color calibration into outc, rebalance conv4/outc, then W8 symmetric QDQ.')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--ref-raw-dir', type=Path, required=True)
    parser.add_argument('--src-raw-dir', type=Path, required=True)
    parser.add_argument('--output-float', type=Path, required=True)
    parser.add_argument('--output-w8sym', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--mode', choices=['bias', 'diag', 'full'], default='diag')
    parser.add_argument('--sample-count', type=int, default=2000000)
    parser.add_argument('--frames', type=int, default=50)
    parser.add_argument('--height', type=int, default=1080)
    parser.add_argument('--width', type=int, default=1920)
    parser.add_argument('--white-level', type=float, default=4095.0)
    parser.add_argument('--cle-iters', type=int, default=20)
    parser.add_argument('--seed', type=int, default=123)
    args = parser.parse_args()

    src, ref, files = sample_bayer_pairs(
        args.ref_raw_dir, args.src_raw_dir, args.sample_count,
        args.frames, args.height, args.width, args.white_level, args.seed)
    matrix, bias, fit_report = fit_affine(src, ref, args.mode)

    ckpt = torch.load(args.checkpoint, map_location='cpu')
    container, wrapped_key, sd = load_state_dict_container(ckpt)
    float_sd = {key: value.detach().clone() if torch.is_tensor(value) else copy.deepcopy(value)
                for key, value in sd.items()}
    fold_affine_into_outc(float_sd, matrix, bias)
    apply_tail_cle(float_sd, args.cle_iters)

    args.output_float.parent.mkdir(parents=True, exist_ok=True)
    torch.save(build_checkpoint(container, wrapped_key, float_sd), args.output_float)

    w8_sd, quantized = quantize_all_weights(float_sd)
    args.output_w8sym.parent.mkdir(parents=True, exist_ok=True)
    torch.save(build_checkpoint(container, wrapped_key, w8_sd), args.output_w8sym)

    report = {
        'checkpoint': str(args.checkpoint),
        'ref_raw_dir': str(args.ref_raw_dir),
        'src_raw_dir': str(args.src_raw_dir),
        'common_files': files,
        'output_float': str(args.output_float),
        'output_w8sym': str(args.output_w8sym),
        'fit': fit_report,
        'cle_iters': args.cle_iters,
        'quantized_weight_tensors': quantized,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
