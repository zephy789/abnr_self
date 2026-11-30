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
    work = tensor.detach().to(torch.float32)
    moved = torch.moveaxis(work, axis, 0)
    flat = moved.reshape(moved.shape[0], -1)
    absmax = torch.clamp(flat.abs().amax(dim=1), min=1e-8)
    scale = absmax / QMAX
    scale_view = scale.reshape([moved.shape[0]] + [1] * (moved.ndim - 1))
    quant = torch.round(moved / scale_view).clamp(-QMAX, QMAX)
    dequant = torch.moveaxis(quant * scale_view, 0, axis)
    return dequant.to(tensor.dtype)

def quantize_weights_sym_w8(sd):
    out = {}
    quantized = []
    for key, value in sd.items():
        if torch.is_tensor(value) and key.endswith('.weight') and value.ndim >= 2:
            out[key] = qdq_sym_s8_per_channel(value, axis=0)
            quantized.append(key)
        else:
            out[key] = value.detach().clone() if torch.is_tensor(value) else copy.deepcopy(value)
    return out, quantized

def kernel_sum(weight):
    return weight.detach().float().sum(dim=(2, 3))

def response_matrix(float_sd, w8_sd):
    kf = [kernel_sum(float_sd[key]) for key in TAIL_WEIGHTS]
    kq = [kernel_sum(w8_sd[key]) for key in TAIL_WEIGHTS]
    sizes = [32, 32, 32, 16]
    cols = []
    for idx in range(sum(sizes)):
        shifts = []
        start = 0
        for size in sizes:
            shift = torch.zeros(size, dtype=torch.float64)
            if start <= idx < start + size:
                shift[idx - start] = 1.0
            shifts.append(shift)
            start += size
        c0, c1, c2, c3 = shifts
        d0 = c0
        d1 = kq[1].double() @ d0 + c1 - kf[1].double() @ c0
        d2 = kq[2].double() @ d1 + c2 - kf[2].double() @ c1
        d3 = kq[3].double() @ d2 + c3 - kf[3].double() @ c2
        d4 = kq[4].double() @ d3 - kf[4].double() @ c3
        cols.append(d4)
    return torch.stack(cols, dim=1)

def split_shift(vec):
    return [
        vec[0:32],
        vec[32:64],
        vec[64:96],
        vec[96:112],
    ]

def solve_shift(float_sd, w8_sd, mean_error_dn, white_level, reg_lambda):
    matrix = response_matrix(float_sd, w8_sd)
    error = torch.as_tensor(mean_error_dn, dtype=torch.float64) / float(white_level)
    eye = torch.eye(matrix.shape[1], dtype=torch.float64)
    shift = torch.linalg.solve(matrix.T @ matrix + reg_lambda * eye, -matrix.T @ error)
    residual = matrix @ shift + error
    return split_shift(shift), {
        'reg_lambda': reg_lambda,
        'mean_error_before_dn': mean_error_dn,
        'predicted_mean_error_after_dn': (residual * white_level).tolist(),
        'shift_absmax_norm': float(shift.abs().max()),
        'shift_rms_norm': float(torch.sqrt((shift * shift).mean())),
        'response_rank': int(torch.linalg.matrix_rank(matrix)),
    }

def apply_bias_shift(sd, shifts):
    out = {key: value.detach().clone() if torch.is_tensor(value) else copy.deepcopy(value)
           for key, value in sd.items()}
    kf = [kernel_sum(sd[key]).to(torch.float64) for key in TAIL_WEIGHTS]
    c0, c1, c2, c3 = [c.to(torch.float64) for c in shifts]
    deltas = [
        c0,
        c1 - kf[1] @ c0,
        c2 - kf[2] @ c1,
        c3 - kf[3] @ c2,
        -kf[4] @ c3,
    ]
    for key, delta in zip(TAIL_BIASES, deltas):
        out[key] = (out[key].detach().float() + delta.to(out[key].device, dtype=torch.float32)).to(out[key].dtype)
    return out, {key: delta.tolist() for key, delta in zip(TAIL_BIASES, deltas)}

def build_checkpoint(base_ckpt, wrapped_key, sd):
    out_ckpt = copy.deepcopy(base_ckpt)
    if wrapped_key is None:
        return sd
    out_ckpt[wrapped_key] = sd
    if isinstance(out_ckpt, dict) and 'params_ema' in out_ckpt and isinstance(out_ckpt['params_ema'], dict):
        out_ckpt['params_ema'] = copy.deepcopy(sd)
    return out_ckpt

def main():
    parser = argparse.ArgumentParser(description='Apply equivalent tail bias-shift migration to reduce W8 color mean error.')
    parser.add_argument('--float-checkpoint', type=Path, required=True)
    parser.add_argument('--output-float', type=Path, required=True)
    parser.add_argument('--output-w8sym', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--mean-error-dn', type=float, nargs=4, required=True,
                        help='Current W8 output mean error in RGGB order, in DN.')
    parser.add_argument('--white-level', type=float, default=4095.0)
    parser.add_argument('--reg-lambda', type=float, default=1e-5)
    args = parser.parse_args()

    ckpt = torch.load(args.float_checkpoint, map_location='cpu')
    container, wrapped_key, float_sd = load_state_dict_container(ckpt)
    base_w8_sd, quantized = quantize_weights_sym_w8(float_sd)
    shifts, solve_report = solve_shift(
        float_sd, base_w8_sd, args.mean_error_dn, args.white_level, args.reg_lambda)
    shifted_float_sd, bias_deltas = apply_bias_shift(float_sd, shifts)
    shifted_w8_sd, quantized = quantize_weights_sym_w8(shifted_float_sd)

    args.output_float.parent.mkdir(parents=True, exist_ok=True)
    torch.save(build_checkpoint(container, wrapped_key, shifted_float_sd), args.output_float)
    args.output_w8sym.parent.mkdir(parents=True, exist_ok=True)
    torch.save(build_checkpoint(container, wrapped_key, shifted_w8_sd), args.output_w8sym)

    report = {
        'float_checkpoint': str(args.float_checkpoint),
        'output_float': str(args.output_float),
        'output_w8sym': str(args.output_w8sym),
        'solve': solve_report,
        'bias_deltas': bias_deltas,
        'quantized_weight_tensors': quantized,
        'note': 'Bias shifts are affine-equivalent for the conv4/outc linear chain when intermediate ReLU is ignored.',
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
