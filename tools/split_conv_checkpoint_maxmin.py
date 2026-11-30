import argparse
import copy
import math
from pathlib import Path
from typing import Dict, Iterable, Tuple

import torch

SPLIT_CANDIDATE_KEYS = (
    "inc_c.conv_a.weight",
    "dconv0_c.conv_a.weight",
    "dconv1_c.conv_a.weight",
    "conv2.0.conv_a.weight",
    "conv2.1.conv_a.weight",
    "conv2.2.conv_a.weight",
    "conv2.3.conv_a.weight",
    "conv2.4.conv_a.weight",
    "conv3.0.conv_a.weight",
    "conv3.1.conv_a.weight",
    "conv3.2.conv_a.weight",
    "conv3.3.conv_a.weight",
    "conv3.4.conv_a.weight",
    "conv4.0.conv_a.weight",
    "conv4.1.conv_a.weight",
    "conv4.2.conv_a.weight",
    "conv4.3.conv_a.weight",
)

SPLIT_ARCH_KEYS = {
    "dconv1_c.conv_a.weight",
    "conv3.2.conv_a.weight",
    "conv3.3.conv_a.weight",
    "conv4.0.conv_a.weight",
    "conv4.3.conv_a.weight",
}

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split quantization-sensitive conv weights into base + residual branches and apply per-channel MaxMin S8 QDQ."
    )
    parser.add_argument("checkpoint", type=Path, help="Input checkpoint path.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output checkpoint path. Defaults to '<stem>_splitconv_w8_maxmin_qdq.pth'.",
    )
    parser.add_argument(
        "--rel-mae-thresh",
        type=float,
        default=0.016,
        help="Split layers whose per-channel MaxMin S8 quantization relative MAE exceeds this threshold.",
    )
    parser.add_argument(
        "--split-percentile",
        type=float,
        default=0.999,
        help="Absolute-value percentile used to clip the base branch before forming the residual branch.",
    )
    parser.add_argument(
        "--quantize-bias",
        action="store_true",
        help="Also apply MaxMin S8 QDQ to bias tensors. Disabled by default.",
    )
    return parser.parse_args()

def load_state_dict_container(checkpoint):
    if isinstance(checkpoint, dict) and "params" in checkpoint and isinstance(checkpoint["params"], dict):
        return checkpoint, "params", checkpoint["params"]
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
        return checkpoint, "state_dict", checkpoint["state_dict"]
    if isinstance(checkpoint, dict):
        return checkpoint, None, checkpoint
    raise TypeError(f"Unsupported checkpoint type: {type(checkpoint)!r}")

def qdq_minmax_s8_per_tensor(tensor: torch.Tensor) -> torch.Tensor:
    work = tensor.detach().to(torch.float32)
    x_min = work.min()
    x_max = work.max()
    if float((x_max - x_min).item()) == 0.0:
        return work.to(tensor.dtype)

    qmin, qmax = -128.0, 127.0
    scale = (x_max - x_min) / (qmax - qmin)
    zero_point = torch.round(qmin - x_min / scale)
    zero_point = torch.clamp(zero_point, qmin, qmax)
    quant = torch.round(work / scale + zero_point)
    quant = torch.clamp(quant, qmin, qmax)
    dequant = (quant - zero_point) * scale
    return dequant.to(tensor.dtype)

def qdq_minmax_s8_per_channel(tensor: torch.Tensor, axis: int = 0) -> torch.Tensor:
    work = tensor.detach().to(torch.float32)
    moved = torch.moveaxis(work, axis, 0)
    flat = moved.reshape(moved.shape[0], -1)
    x_min = flat.min(dim=1).values
    x_max = flat.max(dim=1).values
    qmin, qmax = -128.0, 127.0
    span = torch.clamp(x_max - x_min, min=1e-8)
    scale = span / (qmax - qmin)
    zero_point = torch.round(qmin - x_min / scale)
    zero_point = torch.clamp(zero_point, qmin, qmax)

    view_shape = [moved.shape[0]] + [1] * (moved.ndim - 1)
    scale_view = scale.reshape(view_shape)
    zp_view = zero_point.reshape(view_shape)
    quant = torch.round(moved / scale_view + zp_view)
    quant = torch.clamp(quant, qmin, qmax)
    dequant = (quant - zp_view) * scale_view
    dequant = torch.moveaxis(dequant, 0, axis)
    return dequant.to(tensor.dtype)

def quant_error_stats(weight: torch.Tensor) -> Dict[str, float]:
    dq = qdq_minmax_s8_per_channel(weight, axis=0).float()
    w = weight.detach().float()
    err = (dq - w).abs()
    mse = float(((dq - w) ** 2).mean().item())
    mae = float(err.mean().item())
    abs_mean = float(w.abs().mean().item())
    rel_mae = mae / (abs_mean + 1e-12)
    snr = 10.0 * math.log10(float((w * w).mean().item()) / mse) if mse > 0 else float('inf')
    return {
        'rel_mae': rel_mae,
        'mae': mae,
        'mse': mse,
        'snr_db': snr,
        'max_abs_err': float(err.max().item()),
        'abs_mean': abs_mean,
    }

def split_weight_per_channel(weight: torch.Tensor, percentile: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    work = weight.detach().to(torch.float32)
    flat_abs = work.abs().reshape(work.shape[0], -1)
    clip_vals = torch.quantile(flat_abs, percentile, dim=1)
    clip_view = clip_vals.reshape([work.shape[0]] + [1] * (work.ndim - 1))
    base = torch.clamp(work, min=-clip_view, max=clip_view)
    residual = work - base
    return base.to(weight.dtype), residual.to(weight.dtype), clip_vals

def should_quantize_key(key: str, quantize_bias: bool) -> bool:
    if key.endswith('.weight'):
        return True
    if quantize_bias and key.endswith('.bias'):
        return True
    return False

def convert_state_dict(
    state_dict: Dict[str, torch.Tensor],
    rel_mae_thresh: float,
    split_percentile: float,
    quantize_bias: bool,
) -> Tuple[Dict[str, torch.Tensor], Iterable[str], Dict[str, Dict[str, float]]]:
    new_sd: Dict[str, torch.Tensor] = {}
    report: Dict[str, Dict[str, float]] = {}

    filtered_items = [(k, v) for k, v in state_dict.items() if 'float_weight' not in k]

    split_keys = set()
    for key, value in filtered_items:
        if key in SPLIT_CANDIDATE_KEYS:
            stats = quant_error_stats(value)
            report[key] = dict(stats)
            if key in SPLIT_ARCH_KEYS and stats['rel_mae'] > rel_mae_thresh:
                split_keys.add(key)

    for key, value in filtered_items:
        if not isinstance(value, torch.Tensor):
            new_sd[key] = value
            continue

        if key in SPLIT_ARCH_KEYS:
            bias_key = key[:-len('weight')] + 'bias'
            branch_b_weight_key = key.replace('.conv_a.weight', '.conv_b.weight')
            branch_b_bias_key = bias_key.replace('.conv_a.bias', '.conv_b.bias')

            if key in split_keys:
                base_w, residual_w, clip_vals = split_weight_per_channel(value, split_percentile)
            else:
                base_w = value.detach().clone()
                residual_w = torch.zeros_like(value)
                clip_vals = torch.zeros(value.shape[0], dtype=torch.float32)

            new_sd[key] = qdq_minmax_s8_per_channel(base_w, axis=0)
            new_sd[branch_b_weight_key] = qdq_minmax_s8_per_channel(residual_w, axis=0)

            report.setdefault(key, {})
            report[key]['split_clip_abs_max'] = float(clip_vals.max().item()) if clip_vals.numel() else 0.0
            report[key]['split_clip_abs_mean'] = float(clip_vals.mean().item()) if clip_vals.numel() else 0.0
            report[key]['split_enabled'] = 1.0 if key in split_keys else 0.0

            if bias_key in state_dict and bias_key not in new_sd:
                bias = state_dict[bias_key].detach().clone()
                new_sd[bias_key] = qdq_minmax_s8_per_tensor(bias) if quantize_bias else bias
                branch_b_bias = torch.zeros_like(bias)
                new_sd[branch_b_bias_key] = qdq_minmax_s8_per_tensor(branch_b_bias) if quantize_bias else branch_b_bias
            continue

        if key.endswith('.bias') and key.replace('.bias', '.weight') in SPLIT_ARCH_KEYS:
            continue

        if should_quantize_key(key, quantize_bias):
            if key.endswith('.weight') and value.ndim >= 2:
                new_sd[key] = qdq_minmax_s8_per_channel(value, axis=0)
            else:
                new_sd[key] = qdq_minmax_s8_per_tensor(value)
        else:
            new_sd[key] = value.detach().clone()

    return new_sd, sorted(split_keys), report

def main() -> None:
    args = parse_args()
    in_path = args.checkpoint
    out_path = args.output or in_path.with_name(f"{in_path.stem}_splitconv_w8_maxmin_qdq.pth")

    checkpoint = torch.load(in_path, map_location='cpu')
    container, wrapped_key, state_dict = load_state_dict_container(checkpoint)
    new_state_dict, split_keys, report = convert_state_dict(
        state_dict,
        rel_mae_thresh=args.rel_mae_thresh,
        split_percentile=args.split_percentile,
        quantize_bias=args.quantize_bias,
    )

    if wrapped_key is None:
        output_checkpoint = new_state_dict
    else:
        output_checkpoint = copy.deepcopy(container)
        output_checkpoint[wrapped_key] = new_state_dict

    torch.save(output_checkpoint, out_path)

    print(f"saved={out_path}")
    print(f"split_count={len(split_keys)}")
    print(f"split_arch_keys={sorted(SPLIT_ARCH_KEYS)}")
    for key in sorted(report.keys(), key=lambda k: (-report[k]['rel_mae'], k)):
        info = report[key]
        status = 'split' if key in split_keys else 'keep_single'
        print(
            f"{status} key={key} rel_mae={info['rel_mae']:.6f} mae={info['mae']:.9f} "
            f"mse={info['mse']:.9f} snr_db={info['snr_db']:.3f} clip_abs_max={info.get('split_clip_abs_max', 0.0):.6f}"
        )

if __name__ == '__main__':
    main()
