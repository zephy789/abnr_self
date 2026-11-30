import argparse
import copy
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch

def symmetric_qdq(tensor: torch.Tensor, clip_max: torch.Tensor, axis: Optional[int]) -> torch.Tensor:
    qmax = 127.0
    scale = clip_max / qmax
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))

    if axis is None:
        view_shape = [1] * tensor.ndim
        scale_view = scale.reshape(view_shape)
    else:
        view_shape = [1] * tensor.ndim
        view_shape[axis] = tensor.shape[axis]
        scale_view = scale.reshape(view_shape)

    quant = torch.round(tensor / scale_view).clamp(-127, 127)
    return quant * scale_view

def mse_search_qdq(tensor: torch.Tensor, axis: Optional[int], num_steps: int = 80) -> torch.Tensor:
    work = tensor.detach().to(torch.float32)

    if axis is None:
        flat = work.reshape(1, -1)
    else:
        moved = torch.moveaxis(work, axis, 0)
        flat = moved.reshape(moved.shape[0], -1)

    abs_max = flat.abs().amax(dim=1)
    best_clip = abs_max.clone()
    best_err = torch.full_like(abs_max, float("inf"))

    shrink_factors = torch.linspace(1.0, 0.1, steps=num_steps, dtype=work.dtype, device=work.device)
    for factor in shrink_factors:
        clip = torch.clamp(abs_max * factor, min=1e-8)
        if axis is None:
            qdq = symmetric_qdq(work, clip, axis=None)
            err = torch.mean((qdq - work) ** 2).reshape(1)
        else:
            qdq = symmetric_qdq(work, clip, axis=axis)
            err = torch.mean((torch.moveaxis(qdq - work, axis, 0).reshape(flat.shape)) ** 2, dim=1)

        update = err < best_err
        best_err = torch.where(update, err, best_err)
        best_clip = torch.where(update, clip, best_clip)

    return symmetric_qdq(work, best_clip, axis=axis).to(tensor.dtype)

def quantize_state_dict(state_dict: Dict[str, torch.Tensor]) -> Tuple[Dict[str, torch.Tensor], Dict[str, int]]:
    quantized = {}
    stats = {"tensor_count": 0, "per_channel_count": 0, "per_tensor_count": 0, "skipped_count": 0}

    for key, value in state_dict.items():
        if not isinstance(value, torch.Tensor) or not value.is_floating_point():
            quantized[key] = value
            stats["skipped_count"] += 1
            continue

        stats["tensor_count"] += 1
        axis = 0 if value.ndim >= 2 else None
        if axis is None:
            stats["per_tensor_count"] += 1
        else:
            stats["per_channel_count"] += 1

        quantized[key] = mse_search_qdq(value, axis=axis)

    return quantized, stats

def main() -> None:
    parser = argparse.ArgumentParser(description="Apply 8-bit symmetric MSE QDQ to a PyTorch checkpoint.")
    parser.add_argument("checkpoint", type=Path, help="Input .pth path")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output .pth path. Defaults to '<stem>_w8_mse_perchannel_qdq.pth' next to the input.",
    )
    args = parser.parse_args()

    ckpt_path = args.checkpoint
    out_path = args.output or ckpt_path.with_name(f"{ckpt_path.stem}_w8_mse_perchannel_qdq.pth")

    checkpoint = torch.load(ckpt_path, map_location="cpu")
    wrapped_key = None
    if isinstance(checkpoint, dict):
        if "params" in checkpoint and isinstance(checkpoint["params"], dict):
            wrapped_key = "params"
            state_dict = checkpoint["params"]
        elif "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
            wrapped_key = "state_dict"
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint
    else:
        raise TypeError(f"Unsupported checkpoint type: {type(checkpoint)!r}")

    quantized_state_dict, stats = quantize_state_dict(state_dict)

    if wrapped_key is None:
        output_checkpoint = quantized_state_dict
    else:
        output_checkpoint = copy.deepcopy(checkpoint)
        output_checkpoint[wrapped_key] = quantized_state_dict

    torch.save(output_checkpoint, out_path)

    print(f"Saved: {out_path}")
    print(
        "Stats:",
        f"quantized={stats['tensor_count']}",
        f"per_channel={stats['per_channel_count']}",
        f"per_tensor={stats['per_tensor_count']}",
        f"skipped={stats['skipped_count']}",
    )

if __name__ == "__main__":
    main()
