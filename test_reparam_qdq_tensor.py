"""Run one tensor through a reparameterized checkpoint and qdq_inf simulation."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from archs.tbnr_arch import TBNRV0d4_qdq_inf
from archs.tbnr_reparam_exact_arch import TBNRV0d4ReparamExact

def load_params(path):
    checkpoint = torch.load(path, map_location="cpu")
    return checkpoint.get("params", checkpoint)

def clean_params(params):
    return {key: value for key, value in params.items() if not key.endswith(".float_weight")}

def stats(reference, actual):
    error = actual.float() - reference.float()
    ref = reference.float()
    mse = error.square().mean()
    signal = ref.square().mean()
    return {
        "shape": list(actual.shape),
        "min": float(actual.min()),
        "max": float(actual.max()),
        "mean": float(actual.float().mean()),
        "mae_vs_reference": float(error.abs().mean()),
        "rmse_vs_reference": float(mse.sqrt()),
        "max_abs_vs_reference": float(error.abs().max()),
        "psnr_vs_reference_db": float(10 * torch.log10(signal / mse)) if mse > 0 else None,
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pth", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    params = load_params(args.pth)
    deploy_params = clean_params(params)

    reference = TBNRV0d4ReparamExact(addback_ratio=0, quant=0).eval()
    quantized = TBNRV0d4_qdq_inf(addback_ratio=0, quant=1, bits=16, clip_val=1).eval()
    ref_result = reference.load_state_dict(deploy_params, strict=False)
    qdq_result = quantized.load_state_dict(deploy_params, strict=False)
    if ref_result.missing_keys or ref_result.unexpected_keys:
        raise RuntimeError(f"reference load mismatch: {ref_result}")
    unused_reparam_keys = {"up0.up.weight", "up0.up.bias", "up1.up.weight", "up1.up.bias"}
    unexpected_qdq = set(qdq_result.unexpected_keys) - unused_reparam_keys
    if qdq_result.missing_keys or unexpected_qdq:
        raise RuntimeError(f"qdq load mismatch: {qdq_result}")

    # A sensor-like normalized tensor and an initially empty recurrent state.
    image = torch.rand(1, 4, args.height, args.width)
    hidden = torch.zeros(1, 32, args.height // 2, args.width // 2)
    with torch.inference_mode():
        ref_out, ref_hidden = reference(image, hidden)
        qdq_out, qdq_hidden = quantized(image, hidden)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.output_dir / "input.npy", image.numpy())
    np.save(args.output_dir / "output_reference.npy", ref_out.numpy())
    np.save(args.output_dir / "output_qdq_inf.npy", qdq_out.numpy())
    np.save(args.output_dir / "hidden_reference.npy", ref_hidden.numpy())
    np.save(args.output_dir / "hidden_qdq_inf.npy", qdq_hidden.numpy())

    report = {
        "checkpoint": str(args.pth.resolve()),
        "seed": args.seed,
        "weight_source": "checkpoint params/*.weight (float_weight helpers excluded)",
        "quantized_network": "TBNRV0d4_qdq_inf",
        "input": {"shape": list(image.shape), "min": float(image.min()), "max": float(image.max())},
        "output_qdq": stats(ref_out, qdq_out),
        "hidden_qdq": stats(ref_hidden, qdq_hidden),
    }
    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"saved={args.output_dir.resolve()}")

if __name__ == "__main__":
    main()
