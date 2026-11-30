import argparse
import copy
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper

def parse_args():
    parser = argparse.ArgumentParser(description="Insert QDQ nodes for ONNX parameter initializers.")
    parser.add_argument("--onnx", type=Path, required=True, help="Input ONNX path.")
    parser.add_argument("--orig-pth", type=Path, required=True, help="Original checkpoint path.")
    parser.add_argument("--target-pth", type=Path, required=True, help="Target checkpoint path that QDQ should reproduce.")
    parser.add_argument("--output", type=Path, required=True, help="Output ONNX path.")
    return parser.parse_args()

def load_state_dict(path: Path):
    ckpt = torch.load(path, map_location="cpu")
    if isinstance(ckpt, dict) and "params" in ckpt and isinstance(ckpt["params"], dict):
        return ckpt["params"]
    if isinstance(ckpt, dict) and "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
        return ckpt["state_dict"]
    if isinstance(ckpt, dict):
        return ckpt
    raise TypeError(f"Unsupported checkpoint type: {type(ckpt)!r}")

def qdq_asym_per_tensor_to_target(orig: torch.Tensor, target: torch.Tensor, steps: int = 80):
    qmin, qmax = 0.0, 255.0
    orig = orig.detach().to(torch.float32)
    target = target.detach().to(torch.float32)
    orig_min = orig.min()
    orig_max = orig.max()
    best = None
    best_err = float("inf")

    for factor in torch.linspace(1.0, 0.1, steps=steps):
        lo = orig_min * factor
        hi = orig_max * factor
        span = torch.clamp(hi - lo, min=1e-8)
        scale = span / (qmax - qmin)
        zp = torch.round(qmin - lo / scale).clamp(qmin, qmax)
        dq = (torch.round(orig / scale + zp).clamp(qmin, qmax) - zp) * scale
        err = torch.mean((dq - target) ** 2).item()
        if err < best_err:
            best_err = err
            best = (scale.item(), int(zp.item()), dq)

    return best[0], best[1], best[2]

def qdq_asym_per_channel_to_target(orig: torch.Tensor, target: torch.Tensor, axis: int = 0, steps: int = 80):
    qmin, qmax = 0.0, 255.0
    orig = orig.detach().to(torch.float32)
    target = target.detach().to(torch.float32)
    moved_orig = torch.moveaxis(orig, axis, 0)
    moved_target = torch.moveaxis(target, axis, 0)
    flat_orig = moved_orig.reshape(moved_orig.shape[0], -1)
    flat_target = moved_target.reshape(moved_target.shape[0], -1)

    orig_min = flat_orig.min(dim=1).values
    orig_max = flat_orig.max(dim=1).values
    best_lo = orig_min.clone()
    best_hi = orig_max.clone()
    best_err = torch.full_like(orig_min, float("inf"))

    for factor in torch.linspace(1.0, 0.1, steps=steps):
        lo = orig_min * factor
        hi = orig_max * factor
        span = torch.clamp(hi - lo, min=1e-8)
        scale = (span / (qmax - qmin)).reshape([moved_orig.shape[0]] + [1] * (moved_orig.ndim - 1))
        zp = torch.round(qmin - lo / (span / (qmax - qmin))).clamp(qmin, qmax)
        zp_view = zp.reshape([moved_orig.shape[0]] + [1] * (moved_orig.ndim - 1))
        dq = (torch.round(moved_orig / scale + zp_view).clamp(qmin, qmax) - zp_view) * scale
        err = torch.mean((dq.reshape(flat_orig.shape) - flat_target) ** 2, dim=1)
        mask = err < best_err
        best_err = torch.where(mask, err, best_err)
        best_lo = torch.where(mask, lo, best_lo)
        best_hi = torch.where(mask, hi, best_hi)

    span = torch.clamp(best_hi - best_lo, min=1e-8)
    scales = span / (qmax - qmin)
    zps = torch.round(qmin - best_lo / scales).clamp(qmin, qmax).to(torch.uint8)

    scale_view = scales.reshape([moved_orig.shape[0]] + [1] * (moved_orig.ndim - 1))
    zp_view = zps.to(torch.float32).reshape([moved_orig.shape[0]] + [1] * (moved_orig.ndim - 1))
    dq = (torch.round(moved_orig / scale_view + zp_view).clamp(qmin, qmax) - zp_view) * scale_view
    dq = torch.moveaxis(dq, 0, axis)
    return scales, zps, dq

def replace_initializer(graph, name: str, array: np.ndarray):
    for idx, init in enumerate(graph.initializer):
        if init.name == name:
            graph.initializer.remove(init)
            break
    graph.initializer.append(numpy_helper.from_array(array, name=name))

def main():
    args = parse_args()

    model = onnx.load(str(args.onnx))
    graph = model.graph
    orig_sd = load_state_dict(args.orig_pth)
    target_sd = load_state_dict(args.target_pth)

    init_names = {init.name for init in graph.initializer}
    qdq_nodes = []
    qdq_initializers = []
    replace_map = {}
    stats = []

    for init in list(graph.initializer):
        name = init.name
        if not (name.endswith(".weight") or name.endswith(".bias")):
            continue
        if name not in orig_sd or name not in target_sd:
            continue

        orig = orig_sd[name]
        target = target_sd[name]
        if not isinstance(orig, torch.Tensor) or not orig.is_floating_point():
            continue

        if name.endswith(".weight"):
            scales, zps, dq = qdq_asym_per_channel_to_target(orig, target, axis=0)
            scale_arr = scales.cpu().numpy().astype(np.float32)
            zp_arr = zps.cpu().numpy().astype(np.uint8)
            axis = 0
        else:
            scale, zp, dq = qdq_asym_per_tensor_to_target(orig, target)
            scale_arr = np.array(scale, dtype=np.float32)
            zp_arr = np.array(zp, dtype=np.uint8)
            axis = None

        mse = torch.mean((dq - target.float()) ** 2).item()
        mae = torch.mean(torch.abs(dq - target.float())).item()
        stats.append((name, mse, mae))

        replace_initializer(graph, name, orig.detach().cpu().numpy().astype(np.float32))

        scale_name = f"{name}_param_qdq_scale"
        zp_name = f"{name}_param_qdq_zero_point"
        q_name = f"{name}_param_q"
        dq_name = f"{name}_param_dq"

        qdq_initializers.append(numpy_helper.from_array(scale_arr, name=scale_name))
        qdq_initializers.append(numpy_helper.from_array(zp_arr, name=zp_name))

        q_inputs = [name, scale_name, zp_name]
        dq_inputs = [q_name, scale_name, zp_name]
        if axis is None:
            q_node = helper.make_node("QuantizeLinear", q_inputs, [q_name], name=f"{name}_ParamQuantizeLinear")
            dq_node = helper.make_node("DequantizeLinear", dq_inputs, [dq_name], name=f"{name}_ParamDequantizeLinear")
        else:
            q_node = helper.make_node("QuantizeLinear", q_inputs, [q_name], name=f"{name}_ParamQuantizeLinear", axis=axis)
            dq_node = helper.make_node("DequantizeLinear", dq_inputs, [dq_name], name=f"{name}_ParamDequantizeLinear", axis=axis)
        qdq_nodes.extend([q_node, dq_node])
        replace_map[name] = dq_name

    for node in graph.node:
        for idx, inp in enumerate(node.input):
            if inp in replace_map:
                node.input[idx] = replace_map[inp]

    # Prepend parameter QDQ nodes so the graph remains topologically ordered.
    original_nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(qdq_nodes + original_nodes)
    graph.initializer.extend(qdq_initializers)

    try:
        onnx.checker.check_model(model)
    except Exception as exc:
        print(f"checker_warning={exc}")
    onnx.save(model, str(args.output))
    _ = onnx.load(str(args.output))

    print(f"saved={args.output}")
    print(f"inserted_qdq={len(replace_map)}")
    for name, mse, mae in stats[:10]:
        print(f"{name} mse={mse:.10f} mae={mae:.10f}")
    if len(stats) > 10:
        print(f"... total_stats={len(stats)}")

if __name__ == "__main__":
    main()
