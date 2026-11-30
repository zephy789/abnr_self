import argparse
import copy
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import helper, numpy_helper

def parse_args():
    parser = argparse.ArgumentParser(description="Insert signed parameter QDQ nodes for ONNX initializers.")
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--orig-pth", type=Path, required=True)
    parser.add_argument("--target-pth", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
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

def qdq_sym_per_tensor_to_target(orig: torch.Tensor, target: torch.Tensor, steps: int = 80):
    qmax = 127.0
    orig = orig.detach().to(torch.float32)
    target = target.detach().to(torch.float32)
    abs_max = orig.abs().max()
    best_scale = None
    best_dq = None
    best_err = float("inf")

    for factor in torch.linspace(1.0, 0.1, steps=steps):
        clip = torch.clamp(abs_max * factor, min=1e-8)
        scale = clip / qmax
        dq = torch.round(orig / scale).clamp(-127, 127) * scale
        err = torch.mean((dq - target) ** 2).item()
        if err < best_err:
            best_err = err
            best_scale = float(scale.item())
            best_dq = dq
    return best_scale, 0, best_dq

def qdq_sym_per_channel_to_target(orig: torch.Tensor, target: torch.Tensor, axis: int = 0, steps: int = 80):
    qmax = 127.0
    orig = orig.detach().to(torch.float32)
    target = target.detach().to(torch.float32)
    moved_orig = torch.moveaxis(orig, axis, 0)
    moved_target = torch.moveaxis(target, axis, 0)
    flat_orig = moved_orig.reshape(moved_orig.shape[0], -1)
    flat_target = moved_target.reshape(moved_target.shape[0], -1)
    abs_max = flat_orig.abs().amax(dim=1)
    best_clip = abs_max.clone()
    best_err = torch.full_like(abs_max, float("inf"))

    for factor in torch.linspace(1.0, 0.1, steps=steps):
        clip = torch.clamp(abs_max * factor, min=1e-8)
        scale = clip.reshape([moved_orig.shape[0]] + [1] * (moved_orig.ndim - 1)) / qmax
        dq = torch.round(moved_orig / scale).clamp(-127, 127) * scale
        err = torch.mean((dq.reshape(flat_orig.shape) - flat_target) ** 2, dim=1)
        mask = err < best_err
        best_err = torch.where(mask, err, best_err)
        best_clip = torch.where(mask, clip, best_clip)

    scales = best_clip / qmax
    scale_view = scales.reshape([moved_orig.shape[0]] + [1] * (moved_orig.ndim - 1))
    dq = torch.round(moved_orig / scale_view).clamp(-127, 127) * scale_view
    dq = torch.moveaxis(dq, 0, axis)
    zps = torch.zeros_like(scales, dtype=torch.int8)
    return scales, zps, dq

def replace_initializer(graph, name: str, array: np.ndarray):
    for init in list(graph.initializer):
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
            scales, zps, dq = qdq_sym_per_channel_to_target(orig, target, axis=0)
            scale_arr = scales.cpu().numpy().astype(np.float32)
            zp_arr = zps.cpu().numpy().astype(np.int8)
            axis = 0
        else:
            scale, zp, dq = qdq_sym_per_tensor_to_target(orig, target)
            scale_arr = np.array(scale, dtype=np.float32)
            zp_arr = np.array(zp, dtype=np.int8)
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
