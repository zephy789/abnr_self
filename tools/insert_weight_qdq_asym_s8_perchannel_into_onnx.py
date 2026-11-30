import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import helper, numpy_helper

QMIN = -128.0
QMAX = 127.0

def parse_args():
    parser = argparse.ArgumentParser(description='Insert asymmetric max-min signed W8 per-channel QDQ for ONNX weights.')
    parser.add_argument('--onnx', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, default=None)
    parser.add_argument('--axis', type=int, default=0)
    return parser.parse_args()

def qdq_asym_s8_per_channel(weight: torch.Tensor, axis: int):
    work = weight.detach().to(torch.float32)
    moved = torch.moveaxis(work, axis, 0)
    flat = moved.reshape(moved.shape[0], -1)

    x_min = flat.min(dim=1).values
    x_max = flat.max(dim=1).values
    span = torch.clamp(x_max - x_min, min=1e-8)
    scales = span / (QMAX - QMIN)
    zero_points = torch.round(QMIN - x_min / scales).clamp(QMIN, QMAX).to(torch.int8)

    scale_view = scales.reshape([moved.shape[0]] + [1] * (moved.ndim - 1))
    zp_view = zero_points.to(torch.float32).reshape([moved.shape[0]] + [1] * (moved.ndim - 1))
    q = torch.round(moved / scale_view + zp_view).clamp(QMIN, QMAX)
    dq = (q - zp_view) * scale_view
    dq = torch.moveaxis(dq, 0, axis)

    return scales, zero_points, dq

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

    qdq_nodes = []
    qdq_initializers = []
    replace_map = {}
    report = {
        'input': str(args.onnx),
        'output': str(args.output),
        'qmin': int(QMIN),
        'qmax': int(QMAX),
        'axis': args.axis,
        'weights': {},
    }

    for init in list(graph.initializer):
        name = init.name
        if not name.endswith('.weight'):
            continue
        array = numpy_helper.to_array(init)
        if not np.issubdtype(array.dtype, np.floating):
            continue
        if array.ndim < 2:
            continue

        weight = torch.from_numpy(array).to(torch.float32)
        scales, zero_points, dq = qdq_asym_s8_per_channel(weight, axis=args.axis)
        err = (dq - weight).abs()

        replace_initializer(graph, name, array.astype(np.float32))

        scale_name = f'{name}_w8asym_scale'
        zp_name = f'{name}_w8asym_zero_point'
        q_name = f'{name}_w8asym_q'
        dq_name = f'{name}_w8asym_dq'

        qdq_initializers.append(numpy_helper.from_array(scales.cpu().numpy().astype(np.float32), name=scale_name))
        qdq_initializers.append(numpy_helper.from_array(zero_points.cpu().numpy().astype(np.int8), name=zp_name))
        qdq_nodes.append(
            helper.make_node(
                'QuantizeLinear',
                [name, scale_name, zp_name],
                [q_name],
                name=f'{name}_WeightQuantizeLinear',
                axis=args.axis,
            )
        )
        qdq_nodes.append(
            helper.make_node(
                'DequantizeLinear',
                [q_name, scale_name, zp_name],
                [dq_name],
                name=f'{name}_WeightDequantizeLinear',
                axis=args.axis,
            )
        )
        replace_map[name] = dq_name

        report['weights'][name] = {
            'shape': list(array.shape),
            'channels': int(scales.numel()),
            'scale_min': float(scales.min().item()),
            'scale_max': float(scales.max().item()),
            'zero_point_min': int(zero_points.min().item()),
            'zero_point_max': int(zero_points.max().item()),
            'mae': float(err.mean().item()),
            'maxae': float(err.max().item()),
        }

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
        print(f'checker_warning={exc}')

    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(args.output))
    _ = onnx.load(str(args.output))

    report_path = args.report or args.output.with_suffix('.json')
    report['inserted_qdq'] = len(replace_map)
    report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')

    print(f'saved={args.output}')
    print(f'report={report_path}')
    print(f'inserted_qdq={len(replace_map)}')

if __name__ == '__main__':
    main()
