#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

INTEGER_RANGES = {
    TensorProto.INT8: (-128, 127),
    TensorProto.UINT8: (0, 255),
    TensorProto.INT16: (-32768, 32767),
    TensorProto.UINT16: (0, 65535),
}

def parse_args():
    parser = argparse.ArgumentParser(
        description="Expand scalar ONNX QDQ pairs into ORT-compatible arithmetic."
    )
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    return parser.parse_args()

def collect_constants(model):
    constants = {
        initializer.name: numpy_helper.to_array(initializer)
        for initializer in model.graph.initializer
    }
    for node in model.graph.node:
        if node.op_type != "Constant" or len(node.output) != 1:
            continue
        value_attr = next((attr for attr in node.attribute if attr.name == "value"), None)
        if value_attr is not None:
            constants[node.output[0]] = numpy_helper.to_array(value_attr.t)
    return constants

def scalar_constant(name, value):
    tensor = helper.make_tensor(
        name=f"{name}_value",
        data_type=TensorProto.FLOAT,
        dims=[],
        vals=[float(value)],
    )
    return helper.make_node("Constant", [], [name], name=name, value=tensor)

def expand_pair(quant, dequant, index, constants):
    if len(quant.input) != 3 or len(dequant.input) != 3:
        raise ValueError(f"QDQ pair {quant.name!r} must have scale and zero-point inputs")
    if quant.input[1:] != dequant.input[1:]:
        raise ValueError(f"QDQ pair {quant.name!r} uses different Q/DQ parameters")

    scale = constants.get(quant.input[1])
    zero_point = constants.get(quant.input[2])
    if scale is None or zero_point is None:
        raise ValueError(f"QDQ pair {quant.name!r} parameters are not constant")
    if np.asarray(scale).size != 1 or np.asarray(zero_point).size != 1:
        raise ValueError(f"QDQ pair {quant.name!r} is not per-tensor scalar quantization")

    zero_point = np.asarray(zero_point)
    onnx_dtype = helper.np_dtype_to_tensor_dtype(zero_point.dtype)
    if onnx_dtype not in INTEGER_RANGES:
        raise ValueError(f"QDQ pair {quant.name!r} has unsupported zero-point dtype")
    qmin, qmax = INTEGER_RANGES[onnx_dtype]
    zp = int(zero_point.reshape(-1)[0])

    base = f"ORTQDQ_{index:03d}"
    zp_name = f"{base}_zp"
    qmin_name = f"{base}_qmin"
    qmax_name = f"{base}_qmax"
    div_name = f"{base}_div"
    round_name = f"{base}_round"
    add_name = f"{base}_add_zp"
    clip_name = f"{base}_clip"
    sub_name = f"{base}_sub_zp"

    nodes = [
        scalar_constant(zp_name, zp),
        scalar_constant(qmin_name, qmin),
        scalar_constant(qmax_name, qmax),
        helper.make_node(
            "Div", [quant.input[0], quant.input[1]], [div_name], name=f"{base}/Div"
        ),
        helper.make_node("Round", [div_name], [round_name], name=f"{base}/Round"),
        helper.make_node(
            "Add", [round_name, zp_name], [add_name], name=f"{base}/AddZeroPoint"
        ),
        helper.make_node(
            "Clip",
            [add_name, qmin_name, qmax_name],
            [clip_name],
            name=f"{base}/Clip",
        ),
        helper.make_node(
            "Sub", [clip_name, zp_name], [sub_name], name=f"{base}/SubZeroPoint"
        ),
        helper.make_node(
            "Mul",
            [sub_name, quant.input[1]],
            [dequant.output[0]],
            name=f"{base}/MulScale",
        ),
    ]
    return nodes, onnx_dtype

def main():
    args = parse_args()
    model = onnx.load(str(args.input))
    constants = collect_constants(model)

    consumers = {}
    for node in model.graph.node:
        for input_name in node.input:
            consumers.setdefault(input_name, []).append(node)

    pairs = {}
    for node in model.graph.node:
        if node.op_type != "QuantizeLinear":
            continue
        node_consumers = consumers.get(node.output[0], [])
        if len(node_consumers) != 1 or node_consumers[0].op_type != "DequantizeLinear":
            raise ValueError(
                f"QuantizeLinear {node.name!r} must feed exactly one DequantizeLinear"
            )
        pairs[node.output[0]] = node_consumers[0]

    expanded = []
    dtype_counts = {}
    pair_index = 0
    for node in model.graph.node:
        if node.op_type == "QuantizeLinear":
            replacement, dtype = expand_pair(
                node, pairs[node.output[0]], pair_index, constants
            )
            expanded.extend(replacement)
            dtype_name = TensorProto.DataType.Name(dtype)
            dtype_counts[dtype_name] = dtype_counts.get(dtype_name, 0) + 1
            pair_index += 1
            continue
        if node.op_type == "DequantizeLinear" and node.input[0] in pairs:
            continue
        expanded.append(node)

    if pair_index == 0:
        raise ValueError("No QDQ pairs found")

    del model.graph.node[:]
    model.graph.node.extend(expanded)
    model.producer_name = f"{model.producer_name}; expand_qdq_for_ort"
    onnx.checker.check_model(model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(args.output))

    print(f"Expanded QDQ pairs: {pair_index} {dtype_counts}")
    print(f"Output nodes: {len(model.graph.node)}")
    print(f"Saved: {args.output}")

if __name__ == "__main__":
    main()
