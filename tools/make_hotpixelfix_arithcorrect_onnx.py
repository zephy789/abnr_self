import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

def remove_nodes(graph, names):
    keep = [node for node in graph.node if node.name not in names]
    del graph.node[:]
    graph.node.extend(keep)

def remove_initializers(graph, names):
    keep = [init for init in graph.initializer if init.name not in names]
    del graph.initializer[:]
    graph.initializer.extend(keep)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--gain", default=3.0, type=float)
    args = parser.parse_args()

    model = onnx.load(str(args.input))
    graph = model.graph

    nodes = {node.name: node for node in graph.node}
    required = {
        "/hot_pixel_fix/Concat",
        "/hot_pixel_fix/correct/Conv",
        "/hot_pixel_fix/out_act/Relu",
        "/inc_c/conv_a/Conv",
    }
    missing = sorted(required.difference(nodes))
    if missing:
        raise RuntimeError(f"Missing expected nodes: {missing}")

    correct_input = nodes["/hot_pixel_fix/correct/Conv"].input[0]
    correct_output = nodes["/hot_pixel_fix/correct/Conv"].output[0]
    if correct_input != "/hot_pixel_fix/Concat_output_0":
        raise RuntimeError(f"Unexpected correct input: {correct_input}")

    out_act_output = nodes["/hot_pixel_fix/out_act/Relu"].output[0]
    inc_node = nodes["/inc_c/conv_a/Conv"]
    replaced = False
    for idx, name in enumerate(inc_node.input):
        if name == out_act_output:
            inc_node.input[idx] = "/hot_pixel_fix/out_act_for_inc/Relu_output_0"
            replaced = True
    if not replaced:
        raise RuntimeError("Could not find hot pixel output feeding inc_c conv")

    gain_name = "hot_pixel_fix_correction_gain_const"
    graph.initializer.append(
        numpy_helper.from_array(np.array(args.gain, dtype=np.float32), name=gain_name)
    )

    mul_node = helper.make_node(
        "Mul",
        ["/hot_pixel_fix/act/Relu_output_0", gain_name],
        ["/hot_pixel_fix/correction_gain/Mul_output_0"],
        name="/hot_pixel_fix/correction_gain/Mul",
    )
    sub_node = helper.make_node(
        "Sub",
        ["/DequantizeLinear_output_0", "/hot_pixel_fix/correction_gain/Mul_output_0"],
        [correct_output],
        name="/hot_pixel_fix/correct/Sub",
    )
    inc_relu_node = helper.make_node(
        "Relu",
        [correct_output],
        ["/hot_pixel_fix/out_act_for_inc/Relu_output_0"],
        name="/hot_pixel_fix/out_act_for_inc/Relu",
    )

    remove_nodes(graph, {"/hot_pixel_fix/Concat", "/hot_pixel_fix/correct/Conv"})
    remove_initializers(graph, {"hot_pixel_fix.correct.weight"})

    out_nodes = []
    for node in graph.node:
        out_nodes.append(node)
        if node.name == "/hot_pixel_fix/act/Relu":
            out_nodes.extend([mul_node, sub_node])
        if node.name == "/hot_pixel_fix/out_act/Relu":
            out_nodes.append(inc_relu_node)
    del graph.node[:]
    graph.node.extend(out_nodes)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.checker.check_model(model)
    onnx.save(model, str(args.output))
    print(f"Saved {args.output}")

if __name__ == "__main__":
    main()
