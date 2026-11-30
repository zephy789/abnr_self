#!/usr/bin/env python3
import argparse
import collections
from pathlib import Path

import onnx
from onnx import TensorProto, helper
from onnxruntime.transformers.float16 import convert_float_to_float16

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Remove paired integer QDQ simulation nodes and convert all internal "
            "floating-point tensors and initializers to FP16 while keeping graph "
            "I/O in FP32."
        )
    )
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    return parser.parse_args()

def strip_paired_qdq(model):
    consumers = collections.defaultdict(list)
    for node in model.graph.node:
        for input_name in node.input:
            if input_name:
                consumers[input_name].append(node)

    quant_to_dequant = {}
    replacement = {}
    for node in model.graph.node:
        if node.op_type != "QuantizeLinear":
            continue
        if len(node.output) != 1:
            raise ValueError(f"QuantizeLinear {node.name!r} has invalid outputs")
        users = consumers[node.output[0]]
        if len(users) != 1 or users[0].op_type != "DequantizeLinear":
            raise ValueError(
                f"QuantizeLinear {node.name!r} must feed exactly one "
                "DequantizeLinear, got {[user.op_type for user in users]}"
            )
        dequant = users[0]
        if len(dequant.output) != 1:
            raise ValueError(f"DequantizeLinear {dequant.name!r} has invalid outputs")
        quant_to_dequant[node.output[0]] = dequant
        replacement[dequant.output[0]] = node.input[0]

    if not quant_to_dequant:
        raise ValueError("No paired QuantizeLinear/DequantizeLinear nodes found")

    def resolve_source(name):
        visited = set()
        while name in replacement:
            if name in visited:
                raise ValueError(f"Cyclic QDQ replacement at tensor {name!r}")
            visited.add(name)
            name = replacement[name]
        return name

    removed_dequant_outputs = set(replacement)
    rewritten_nodes = []
    for node in model.graph.node:
        if node.op_type == "QuantizeLinear" and node.output[0] in quant_to_dequant:
            continue
        if node.op_type == "DequantizeLinear" and node.output[0] in removed_dequant_outputs:
            continue
        for index, input_name in enumerate(node.input):
            if input_name in replacement:
                node.input[index] = resolve_source(input_name)
        rewritten_nodes.append(node)

    graph_output_names = {value.name for value in model.graph.output}
    for output_name in sorted(graph_output_names.intersection(replacement)):
        rewritten_nodes.append(
            helper.make_node(
                "Identity",
                [resolve_source(output_name)],
                [output_name],
                name=f"PreserveOutput/{output_name}",
            )
        )

    del model.graph.node[:]
    model.graph.node.extend(rewritten_nodes)
    return len(quant_to_dequant)

def type_name(elem_type):
    return TensorProto.DataType.Name(elem_type)

def graph_io_types(model):
    return {
        "inputs": {
            value.name: type_name(value.type.tensor_type.elem_type)
            for value in model.graph.input
        },
        "outputs": {
            value.name: type_name(value.type.tensor_type.elem_type)
            for value in model.graph.output
        },
    }

def prune_dead_graph_values(model):
    needed = {value.name for value in model.graph.output}
    kept_reversed = []
    for node in reversed(model.graph.node):
        if any(output_name in needed for output_name in node.output):
            kept_reversed.append(node)
            needed.update(input_name for input_name in node.input if input_name)

    kept_nodes = list(reversed(kept_reversed))
    kept_initializers = [
        initializer
        for initializer in model.graph.initializer
        if initializer.name in needed
    ]
    del model.graph.node[:]
    model.graph.node.extend(kept_nodes)
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept_initializers)
    del model.graph.value_info[:]

def topologically_sort_graph(model):
    nodes = list(model.graph.node)
    producer = {
        output_name: index
        for index, node in enumerate(nodes)
        for output_name in node.output
        if output_name
    }
    dependents = collections.defaultdict(list)
    indegree = [0] * len(nodes)
    for index, node in enumerate(nodes):
        dependencies = {producer[name] for name in node.input if name in producer}
        indegree[index] = len(dependencies)
        for dependency in dependencies:
            dependents[dependency].append(index)

    ready = collections.deque(index for index, degree in enumerate(indegree) if degree == 0)
    ordered = []
    while ready:
        index = ready.popleft()
        ordered.append(nodes[index])
        for dependent in dependents[index]:
            indegree[dependent] -= 1
            if indegree[dependent] == 0:
                ready.append(dependent)

    if len(ordered) != len(nodes):
        raise ValueError("Converted graph contains a dependency cycle")
    del model.graph.node[:]
    model.graph.node.extend(ordered)

def main():
    args = parse_args()
    args.input = args.input.resolve()
    args.output = args.output.resolve()
    if args.input == args.output:
        raise ValueError("Input and output ONNX paths must be different")

    model = onnx.load(str(args.input))
    before_ops = collections.Counter(node.op_type for node in model.graph.node)
    removed_pairs = strip_paired_qdq(model)
    prune_dead_graph_values(model)
    onnx.checker.check_model(model)

    model = convert_float_to_float16(
        model,
        keep_io_types=True,
        op_block_list=[],
        force_fp16_initializers=True,
    )
    topologically_sort_graph(model)
    model.producer_name = f"{model.producer_name}; all_internal_fp16"
    onnx.checker.check_model(model)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(args.output))

    after_ops = collections.Counter(node.op_type for node in model.graph.node)
    initializer_types = collections.Counter(
        type_name(initializer.data_type) for initializer in model.graph.initializer
    )
    print(f"Input: {args.input}")
    print(f"Removed QDQ pairs: {removed_pairs}")
    print(f"Before ops: {dict(sorted(before_ops.items()))}")
    print(f"After ops: {dict(sorted(after_ops.items()))}")
    print(f"Initializer types: {dict(sorted(initializer_types.items()))}")
    print(f"Graph I/O types: {graph_io_types(model)}")
    print(f"Saved: {args.output}")

if __name__ == "__main__":
    main()
