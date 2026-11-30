"""Export a Distiller-QAT ABNR checkpoint as a standard QDQ ONNX model."""

import argparse
from pathlib import Path

import onnx
import torch
import yaml

import distiller
from archs import build_network

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pth", type=Path, required=True)
    parser.add_argument("--train-yml", type=Path, required=True)
    parser.add_argument("--distiller-yml", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    with args.train_yml.open("r", encoding="utf-8") as stream:
        train_opt = yaml.safe_load(stream)

    net = build_network(train_opt["network_g"])
    net.eval()
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-5)
    distiller.config.file_config(net, optimizer, str(args.distiller_yml))

    checkpoint = torch.load(args.pth, map_location="cpu")
    state = checkpoint.get("params", checkpoint)
    incompatible = net.load_state_dict(state, strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            f"checkpoint mismatch: missing={incompatible.missing_keys}, "
            f"unexpected={incompatible.unexpected_keys}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    image = torch.randn(1, 4, 540, 960)
    hidden = torch.randn(1, 32, 270, 480)
    with torch.no_grad():
        torch.onnx.export(
            net,
            (image, hidden),
            str(args.output),
            opset_version=16,
            input_names=["input_0", "input_1"],
            output_names=["output_0", "output_1"],
            do_constant_folding=True,
        )

    model = onnx.load(str(args.output))
    onnx.checker.check_model(model)
    counts = {}
    for node in model.graph.node:
        counts[node.op_type] = counts.get(node.op_type, 0) + 1
    print(f"saved={args.output}")
    print(f"nodes={len(model.graph.node)} op_counts={counts}")

if __name__ == "__main__":
    main()
