import argparse
import copy
from pathlib import Path

import torch

def parse_args():
    parser = argparse.ArgumentParser(description="Split outc.conv into exact 3x3 + 1x1 branches.")
    parser.add_argument("checkpoint", type=Path, help="Input checkpoint path.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output checkpoint path. Defaults to '<stem>_outcsplit.pth' next to the input.",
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

def split_outc_weights(state_dict):
    new_sd = copy.deepcopy(state_dict)
    weight_key = "outc.conv.weight"
    bias_key = "outc.conv.bias"
    if weight_key not in state_dict or bias_key not in state_dict:
        raise KeyError("Checkpoint does not contain outc.conv.weight / outc.conv.bias")

    weight = state_dict[weight_key].detach().clone()
    bias = state_dict[bias_key].detach().clone()

    conv3x3_weight = weight.clone()
    conv1x1_weight = weight[:, :, 1:2, 1:2].clone()
    conv3x3_weight[:, :, 1, 1] = 0

    conv3x3_bias = bias.clone()
    conv1x1_bias = torch.zeros_like(bias)

    del new_sd[weight_key]
    del new_sd[bias_key]
    new_sd["outc.conv3x3.weight"] = conv3x3_weight
    new_sd["outc.conv3x3.bias"] = conv3x3_bias
    new_sd["outc.conv1x1.weight"] = conv1x1_weight
    new_sd["outc.conv1x1.bias"] = conv1x1_bias
    return new_sd

def main():
    args = parse_args()
    in_path = args.checkpoint
    out_path = args.output or in_path.with_name(f"{in_path.stem}_outcsplit.pth")

    checkpoint = torch.load(in_path, map_location="cpu")
    container, wrapped_key, state_dict = load_state_dict_container(checkpoint)
    new_state_dict = split_outc_weights(state_dict)

    if wrapped_key is None:
        output_checkpoint = new_state_dict
    else:
        output_checkpoint = copy.deepcopy(container)
        output_checkpoint[wrapped_key] = new_state_dict

    torch.save(output_checkpoint, out_path)
    print(f"saved={out_path}")
    print("split_keys=outc.conv.weight,outc.conv.bias -> outc.conv3x3.*,outc.conv1x1.*")

if __name__ == "__main__":
    main()
