import argparse
import copy
import json
from pathlib import Path

import torch

QMAX = 127.0

def load_state_dict_container(checkpoint):
    if isinstance(checkpoint, dict) and 'params' in checkpoint and isinstance(checkpoint['params'], dict):
        return checkpoint, 'params', checkpoint['params']
    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint and isinstance(checkpoint['state_dict'], dict):
        return checkpoint, 'state_dict', checkpoint['state_dict']
    if isinstance(checkpoint, dict):
        return checkpoint, None, checkpoint
    raise TypeError(f'Unsupported checkpoint type: {type(checkpoint)!r}')

def qdq_sym_s8_per_channel(tensor, axis=0):
    work = tensor.detach().to(torch.float32)
    moved = torch.moveaxis(work, axis, 0)
    flat = moved.reshape(moved.shape[0], -1)
    absmax = torch.clamp(flat.abs().amax(dim=1), min=1e-8)
    scale = absmax / QMAX
    scale_view = scale.reshape([moved.shape[0]] + [1] * (moved.ndim - 1))
    quant = torch.round(moved / scale_view).clamp(-QMAX, QMAX)
    dequant = torch.moveaxis(quant * scale_view, 0, axis)
    return dequant.to(tensor.dtype)

def merge_rep_conv(sd, prefix, report):
    wa = f'{prefix}.conv_a.weight'
    wb = f'{prefix}.conv_b.weight'
    wc = f'{prefix}.conv_c.weight'
    ba = f'{prefix}.conv_a.bias'
    bb = f'{prefix}.conv_b.bias'
    bc = f'{prefix}.conv_c.bias'
    if wa not in sd or wb not in sd or wc not in sd:
        return

    sd[wa] = sd[wa] + sd.pop(wb) + sd.pop(wc)
    report['merged_weight_prefixes'].append(prefix)
    if ba in sd and bb in sd and bc in sd:
        sd[ba] = sd[ba] + sd.pop(bb) + sd.pop(bc)
        report['merged_bias_prefixes'].append(prefix)

def remove_prefix(sd, prefix, report):
    keys = [key for key in sd.keys() if key.startswith(prefix + '.')]
    for key in keys:
        sd.pop(key)
    if keys:
        report['removed_prefixes'][prefix] = sorted(keys)

def reparam_state_dict(sd):
    out = {key: value.detach().clone() if torch.is_tensor(value) else copy.deepcopy(value) for key, value in sd.items()}
    report = {
        'merged_weight_prefixes': [],
        'merged_bias_prefixes': [],
        'removed_prefixes': {},
        'sliced_tensors': [],
    }

    prefixes = sorted({
        key[:-len('.conv_a.weight')]
        for key in out.keys()
        if key.endswith('.conv_a.weight') and f"{key[:-len('.conv_a.weight')]}.conv_b.weight" in out
    })
    for prefix in prefixes:
        merge_rep_conv(out, prefix, report)

    remove_prefix(out, 'inc_p', report)

    key = 'conv4.0.conv_a.weight'
    if key in out:
        weight = out[key]
        if weight.ndim != 4 or weight.shape[1] != 64:
            raise ValueError(f'Expected {key} with 64 input channels, got shape {tuple(weight.shape)}')
        # TBNRV0d4_fp currently feeds zeros for the pre-frame feature channels.
        # Drop channels [16:32] so the converted TBNRV0d4 conv4.0 becomes 64->48.
        out[key] = torch.cat((weight[:, :16], weight[:, 32:]), dim=1)
        report['sliced_tensors'].append({
            'name': key,
            'before_shape': list(weight.shape),
            'after_shape': list(out[key].shape),
            'removed_input_channels': [16, 32],
        })

    return out, report

def quantize_weights_sym_w8(sd):
    out = {}
    report = {'quantized_weight_tensors': []}
    for key, value in sd.items():
        if torch.is_tensor(value) and key.endswith('.weight') and value.ndim >= 2:
            out[key] = qdq_sym_s8_per_channel(value, axis=0)
            report['quantized_weight_tensors'].append(key)
        else:
            out[key] = value.detach().clone() if torch.is_tensor(value) else copy.deepcopy(value)
    return out, report

def build_checkpoint(base_ckpt, wrapped_key, new_sd):
    out_ckpt = copy.deepcopy(base_ckpt)
    if wrapped_key is None:
        return new_sd
    out_ckpt[wrapped_key] = new_sd
    if isinstance(out_ckpt, dict) and 'params_ema' in out_ckpt and isinstance(out_ckpt['params_ema'], dict):
        out_ckpt['params_ema'] = copy.deepcopy(new_sd)
    return out_ckpt

def main():
    parser = argparse.ArgumentParser(description='Reparam TBNRV0d4_fp checkpoint to TBNRV0d4 and optionally generate W8 symmetric QDQ weights.')
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--output-float', type=Path, required=True)
    parser.add_argument('--output-w8sym', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location='cpu')
    container, wrapped_key, sd = load_state_dict_container(ckpt)

    reparam_sd, reparam_report = reparam_state_dict(sd)
    args.output_float.parent.mkdir(parents=True, exist_ok=True)
    torch.save(build_checkpoint(container, wrapped_key, reparam_sd), args.output_float)

    w8_sd, w8_report = quantize_weights_sym_w8(reparam_sd)
    args.output_w8sym.parent.mkdir(parents=True, exist_ok=True)
    torch.save(build_checkpoint(container, wrapped_key, w8_sd), args.output_w8sym)

    report = {
        'input_checkpoint': str(args.checkpoint),
        'output_float': str(args.output_float),
        'output_w8sym': str(args.output_w8sym),
        'reparam': reparam_report,
        'w8sym': w8_report,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
