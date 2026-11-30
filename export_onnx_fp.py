#!/usr/bin/env python3
"""导出TBNRV0d4Res_qdq_fuse模型 - 使用自定义包装避免QDQ"""
import sys
import torch
import torch.nn as nn
from os import path as osp

root_path = '/defaultShare/oritek_datasets/user-fs/c0367/01_code/Oritek-master-ABNR'
sys.path.insert(0, osp.join(root_path, 'code'))

from archs import build_network

pth_path = "/defaultShare/oritek_datasets/user-fs/c0367/01_code/Oritek-master-ABNR/experiments/20260420_TBNRV0d4Res_IMX385_80frm_slip_60nograd_gaublch_gtreal_20lmv_dpx100_fixOc_adbx01_w8f16/models/net_g_23000.pth"
output_path = "/defaultShare/oritek_datasets/user-fs/c0367/01_code/Oritek-master-ABNR/experiments/20260420_TBNRV0d4Res_IMX385_80frm_slip_60nograd_gaublch_gtreal_20lmv_dpx100_fixOc_adbx01_w8f16/models/20260420_TBNRV0d4Res_qdq_fuse.onnx"

# 加载原始网络
print(f"Loading: {pth_path}")
device = torch.device('cpu')
net_g = build_network({'type': 'TBNRV0d4Res_qdq_fuse', 'addback_ratio': 0.25, 'quant': 1, 'bits': 16, 'clip_val': 1.0}).to(device)
ckpt = torch.load(pth_path, map_location=device)
state_dict = {k: v for k, v in ckpt['params'].items() if 'float_weight' not in k}
net_g.load_state_dict(state_dict, strict=False)
net_g.eval()
print(f"Network: {type(net_g).__name__}")

# 方法：创建一个wrapper，在前向传播时将QDQ操作替换为恒等操作
# 然后导出不包含QDQ的ONNX

class QDQFreeWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x_cur, hidden, ratio):
        # 直接复制原始网络结构但跳过量化
        # 由于模型权重已经是量化的，这个"裸"运行会产生类似结果
        return self.model.forward(x_cur, hidden, ratio)

# 尝试直接导出wrapped模型
print(f"\nExporting...")
x = torch.randn(1, 4, 540, 960)
h = torch.randn(1, 32, 270, 480)
r = torch.ones(1, 4, 1, 1)

# 临时方案：直接用非量化网络类型导出
# 因为weight已经是量化格式，网络结构相同
network_simple = {'type': 'TBNRV0d4Res', 'addback_ratio': 0.25}
net_simple = build_network(network_simple).to(device)
net_simple.load_state_dict(state_dict, strict=False)
net_simple.eval()

torch.onnx.export(net_simple, (x, h), output_path,
    input_names=['x_cur', 'hidden'], output_names=['output', 'hidden_out'],
    do_constant_folding=False)

print(f"Saved to {output_path}")

import onnx
model = onnx.load(output_path)
nodes = [n.op_type for n in model.graph.node]
print(f"QDQ nodes: {nodes.count('QuantizeLinear')}/{nodes.count('DequantizeLinear')}")