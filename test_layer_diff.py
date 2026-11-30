#!/usr/bin/env python3
"""对比 TBNRV0d4Res 和 TBNRV0d4Res_qdq_inf 的中间层输出差异"""

import torch
import numpy as np
import os
import sys
import yaml

# 添加路径
sys.path.insert(0, '/defaultShare/oritek_datasets/user-fs/c0367/01_code/Oritek-master-ABNR/code')

from models import build_model

# 加载配置
config_path = '/defaultShare/oritek_datasets/user-fs/c0367/01_code/Oritek-master-ABNR/options/test/ABNR/test_abnr_imx385_fp.yml'
with open(config_path, 'r') as f:
    opt = yaml.safe_load(f)

opt['root_path'] = '/defaultShare/oritek_datasets/user-fs/c0367/01_code/Oritek-master-ABNR'
opt['num_gpu'] = 1
opt['rank'] = 0
opt['world_size'] = 1
opt['dist'] = False
opt['is_train'] = False
opt['auto_resume'] = False

# 添加 path 配置（避免报错）
opt['path'] = {
    'experiments_root': '/defaultShare/oritek_datasets/user-fs/c0367/01_code/Oritek-master-ABNR/experiments',
    'models': '/defaultShare/oritek_datasets/user-fs/c0367/01_code/Oritek-master-ABNR/experiments',
    'visualization': '/defaultShare/oritek_datasets/user-fs/c0367/01_code/Oritek-master-ABNR/results',
}

# 设置随机种子
torch.manual_seed(42)
np.random.seed(42)

# 准备输入数据 - 单帧 (batch, channel, height, width)
batch_size = 1
channels = 4
height = 256
width = 256

# 创建随机输入 (单帧)
x_cur = torch.randn(batch_size, channels, height, width).cuda()
# hidden 应该和 dconv0_c 输出 cat，dconv0_c 输出 32 通道
hidden = torch.randn(batch_size, 32, height//2, width//2).cuda()

# ========== 测试 TBNRV0d4Res ==========
print("=" * 50)
print("Testing TBNRV0d4Res...")
opt['network_g']['type'] = 'TBNRV0d4Res'
model_fp = build_model(opt)
model_fp = model_fp.net_g.cuda()
model_fp.eval()

with torch.no_grad():
    # Hook 来捕获中间层输出
    fp_outputs = {}

    def get_hook(name):
        def hook(module, input, output):
            if isinstance(output, tuple):
                fp_outputs[name] = output[0].detach().clone()
            else:
                fp_outputs[name] = output.detach().clone()
        return hook

    # 注册 hook
    handles = []
    for name, module in model_fp.named_modules():
        if 'inc_c' in name or 'dconv' in name or 'conv2' in name or 'conv3' in name or 'conv4' in name or 'outc' in name:
            if isinstance(module, torch.nn.Module):
                handles.append(module.register_forward_hook(get_hook(name)))

    # 前向传播
    out_fp, hidden_fp = model_fp(x_cur, hidden)

    # 移除 hook
    for h in handles:
        h.remove()

print(f"Output shape: {out_fp.shape}, hidden shape: {hidden_fp.shape}")

# ========== 测试 TBNRV0d4Res_qdq_inf ==========
print("=" * 50)
print("Testing TBNRV0d4Res_qdq_inf...")
opt['network_g']['type'] = 'TBNRV0d4Res_qdq_inf'
model_qdq = build_model(opt)
model_qdq = model_qdq.net_g.cuda()
model_qdq.eval()

with torch.no_grad():
    qdq_outputs = {}

    def get_hook_qdq(name):
        def hook(module, input, output):
            if isinstance(output, tuple):
                qdq_outputs[name] = output[0].detach().clone()
            else:
                qdq_outputs[name] = output.detach().clone()
        return hook

    handles = []
    for name, module in model_qdq.named_modules():
        if 'inc_c' in name or 'dconv' in name or 'conv2' in name or 'conv3' in name or 'conv4' in name or 'outc' in name:
            if isinstance(module, torch.nn.Module):
                handles.append(module.register_forward_hook(get_hook_qdq(name)))

    out_qdq, hidden_qdq = model_qdq(x_cur, hidden)

    for h in handles:
        h.remove()

print(f"Output shape: {out_qdq.shape}, hidden shape: {hidden_qdq.shape}")

# ========== 对比差异 ==========
print("=" * 50)
print("Comparing intermediate layers...")
print("=" * 50)

# 最终输出对比
print(f"\nFinal Output:")
print(f"  FP:     min={out_fp.min():.4f}, max={out_fp.max():.4f}, mean={out_fp.mean():.4f}")
print(f"  QDQ:    min={out_qdq.min():.4f}, max={out_qdq.max():.4f}, mean={out_qdq.mean():.4f}")
diff = (out_fp - out_qdq).abs()
print(f"  Diff:   min={diff.min():.4f}, max={diff.max():.4f}, mean={diff.mean():.4f}")

print(f"\nHidden:")
diff_h = (hidden_fp - hidden_qdq).abs()
print(f"  Diff:   min={diff_h.min():.4f}, max={diff_h.max():.4f}, mean={diff_h.mean():.4f}")

# 中间层对比
print("\n" + "=" * 50)
print("Intermediate Layer Differences:")
print("=" * 50)

for name in fp_outputs.keys():
    if name in qdq_outputs:
        fp = fp_outputs[name]
        qdq = qdq_outputs[name]

        # 检查形状是否一致
        if fp.shape != qdq.shape:
            print(f"{name}: Shape mismatch! FP={fp.shape}, QDQ={qdq.shape}")
            continue

        diff = (fp - qdq).abs()
        mean_diff = diff.mean().item()
        max_diff = diff.max().item()
        std_diff = diff.std().item()

        # 计算相对差异
        fp_mean = fp.abs().mean().item()
        relative_diff = mean_diff / (fp_mean + 1e-8) * 100

        print(f"{name}:")
        print(f"  Shape: {fp.shape}")
        print(f"  FP mean: {fp.mean():.4f}, QDQ mean: {qdq.mean():.4f}")
        print(f"  Abs Diff - mean: {mean_diff:.4f}, max: {max_diff:.4f}, std: {std_diff:.4f}")
        print(f"  Relative diff: {relative_diff:.2f}%")
        print()
