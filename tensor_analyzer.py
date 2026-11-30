#!/usr/bin/env python3
"""
网络中间层 Tensor 分析工具
用于分析 TBNRV0d4Res 网络各层输出的数值分布
"""
import os
import sys
import argparse
import yaml
import torch
import numpy as np
from os import path as osp

# 添加项目路径
root_path = '/defaultShare/oritek_datasets/user-fs/c0367/01_code/Oritek-master-ABNR'
sys.path.insert(0, osp.join(root_path, 'code'))

from archs import build_network
from data import build_dataloader, build_dataset
from utils import get_root_logger

class TensorAnalyzer:
    """网络中间层Tensor分析器"""

    def __init__(self, model, device='cuda'):
        self.model = model
        self.device = device
        self.hooks = []
        self.layer_outputs = {}

    def register_hooks(self):
        """注册hook捕获每层输出"""
        def get_hook(name):
            def hook(module, input, output):
                if isinstance(output, torch.Tensor):
                    self.layer_outputs[name] = output.detach()
            return hook

        # 遍历所有模块，只注册叶子层
        for name, module in self.model.named_modules():
            if len(list(module.children())) == 0:
                self.hooks.append(module.register_forward_hook(get_hook(name)))

    def clear_outputs(self):
        """清空之前的数据"""
        self.layer_outputs = {}

    def remove_hooks(self):
        """移除所有hook"""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []

    def analyze_tensor(self, tensor):
        """分析单个tensor的统计信息"""
        tensor = tensor.float()
        t = tensor.flatten()

        return {
            'shape': list(tensor.shape),
            'max': t.max().item(),
            'min': t.min().item(),
            'mean': t.mean().item(),
            'std': t.std().item(),
            'p1': torch.quantile(t, 0.01).item(),
            'p99': torch.quantile(t, 0.99).item(),
        }

    def print_analysis(self, layer_name, stats, frame_idx=None):
        """打印统计信息"""
        prefix = f"Frame {frame_idx}: " if frame_idx is not None else ""
        print(f"{prefix}=== {layer_name} ===")
        print(f"  shape: {stats['shape']}")
        print(f"  max: {stats['max']:.6f}, min: {stats['min']:.6f}")
        print(f"  mean: {stats['mean']:.6f}, std: {stats['std']:.6f}")
        print(f"  p1: {stats['p1']:.6f}, p99: {stats['p99']:.6f}")
        print()

def main():
    parser = argparse.ArgumentParser(description='网络中间层Tensor分析')
    parser.add_argument('-opt', type=str, required=True, help='配置文件路径')
    parser.add_argument('-output', type=str, default=None, help='输出文件路径')
    args = parser.parse_args()

    # 设置输出目标
    output_file = args.output
    if output_file:
        sys.stdout = open(output_file, 'w')
        print(f"输出文件: {output_file}")

    # 加载配置
    with open(args.opt, 'r') as f:
        opt = yaml.safe_load(f)

    # 设置路径
    opt['root_path'] = root_path
    opt['is_train'] = False
    opt['num_gpu'] = 1
    opt['dist'] = False
    opt['rank'] = 0
    opt['world_size'] = 1

    # 创建日志
    logger = get_root_logger()

    # 创建测试数据集
    test_loaders = []
    for _, dataset_opt in sorted(opt['datasets'].items()):
        test_set = build_dataset(dataset_opt)
        test_loader = build_dataloader(
            test_set, dataset_opt, num_gpu=opt['num_gpu'], dist=opt['dist'], sampler=None)
        logger.info(f"Number of test images: {len(test_set)}")
        test_loaders.append(test_loader)

    # 加载模型
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net_g = build_network(opt['network_g']).to(device)

    # 加载权重
    load_path = opt['path'].get('pretrain_network_g', None)
    param_key = opt['path'].get('param_key_g', 'params_ema')

    if load_path:
        logger.info(f'Loading model from {load_path}, param_key: {param_key}')
        ckpt = torch.load(load_path, map_location=device)
        # 过滤掉float_weight相关的参数（量化层）
        state_dict = {k: v for k, v in ckpt[param_key].items() if 'float_weight' not in k}
        logger.info(f"Loaded {len(state_dict)} keys (filtered {len(ckpt[param_key]) - len(state_dict)} float_weight keys)")
        net_g.load_state_dict(state_dict, strict=False)

    net_g.eval()

    # 创建分析器并注册hook
    analyzer = TensorAnalyzer(net_g, device)
    analyzer.register_hooks()

    logger.info(f"注册了 {len(analyzer.hooks)} 个hook")

    # 遍历数据
    total_frames = 0

    # 记录前一帧输出
    x_pre = None

    for test_loader in test_loaders:
        for idx, data in enumerate(test_loader):
            # RealDataset返回: lq (B, T, C, H, W)
            lq = data['lq'].to(device)  # (1, 50, 4, 540, 960)

            # 获取帧数
            B, num_frames, C, H, W = lq.shape
            logger.info(f"处理: batch={B}, frames={num_frames}")

            # 重置前一帧
            x_pre = None

            # 逐帧处理
            for frame_idx in range(num_frames):
                analyzer.clear_outputs()

                # 取单帧: (B, T, C, H, W) -> (B, C, H, W)
                frame = lq[:, frame_idx]  # (1, 4, 540, 960)

                # 初始化hidden state
                hidden = torch.zeros(B, 32, H//2, W//2, device=device)

                # 前向传播 - 需要 x_cur, x_pre, hidden0
                with torch.no_grad():
                    # 首帧时 x_pre = frame (用输入作为x_pre)
                    if x_pre is None:
                        x_pre_input = frame
                    else:
                        x_pre_input = x_pre

                    # output, hidden = net_g(frame, x_pre_input, hidden)
                    output, hidden = net_g(frame, hidden)

                # 更新x_pre用于下一帧
                x_pre = output.detach()

                # 分析各层输出 - 只显示关键层
                key_layers = ['inc_p', 'inc_c', 'dconv0', 'dconv1', 'conv2', 'conv3', 'conv4', 'outc']
                for layer_name, tensor in analyzer.layer_outputs.items():
                    if any(k in layer_name for k in key_layers):
                        stats = analyzer.analyze_tensor(tensor)
                        # 第一帧打印所有关键层，之后每10帧打印一次
                        if frame_idx == 0 or frame_idx % 10 == 0:
                            analyzer.print_analysis(layer_name, stats, frame_idx)

                total_frames += 1
                if frame_idx >= 49:  # 处理前50帧
                    break

            break  # 只处理一个batch

    analyzer.remove_hooks()
    logger.info(f"分析完成! 共处理 {total_frames} 帧")

if __name__ == '__main__':
    main()
