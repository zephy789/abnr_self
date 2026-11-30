"""
调试add_local_mv_patch_fix函数
"""
import os
import os.path as osp
import numpy as np
import random

# 设置随机种子
np.random.seed(42)

# 模拟参数
frm_num = 50
cha = 4
h_gt = 256
w_gt = 256
patch_size = 64
x_step = -37
y_step = -7

print(f"x_step: {x_step}, y_step: {y_step}")

# 计算初始位置范围
if x_step > 0:
    left_range = random.randint(0, max(w_gt - patch_size - x_step * (frm_num-1), 0))
    print(f"left range (x_step>0): 0 to {max(w_gt - patch_size - x_step * (frm_num-1), 0)}")
else:
    min_left = min(0 - x_step * (frm_num-1), w_gt - patch_size - 1)
    max_left = w_gt - patch_size - 1
    print(f"left range (x_step<0): {min_left} to {max_left}")
    if min_left >= max_left:
        left_j = 0
    else:
        left_j = np.random.randint(min_left, max_left)

if y_step > 0:
    top_range = random.randint(0, max(h_gt - patch_size - y_step * (frm_num-1), 0))
    print(f"top range (y_step>0): 0 to {max(h_gt - patch_size - y_step * (frm_num-1), 0)}")
else:
    min_top = min(0 - y_step * (frm_num-1), h_gt - patch_size - 1)
    max_top = h_gt - patch_size - 1
    print(f"top range (y_step<0): {min_top} to {max_top}")
    if min_top >= max_top:
        top_j = 0
    else:
        top_j = np.random.randint(min_top, max_top)

print(f"Initial left: {left_j}, top: {top_j}")

# 模拟运动
print("\nFrame positions:")
for j in range(10):
    top_j = int(top_j + y_step)
    left_j = int(left_j + x_step)
    if left_j < 0 or left_j > w_gt - patch_size - 1:
        x_step = -x_step
        left_j = int(left_j + x_step)
    if top_j < 0 or top_j > h_gt - patch_size - 1:
        y_step = -y_step
        top_j = int(top_j + y_step)

    # 确保在有效范围内
    left_j = max(0, min(left_j, w_gt - patch_size - 1))
    top_j = max(0, min(top_j, h_gt - patch_size - 1))

    print(f"Frame {j}: left={left_j}, top={top_j}")
