"""
测试add_local_mv_patch函数，保存addback_map_tmp[0, :, 1, :, :]为PNG
"""
import os
import os.path as osp
import numpy as np
import cv2

# 设置随机种子以便复现
np.random.seed(42)

patch_folder = "/defaultShare/oritek_datasets/user-fs/h0256/dataset/ABNR_IMX385/2025/20250827_Dataset_for_IMX385/sid/wb_crop_npy"
patch_set = [f for f in os.listdir(patch_folder) if f.endswith('.npy')]
patch_set = sorted(patch_set)
print(f"Found {len(patch_set)} patches")

# 创建模拟的GT图像 (50帧, 4通道, 256x256)
frm_num = 50
cha = 4
h_gt = 256
w_gt = 256
img_gt = np.random.randint(100, 500, (frm_num, cha, h_gt, w_gt)).astype('float32')

# 测试参数
localmv_ratio = 1.0
patch_num = 1

# ===== 以下是修改版的add_local_mv_patch函数，添加了对addback_map_tmp的追踪 =====
addback_map = np.copy(img_gt) * 0

max_step = 60
min_step = 1
x_range_neg = np.linspace(-max_step, -min_step, max_step - min_step + 1)
x_range_pos = np.linspace(min_step, max_step, max_step - min_step + 1)
x_range = np.concatenate((x_range_neg, x_range_pos), 0)
y_range = x_range

# 确定移动步长
x_step = x_range[np.random.randint(0, len(x_range))]
y_step = y_range[np.random.randint(0, len(y_range))]
print(f"x_step: {x_step}, y_step: {y_step}")

# 存储每个patch的addback_map_tmp
addback_map_tmp_all = []

for i in range(patch_num):
    patch_local = np.load(osp.join(patch_folder, patch_set[np.random.randint(0, len(patch_set))])).astype('float32')
    addback_map_tmp = np.zeros((patch_num, frm_num, cha, h_gt, w_gt), dtype='float32')
    cha_p, h_p, w_p = patch_local.shape
    patch_gain = (np.random.random() * 5 + 1)

    # 随机选择起始位置
    if x_step > 0:
        left = np.random.randint(0, max(w_gt - w_p - x_step * (frm_num - 1), 1))
    else:
        min_left = min(0 - x_step * (frm_num - 1), w_gt - w_p - 1)
        max_left = w_gt - w_p - 1
        if min_left >= max_left:
            left = 0
        else:
            left = np.random.randint(min_left, max_left)

    if y_step > 0:
        top = np.random.randint(0, max(h_gt - h_p - y_step * (frm_num - 1), 1))
    else:
        min_top = min(0 - y_step * (frm_num - 1), h_gt - h_p - 1)
        max_top = h_gt - h_p - 1
        if min_top >= max_top:
            top = 0
        else:
            top = np.random.randint(min_top, max_top)

    print(f"Patch {i}: top={top}, left={left}, patch_size={h_p}x{w_p}")

    for j in range(frm_num):
        top_j = int(top + y_step * j)
        left_j = int(left + x_step * j)
        if left_j < 0:
            left_j = -left_j
        if left_j > w_gt - w_p - 1:
            left_j = left_j % (w_gt - w_p - 1)
        if top_j < 0:
            top_j = -top_j
        if top_j > h_gt - h_p - 1:
            top_j = top_j % (h_gt - h_p - 1)

        img_gt[j, :, top_j:top_j + h_p, left_j:left_j + w_p] = np.clip(patch_local * patch_gain, 0, 4095)
        addback_map_tmp[i][j] += np.clip(addback_map_tmp[i][max(j - 1, 0)] - 0.1, 0, 1)
        addback_map_tmp[i][j, :, top_j:top_j + h_p, left_j:left_j + w_p] = 1.0

        # 新块覆盖旧块
        new_block_pos = addback_map_tmp[i][j] > 0
        addback_map = np.where(new_block_pos, addback_map_tmp[i][j], addback_map)

    # 保存这个patch的addback_map_tmp
    addback_map_tmp_all.append(addback_map_tmp[i])

# 截断
addback_map[np.where(addback_map > 0.50)] = 0

print(f"\naddback_map shape: {addback_map.shape}")
print(f"addback_map_tmp_all[0] shape: {addback_map_tmp_all[0].shape}")

# ===== 保存addback_map_tmp[0, :, 1, :, :]为PNG =====
output_dir = "/defaultShare/oritek_datasets/user-fs/c0367/01_code/Oritek-master-ABNR/dump/addback_map_tmp_test"
os.makedirs(output_dir, exist_ok=True)

# addback_map_tmp_all[0] shape: (frm_num, cha, h, w)
# 取 [0, :, 1, :, :] 即第0个patch, 所有帧, 第1个通道(Gb)
map_to_save = addback_map_tmp_all[0][:, 1, :, :]  # shape: (50, h, w)
print(f"map_to_save shape: {map_to_save.shape}")

for j in range(frm_num):
    # 归一化到0-255
    frame_map = map_to_save[j]
    # 如果有值，显示值范围
    if frame_map.max() > 0:
        print(f"Frame {j}: min={frame_map.min():.4f}, max={frame_map.max():.4f}")

    # 归一化到0-255用于显示
    frame_display = (frame_map * 255).astype(np.uint8)
    cv2.imwrite(osp.join(output_dir, f"addback_map_tmp_frm{j:03d}.png"), frame_display)

print(f"\nSaved to {output_dir}")
