"""
测试add_local_mv_patch_fix函数，保存addback_map_tmp为PNG
"""
import os
import os.path as osp
import numpy as np
import cv2

# 添加code目录到路径
import sys
sys.path.insert(0, '/defaultShare/oritek_datasets/user-fs/c0367/01_code/Oritek-master-ABNR/code')
from data.transforms import add_local_mv_patch_fix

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

# 调用函数
img_gt_out, addback_map_tmp = add_local_mv_patch_fix(
    img_gt, patch_folder, patch_set, localmv_ratio, patch_num
)

print(f"\naddback_map shape: {addback_map_tmp.shape}")
print(f"addback_map dtype: {addback_map_tmp.dtype}")

# 保存addback_map[:, 1, :, :]为PNG (取第1通道 Gb)
output_dir = "/defaultShare/oritek_datasets/user-fs/c0367/01_code/Oritek-master-ABNR/dump/addback_map_fix_test"
os.makedirs(output_dir, exist_ok=True)

map_to_save = addback_map_tmp[0, :, 1, :, :]  # shape: (50, h, w)
print(f"map_to_save shape: {map_to_save.shape}")

for j in range(frm_num):
    frame_map = map_to_save[j]
    if frame_map.max() > 0:
        print(f"Frame {j}: min={frame_map.min():.4f}, max={frame_map.max():.4f}")

    # 归一化到0-255用于显示
    frame_display = (frame_map * 255).astype(np.uint8)
    cv2.imwrite(osp.join(output_dir, f"addback_map_fix_frm{j:03d}.png"), frame_display)

print(f"\nSaved to {output_dir}")
print("Done!")
