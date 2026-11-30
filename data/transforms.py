import cv2
import random
import torch
import numpy as np
from os import path as osp
from skimage.color import rgb2hsv, hsv2rgb
from scipy.ndimage import gaussian_filter

def mod_crop(img, scale):
    """Mod crop images, used during testing.

    Args:
        img (ndarray): Input image.
        scale (int): Scale factor.

    Returns:
        ndarray: Result image.
    """
    img = img.copy()
    if img.ndim in (2, 3):
        h, w = img.shape[0], img.shape[1]
        h_remainder, w_remainder = h % scale, w % scale
        img = img[:h - h_remainder, :w - w_remainder, ...]
    else:
        raise ValueError(f'Wrong img ndim: {img.ndim}.')
    return img

def add_dot(raw):
    hei, wid, cha = raw.shape
    add_times = 5
    for t in range(add_times):
        scale_r = random.randint(10000, 65535)
        mode = random.randint(0, 3)
        add_h = 64
        add_w = 64
        pos_x = random.randint(0, wid-add_w-1)
        pos_y = random.randint(0, hei-add_h-1)
        if 0 == mode:
            for i in range(0, add_h, 8):
                for j in range(0, add_w, 8):
                    raw[i+pos_y,j+pos_x,0] += scale_r
                    raw[i+pos_y,j+pos_x,1] += min(scale_r + 6000, 65535)
                    raw[i+pos_y,j+pos_x,2] += min(scale_r + 6000, 65535)
                    raw[i+pos_y,j+pos_x,3] += min(scale_r + 3000, 65535)
        elif 1 == mode:
            for i in range(0, add_w, 8):
                raw[pos_y:pos_y+add_h,i+pos_x,0] += scale_r
                raw[pos_y:pos_y+add_h,i+pos_x,1] += min(scale_r + 6000, 65535)
                raw[pos_y:pos_y+add_h,i+pos_x,2] += min(scale_r + 6000, 65535)
                raw[pos_y:pos_y+add_h,i+pos_x,3] += min(scale_r + 3000, 65535)
        elif 2 == mode:
            for i in range(0, add_h, 8):
                raw[i+pos_y,pos_x:pos_x+add_w,0] += scale_r
                raw[i+pos_y,pos_x:pos_x+add_w,1] += min(scale_r + 6000, 65535)
                raw[i+pos_y,pos_x:pos_x+add_w,2] += min(scale_r + 6000, 65535)
                raw[i+pos_y,pos_x:pos_x+add_w,3] += min(scale_r + 3000, 65535)
        elif 3 == mode:
            for i in range(0, add_h, 8):
                for j in range(0, add_w, 8):
                    if (i//8)%2 == (j//8)%2:
                        raw[i+pos_y:i+pos_y+8,j+add_w:j+add_w+8,0] += scale_r
                        raw[i+pos_y:i+pos_y+8,j+add_w:j+add_w+8,1] += min(scale_r + 6000, 65535)
                        raw[i+pos_y:i+pos_y+8,j+add_w:j+add_w+8,2] += min(scale_r + 6000, 65535)
                        raw[i+pos_y:i+pos_y+8,j+add_w:j+add_w+8,3] += min(scale_r + 3000, 65535)
    return np.clip(raw, 0, 65535)

def paired_random_crop(img_gts, img_lqs, gt_patch_size, scale, gt_path=None):
    """Paired random crop. Support Numpy array and Tensor inputs.

    It crops lists of lq and gt images with corresponding locations.

    Args:
        img_gts (list[ndarray] | ndarray | list[Tensor] | Tensor): GT images. Note that all images
            should have the same shape. If the input is an ndarray, it will
            be transformed to a list containing itself.
        img_lqs (list[ndarray] | ndarray): LQ images. Note that all images
            should have the same shape. If the input is an ndarray, it will
            be transformed to a list containing itself.
        gt_patch_size (int): GT patch size.
        scale (int): Scale factor.
        gt_path (str): Path to ground-truth. Default: None.

    Returns:
        list[ndarray] | ndarray: GT images and LQ images. If returned results
            only have one element, just return ndarray.
    """

    if not isinstance(img_gts, list):
        img_gts = [img_gts]
    if not isinstance(img_lqs, list):
        img_lqs = [img_lqs]

    # determine input type: Numpy array or Tensor
    input_type = 'Tensor' if torch.is_tensor(img_gts[0]) else 'Numpy'

    if input_type == 'Tensor':
        h_lq, w_lq = img_lqs[0].size()[-2:]
        h_gt, w_gt = img_gts[0].size()[-2:]
    else:
        h_lq, w_lq = img_lqs[0].shape[0:2]
        h_gt, w_gt = img_gts[0].shape[0:2]
    lq_patch_size = gt_patch_size // scale

    if h_gt != h_lq * scale or w_gt != w_lq * scale:
        raise ValueError(f'Scale mismatches. GT ({h_gt}, {w_gt}) is not {scale}x ',
                         f'multiplication of LQ ({h_lq}, {w_lq}).')
    if h_lq < lq_patch_size or w_lq < lq_patch_size:
        raise ValueError(f'LQ ({h_lq}, {w_lq}) is smaller than patch size '
                         f'({lq_patch_size}, {lq_patch_size}). '
                         f'Please remove {gt_path}.')

    # randomly choose top and left coordinates for lq patch
    top = random.randint(0, h_lq - lq_patch_size)
    left = random.randint(0, w_lq - lq_patch_size)

    # crop lq patch
    if input_type == 'Tensor':
        img_lqs = [v[:, :, top:top + lq_patch_size, left:left + lq_patch_size] for v in img_lqs]
    else:
        img_lqs = [v[top:top + lq_patch_size, left:left + lq_patch_size, ...] for v in img_lqs]

    # crop corresponding gt patch
    top_gt, left_gt = int(top * scale), int(left * scale)
    if input_type == 'Tensor':
        img_gts = [v[:, :, top_gt:top_gt + gt_patch_size, left_gt:left_gt + gt_patch_size] for v in img_gts]
    else:
        img_gts = [v[top_gt:top_gt + gt_patch_size, left_gt:left_gt + gt_patch_size, ...] for v in img_gts]
    if len(img_gts) == 1:
        img_gts = img_gts[0]
    if len(img_lqs) == 1:
        img_lqs = img_lqs[0]
    return img_gts, img_lqs

def raw_seq_random_crop(img_seq, gt_patch_size):
    """random crop. Support Numpy array and Tensor inputs.

    It crops lists of lq and gt images with corresponding locations.

    Args:
        img (list[ndarray] | ndarray | list[Tensor] | Tensor): GT images. Note that all images
            should have the same shape. If the input is an ndarray, it will
            be transformed to a list containing itself.
        gt_patch_size (int): GT patch size.

    Returns:
        list[ndarray] | ndarray: GT bayer data. If returned results
            only have one element, just return ndarray.
    """

    if len(img_seq.shape) == 3:
        img_seq = np.expand_dims(img_seq, 0)

    seq, h_gt, w_gt, cha = img_seq.shape
    patch_gts = np.zeros((seq, gt_patch_size, gt_patch_size, cha), dtype=np.float32)
    # randomly choose top and left coordinates for lq patch

    for i in range(seq):
        top = random.randint(0, h_gt - gt_patch_size)
        left = random.randint(0, w_gt - gt_patch_size)
        patch_gts[i] = img_seq[i, top:top + gt_patch_size, left:left + gt_patch_size]

    return patch_gts

def raw_random_crop(img, gt_patch_size):
    """random crop. Support Numpy array and Tensor inputs.

    It crops lists of lq and gt images with corresponding locations.

    Args:
        img (list[ndarray] | ndarray | list[Tensor] | Tensor): GT images. Note that all images
            should have the same shape. If the input is an ndarray, it will
            be transformed to a list containing itself.
        gt_patch_size (int): GT patch size.

    Returns:
        list[ndarray] | ndarray: GT bayer data. If returned results
            only have one element, just return ndarray.
    """

    if not isinstance(img, list):
        img = [img]

    # determine input type: Numpy array or Tensor
    input_type = 'Tensor' if torch.is_tensor(img[0]) else 'Numpy'

    if input_type == 'Tensor':
        h_gt, w_gt = img[0].size()[-2:]
    else:
        h_gt, w_gt = img[0].shape[0:2]

    # randomly choose top and left coordinates for lq patch
    top = random.randint(0, h_gt - gt_patch_size)
    left = random.randint(0, w_gt - gt_patch_size)

    if input_type == 'Tensor':
        patch_gts = [v[:, :, top:top + gt_patch_size, left:left + gt_patch_size] for v in img]
    else:
        patch_gts = [v[top:top + gt_patch_size, left:left + gt_patch_size, ...] for v in img]
    if len(patch_gts) == 1:
        patch_gts = patch_gts[0]
    # patch_gts = np.expand_dims(patch_gts, axis=2)
    return patch_gts

def raw_random_mv_crop(img, gt_patch_size, frm_num, mv_mode=0):
    """random move and crop. Support Numpy array and Tensor inputs.

    It crops lists of lq and gt images with corresponding locations.

    Args:
        img (list[ndarray] | ndarray | list[Tensor] | Tensor): GT images. Note that all images
            should have the same shape. If the input is an ndarray, it will
            be transformed to a list containing itself.
        gt_patch_size (int): GT patch size.

    Returns:
        list[ndarray] | ndarray: GT bayer data. If returned results
            only have one element, just return ndarray.
    """

    cha, h_gt, w_gt = img.shape
    mode = mv_mode
    patch_gts = np.zeros((frm_num, cha, gt_patch_size, gt_patch_size), dtype=np.float32)
    x_step, y_step, order_flip_en = get_mv_step(mode)

    # randomly choose top and left coordinates for lq patch
    if x_step > 0:
        left = random.randint(0, w_gt - gt_patch_size - x_step * (frm_num-1))
    else:
        left = random.randint(0 - x_step * (frm_num-1), w_gt - gt_patch_size)

    if y_step > 0:
        top = random.randint(0, h_gt - gt_patch_size - y_step * (frm_num-1))
    else:
        top = random.randint(0 - y_step * (frm_num-1), h_gt - gt_patch_size)

    if  0 == x_step and 0 == y_step:
        patch_gts[:] = img[:, top:top + gt_patch_size, left:left + gt_patch_size]
    else:
        for i in range(frm_num):
            top_i = int(top + y_step * i)
            left_i = int(left + x_step * i)
            if order_flip_en:
                patch_gts[frm_num - 1 - i] = img[:,top_i:top_i + gt_patch_size, left_i:left_i + gt_patch_size]
            else:
                patch_gts[i] = img[:,top_i:top_i + gt_patch_size, left_i:left_i + gt_patch_size]
        if order_flip_en:
            x_step = -x_step
            y_step = -y_step
    # patch_gts = np.expand_dims(patch_gts, axis=2)
    return patch_gts, y_step, x_step

def seq_pre_random_crop(img_ns, img_gt):
    seq, h_gt, w_gt, cha = img_ns.shape
    gt_patch_size = min(h_gt, w_gt)
    left = random.randint(0, w_gt - gt_patch_size)
    top = random.randint(0, h_gt - gt_patch_size)
    img_ns = img_ns[:,top:top+gt_patch_size, left:left+gt_patch_size]
    img_gt = img_gt[top:top+gt_patch_size, left:left+gt_patch_size]

    return img_ns, img_gt

def get_mv_step(mode):
    rand_tmp = random.random()
    if mode == 0:
        x_step = 0
        y_step = 0

        order_flip_en = False
    elif mode == 1:
        x_range = np.linspace(0, 5, 6)
        y_range = np.linspace(0, 5, 6)
        x_step = x_range[random.randint(0, len(x_range)-1)]
        y_step = y_range[random.randint(0, len(y_range)-1)]
        order_flip_en = False
    elif mode == 2:
        x_range = np.linspace(-5, 5, 11)
        y_range = np.linspace(-5, 5, 11)
        x_step = x_range[random.randint(0, len(x_range)-1)]
        y_step = y_range[random.randint(0, len(y_range)-1)]
        order_flip_en = False
    elif mode == 3:
        if rand_tmp < 0.90:
            # determine move step range
            x_range = np.linspace(-5, 5, 11)
            y_range = np.linspace(-5, 5, 11)

        else:
            # x_range = np.array([-40, -30, -20, -10, -9, -8, -7, -6, 6, 7, 8, 9, 10, 20, 30, 40], dtype=np.float32)
            # y_range = np.array([-40, -30, -20, -10, -9, -8, -7, -6, 6, 7, 8, 9, 10, 20, 30, 40], dtype=np.float32)
            x_range = np.array([-10, -9, -8, -7, -6, 6, 7, 8, 9, 10], dtype=np.float32)
            y_range = np.array([-10, -9, -8, -7, -6, 6, 7, 8, 9, 10], dtype=np.float32)
        # x_range = np.array([-40, -30, -20, -10], dtype=np.float32)
        # y_range = np.array([-40, -30, -20, -10, 10, 20, 30, 40], dtype=np.float32)
        # y_range = np.linspace(-max_step, max_step, 2*max_step+1)
        # x_range = np.linspace(-max_step, max_step, 2*max_step+1)
        # y_range = np.linspace(-max_step, max_step, 2*max_step+1)
        # determine move step per frame
        x_step = x_range[random.randint(0, len(x_range)-1)]
        y_step = y_range[random.randint(0, len(y_range)-1)]
        # order_flip_en = rand_tmp < 0.5
        order_flip_en = True
    elif mode == 4:
        if rand_tmp < 0.50:
            x_step = 0
            y_step = 0
        else:
            x_range = np.array([-15, -14, -13, -12, -11, -10, -9, -8, -7, -6, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], dtype=np.float32)
            y_range = np.array([-15, -14, -13, -12, -11, -10, -9, -8, -7, -6, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], dtype=np.float32)
            x_step = x_range[random.randint(0, len(x_range)-1)]
            y_step = y_range[random.randint(0, len(y_range)-1)]
        # order_flip_en = rand_tmp < 0.5
        order_flip_en = True
    elif mode == 5:
        if rand_tmp < 0.15:
            # determine move step range
            x_range = np.linspace(-5, 5, 11)
            y_range = np.linspace(-5, 5, 11)
            x_step = x_range[random.randint(0, len(x_range)-1)]
            y_step = y_range[random.randint(0, len(y_range)-1)]
        elif rand_tmp < 0.70:
            x_step = 0
            y_step = 0
        else:
            # x_range = np.array([-40, -30, -20, -10, -9, -8, -7, -6, 6, 7, 8, 9, 10, 20, 30, 40], dtype=np.float32)
            # y_range = np.array([-40, -30, -20, -10, -9, -8, -7, -6, 6, 7, 8, 9, 10, 20, 30, 40], dtype=np.float32)
            # x_range = np.array([-10, -9, -8, -7, -6, 6, 7, 8, 9, 10], dtype=np.float32)
            # # y_range = np.array([-10, -9, -8, -7, -6, 6, 7, 8, 9, 10], dtype=np.float32)
            # x_range = np.array([-9, -8, -7, -6, 6, 7, 8, 9], dtype=np.float32)
            # y_range = np.array([-9, -8, -7, -6, 6, 7, 8, 9], dtype=np.float32)
            x_range = np.array([-15, -14, -13, -12, -11, -10, -9, -8, -7, -6, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], dtype=np.float32)
            y_range = np.array([-15, -14, -13, -12, -11, -10, -9, -8, -7, -6, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], dtype=np.float32)
            x_step = x_range[random.randint(0, len(x_range)-1)]
            y_step = y_range[random.randint(0, len(y_range)-1)]

        # order_flip_en = rand_tmp < 0.5
        order_flip_en = True
    elif mode == 6:
        if rand_tmp < 0.80:
            x_step = 0
            y_step = 0
        else:
            # x_range = np.array([-40, -30, -20, -10, -9, -8, -7, -6, 6, 7, 8, 9, 10, 20, 30, 40], dtype=np.float32)
            # y_range = np.array([-40, -30, -20, -10, -9, -8, -7, -6, 6, 7, 8, 9, 10, 20, 30, 40], dtype=np.float32)
            x_range = np.array([-15, -14, -13, -12, -11, -10, -9, -8, -7, -6, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], dtype=np.float32)
            y_range = np.array([-15, -14, -13, -12, -11, -10, -9, -8, -7, -6, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], dtype=np.float32)
            x_step = x_range[random.randint(0, len(x_range)-1)]
            y_step = y_range[random.randint(0, len(y_range)-1)]
        order_flip_en = True
    elif mode == 7:
        if rand_tmp < 0.25:
            # determine move step range
            x_range = np.linspace(-5, 5, 11)
            y_range = np.linspace(-5, 5, 11)
            x_step = x_range[random.randint(0, len(x_range)-1)]
            y_step = y_range[random.randint(0, len(y_range)-1)]

        elif rand_tmp < 0.75:
            x_step = 0
            y_step = 0

        else:
            x_range = np.array([-20, -18, -16, -14, -12, -10, -9, -8, -7, -6, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20], dtype=np.float32)
            y_range = np.array([-10, -9, -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=np.float32)
            x_step = x_range[random.randint(0, len(x_range)-1)]
            y_step = y_range[random.randint(0, len(y_range)-1)]

        order_flip_en = True
    elif mode == 8:
        if rand_tmp < 0.15:
            # determine move step range
            x_range = np.linspace(-5, 5, 11)
            y_range = np.linspace(-5, 5, 11)
            x_step = x_range[random.randint(0, len(x_range)-1)]
            y_step = y_range[random.randint(0, len(y_range)-1)]
        elif rand_tmp < 0.75:
            x_step = 0
            y_step = 0
        else:
            x_range = np.array([-20, -18, -16, -14, -12, -10, -9, -8, -7, -6, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20], dtype=np.float32)
            y_range = np.array([-10, -9, -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=np.float32)
            x_step = x_range[random.randint(0, len(x_range)-1)]
            y_step = y_range[random.randint(0, len(y_range)-1)]
        order_flip_en = True
    elif mode == 9:
        if rand_tmp < 0.25:
            # determine move step range
            x_range = np.linspace(-5, 5, 11)
            y_range = np.linspace(-5, 5, 11)
            x_step = x_range[random.randint(0, len(x_range)-1)]
            y_step = y_range[random.randint(0, len(y_range)-1)]
        elif rand_tmp < 0.75:
            x_step = 0
            y_step = 0
        else:
            x_range = np.array([-26, -24, -22, -20, -18, -16, -14, -12, -10, 10, 12, 14, 16, 18, 20, 22, 24, 26], dtype=np.float32)
            y_range = np.array([-16, -14, -12, -10, -9, -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16], dtype=np.float32)
            x_step = x_range[random.randint(0, len(x_range)-1)]
            y_step = y_range[random.randint(0, len(y_range)-1)]
        order_flip_en = True
    elif mode == -1:
        order_flip_en = False
        x_step = 0
        y_step = 0

    return x_step, y_step, order_flip_en
def seq_random_mv_crop(img_ns, img_gt, gt_patch_size, mv_mode=0):
    """random move and crop. Support Numpy array and Tensor inputs.

    It crops lists of lq and gt images with corresponding locations.

    Args:
        img (list[ndarray] | ndarray | list[Tensor] | Tensor): GT images. Note that all images
            should have the same shape. If the input is an ndarray, it will
            be transformed to a list containing itself.
        gt_patch_size (int): GT patch size.

    Returns:
        list[ndarray] | ndarray: GT bayer data. If returned results
            only have one element, just return ndarray.
    """

    seq, h_gt, w_gt, cha = img_ns.shape
    mode = mv_mode
    patch_gts = np.zeros((seq, gt_patch_size, gt_patch_size, cha), dtype=np.float32)
    patch_ns = np.zeros((seq, gt_patch_size, gt_patch_size, cha), dtype=np.float32)

    # randomly choose top and left coordinates for lq patch
    x_step, y_step, order_flip_en = get_mv_step(mode)

        # print('sky sample!')

    if x_step > 0:
        left = random.randint(0, w_gt - gt_patch_size - x_step * (seq-1))
    else:
        left = random.randint(0 - x_step * (seq-1), w_gt - gt_patch_size)

    if y_step > 0:
        top = random.randint(0, h_gt - gt_patch_size - y_step * (seq-1))
    else:
        top = random.randint(0 - y_step * (seq-1), h_gt - gt_patch_size)

    if 0 == x_step and 0 == y_step:
        patch_gts[:] = img_gt[:,top:top + gt_patch_size, top:top + gt_patch_size]
        patch_ns[:] = img_ns[:,top:top + gt_patch_size, top:top + gt_patch_size]
    else:
        for i in range(seq):
            top_i = int(top + y_step * i)
            left_i = int(left + x_step * i)
            pt_gt = img_gt[i, top_i:top_i + gt_patch_size, left_i:left_i + gt_patch_size]
            pt_ns = img_ns[i, top_i:top_i + gt_patch_size, left_i:left_i + gt_patch_size]

            if order_flip_en:
                patch_gts[seq - 1 - i] = pt_gt #img_gt[i, top_i:top_i + gt_patch_size, left_i:left_i + gt_patch_size]
                patch_ns[seq - 1 - i] = pt_ns #img_ns[i, top_i:top_i + gt_patch_size, left_i:left_i + gt_patch_size]
            else:
                patch_gts[i] = pt_gt #img_gt[i, top_i:top_i + gt_patch_size, left_i:left_i + gt_patch_size]
                patch_ns[i] = pt_ns #img_ns[i, top_i:top_i + gt_patch_size, left_i:left_i + gt_patch_size]
        if order_flip_en:
            x_step = -x_step
            y_step = -y_step
    # patch_gts = np.expand_dims(patch_gts, axis=2)
    return patch_gts, patch_ns, y_step, x_step

def add_color(img_seq_gt, img_seq_ns, size_patch, color_ns_set, color_gt_set, color_ns_path, color_gt_path):
    # determine move step per frame
    len_color = len(color_ns_set)  #0~119 color checker, #120~300 others

    # hei_loc = random.randint(0, size_patch - 90)
    # wid_loc = random.randint(0, size_patch - 146)
    # randomly choose top and left coordinates for lq patch
    frm_num, h_gt, w_gt, cha = img_seq_gt.shape
    col_set = [576, 672, 864, 960, 1152, 1248, 1344, 1632, 1728, 2016, 2208]
    for i in range(4):
        # if random.random() < 0.8: #80% add color checker
        #     index_color = random.randint(0, 119)
        # else:
        index_color = random.randint(0, len(col_set) - 1)
        # index_color = ((index_color - 96*(index_color//96))//16) + 96*(index_color//96)
        # index_color = random.randint(864, 864+96)
        color_ns = np.load(osp.join(color_ns_path, color_ns_set[col_set[index_color]]))
        color_gt = np.load(osp.join(color_gt_path, color_gt_set[col_set[index_color]]))
        hei, wid, cha = color_gt.shape
        left = random.randint(0, w_gt//2 - wid)
        top = random.randint(0, h_gt//2 - hei)
        # if i%5 == 0:
        #     left = random.randint(0, w_gt//2 - wid)
        #     top = random.randint(0, h_gt//2 - hei)

        # if i%5 == 1:
        #     left = random.randint(w_gt//2, w_gt - wid)
        #     top = random.randint(0, h_gt//2 - hei)

        # if i%5 == 2:
        #     left = random.randint(0, w_gt//2 - wid)
        #     top = random.randint(h_gt//2, h_gt - hei)

        # if i%5 == 3:
        #     left = random.randint(w_gt//2, w_gt - wid)
        #     top = random.randint(h_gt//2, h_gt - hei)

        # if i%5 == 4:
        #     left = random.randint(w_gt//4, w_gt*3//4 - wid)
        #     top = random.randint(h_gt//4, h_gt*3//4 - hei)

        for j in range(frm_num):
            top_j = int(top)
            left_j = int(left)
            # tmp = img_seq[i, top_i:top_i+h_lc_patch, left_i:left_i+w_lc_patch]
            img_seq_gt[j, top_j:top_j+hei, left_j:left_j+wid] = color_gt
            img_seq_ns[j, top_j:top_j+hei, left_j:left_j+wid] = color_ns[j]

    return img_seq_gt, img_seq_ns

def add_color2(img_seq_gt, size_patch, color_gt_set, color_gt_path):
    # determine move step per frame
    len_color = len(color_gt_set)  #0~119 color checker, #120~300 others

    # hei_loc = random.randint(0, size_patch - 90)
    # wid_loc = random.randint(0, size_patch - 146)
    # randomly choose top and left coordinates for lq patch
    frm_num, h_gt, w_gt, cha = img_seq_gt.shape
    col_set = [576, 672, 864, 960, 1152, 1248, 1344, 1632, 1728, 2016, 2208]
    for i in range(4):
        # if random.random() < 0.8: #80% add color checker
        #     index_color = random.randint(0, 119)
        # else:
        index_color = random.randint(0, len(col_set)-1)
        # index_color = ((index_color - 96*(index_color//96))//16) + 96*(index_color//96)
        # index_color = random.randint(864, 864+96)
        color_gt = np.load(osp.join(color_gt_path, color_gt_set[col_set[index_color]]))
        hei, wid, cha = color_gt.shape
        left = random.randint(0, w_gt//2 - wid)
        top = random.randint(0, h_gt//2 - hei)
        # if i%5 == 0:
        #     left = random.randint(0, w_gt//2 - wid)
        #     top = random.randint(0, h_gt//2 - hei)

        # if i%5 == 1:
        #     left = random.randint(w_gt//2, w_gt - wid)
        #     top = random.randint(0, h_gt//2 - hei)

        # if i%5 == 2:
        #     left = random.randint(0, w_gt//2 - wid)
        #     top = random.randint(h_gt//2, h_gt - hei)

        # if i%5 == 3:
        #     left = random.randint(w_gt//2, w_gt - wid)
        #     top = random.randint(h_gt//2, h_gt - hei)

        # if i%5 == 4:
        #     left = random.randint(w_gt//4, w_gt*3//4 - wid)
        #     top = random.randint(h_gt//4, h_gt*3//4 - hei)

        for j in range(frm_num):
            top_j = int(top)
            left_j = int(left)
            # tmp = img_seq[i, top_i:top_i+h_lc_patch, left_i:left_i+w_lc_patch]
            img_seq_gt[j, top_j:top_j+hei, left_j:left_j+wid] = color_gt

    return img_seq_gt

def add_text(img_seq_gt, img_seq_ns, color_ns_set, color_gt_set, color_ns_path, color_gt_path, num=1):
    # determine move step per frame
    # len_color = len(color_ns_set)  #0~119 color checker, #120~300 others

    # hei_loc = random.randint(0, size_patch - 90)
    # wid_loc = random.randint(0, size_patch - 146)
    # randomly choose top and left coordinates for lq patch
    frm_num, h_gt, w_gt, cha = img_seq_gt.shape
    index_color = np.random.randint(0, len(color_ns_set)-1, num)
    for i in range(num):

        color_ns = np.load(osp.join(color_ns_path, color_ns_set[index_color[i]]))
        color_gt = np.load(osp.join(color_gt_path, color_gt_set[index_color[i]]))
        hei, wid, cha = color_gt.shape

        left = random.randint(0, w_gt - wid)
        top = random.randint(0, h_gt - hei)

        for i in range(frm_num):
            top_i = int(top)
            left_i = int(left)
            # tmp = img_seq[i, top_i:top_i+h_lc_patch, left_i:left_i+w_lc_patch]
            img_seq_gt[i, top_i:top_i+hei, left_i:left_i+wid] = color_gt
            img_seq_ns[i, top_i:top_i+hei, left_i:left_i+wid] = color_ns[i]

    return img_seq_gt, img_seq_ns

def add_text2(img_seq_gt, color_ns_set, color_gt_set, color_ns_path, color_gt_path, num=1):
    # determine move step per frame
    # len_color = len(color_ns_set)  #0~119 color checker, #120~300 others

    # hei_loc = random.randint(0, size_patch - 90)
    # wid_loc = random.randint(0, size_patch - 146)
    # randomly choose top and left coordinates for lq patch
    frm_num, h_gt, w_gt, cha = img_seq_gt.shape
    index_color = np.random.randint(0, len(color_ns_set)-1, num)
    for i in range(num):

        # color_ns = np.load(osp.join(color_ns_path, color_ns_set[index_color[i]]))
        color_gt = np.load(osp.join(color_gt_path, color_gt_set[index_color[i]]))
        hei, wid, cha = color_gt.shape

        left = random.randint(0, w_gt - wid)
        top = random.randint(0, h_gt - hei)

        for i in range(frm_num):
            top_i = int(top)
            left_i = int(left)
            # tmp = img_seq[i, top_i:top_i+h_lc_patch, left_i:left_i+w_lc_patch]
            img_seq_gt[i, top_i:top_i+hei, left_i:left_i+wid] = color_gt
            # img_seq_ns[i, top_i:top_i+hei, left_i:left_i+wid] = color_ns[i]

    return img_seq_gt

def add_local_mv(img_seq_gt, img_seq_ns, size_patch):
    num_loc = 5
    size_loc = 32
    max_step = 20
    min_step = 1
    x_range_neg = np.linspace(-max_step, -min_step, max_step-min_step+1)
    x_range_pos = np.linspace(min_step, max_step, max_step-min_step+1)
    x_range = np.concatenate((x_range_neg, x_range_pos), 0)
    y_range = x_range
    frm_num, h_gt, w_gt, cha = img_seq_gt.shape

    # determine move step per frame
    x_step = x_range[random.randint(0, len(x_range)-1)]
    y_step = y_range[random.randint(0, len(y_range)-1)]
    for j in range(num_loc):
        hei_loc = random.randint(0, size_patch - size_loc)
        wid_loc = random.randint(0, size_patch - size_loc)

        # randomly choose top and left coordinates for lq patch
        if x_step > 0:
            left = random.randint(0, w_gt - size_loc - x_step * (frm_num-1))
        else:
            left = random.randint(0 - x_step * (frm_num-1), w_gt - size_loc)

        if y_step > 0:
            top = random.randint(0, h_gt - size_loc - y_step * (frm_num-1))
        else:
            top = random.randint(0 - y_step * (frm_num-1), h_gt - size_loc)

        for i in range(frm_num):
            top_i = int(top + y_step * i)
            left_i = int(left + x_step * i)
            # tmp = img_seq[i, top_i:top_i+h_lc_patch, left_i:left_i+w_lc_patch]
            if j == 9:
                img_seq_gt[i, top_i:top_i+size_loc, left_i:left_i+size_loc] = 65535 #np.where(local_mp > 0, local_mp, tmp) #
                img_seq_ns[i, top_i:top_i+size_loc, left_i:left_i+size_loc] = 65535
            else:
                img_seq_gt[i, top_i:top_i+size_loc, left_i:left_i+size_loc] = img_seq_gt[i, hei_loc:hei_loc+size_loc, wid_loc:wid_loc+size_loc] #np.where(local_mp > 0, local_mp, tmp) #
                img_seq_ns[i, top_i:top_i+size_loc, left_i:left_i+size_loc] = img_seq_ns[i, hei_loc:hei_loc+size_loc, wid_loc:wid_loc+size_loc]
    return img_seq_gt, img_seq_ns

def add_local_mv2(img_seq_gt, size_patch):
    num_loc = 5
    size_loc = 32
    max_step = 20
    min_step = 1
    x_range_neg = np.linspace(-max_step, -min_step, max_step-min_step+1)
    x_range_pos = np.linspace(min_step, max_step, max_step-min_step+1)
    x_range = np.concatenate((x_range_neg, x_range_pos), 0)
    y_range = x_range
    frm_num, h_gt, w_gt, cha = img_seq_gt.shape

    # determine move step per frame
    x_step = x_range[random.randint(0, len(x_range)-1)]
    y_step = y_range[random.randint(0, len(y_range)-1)]
    for j in range(num_loc):
        hei_loc = random.randint(0, size_patch - size_loc)
        wid_loc = random.randint(0, size_patch - size_loc)

        # randomly choose top and left coordinates for lq patch
        if x_step > 0:
            left = random.randint(0, w_gt - size_loc - x_step * (frm_num-1))
        else:
            left = random.randint(0 - x_step * (frm_num-1), w_gt - size_loc)

        if y_step > 0:
            top = random.randint(0, h_gt - size_loc - y_step * (frm_num-1))
        else:
            top = random.randint(0 - y_step * (frm_num-1), h_gt - size_loc)

        for i in range(frm_num):
            top_i = int(top + y_step * i)
            left_i = int(left + x_step * i)
            # tmp = img_seq[i, top_i:top_i+h_lc_patch, left_i:left_i+w_lc_patch]
            if j == 9:
                img_seq_gt[i, top_i:top_i+size_loc, left_i:left_i+size_loc] = 65535 #np.where(local_mp > 0, local_mp, tmp) #
                # img_seq_ns[i, top_i:top_i+size_loc, left_i:left_i+size_loc] = 65535
            else:
                img_seq_gt[i, top_i:top_i+size_loc, left_i:left_i+size_loc] = img_seq_gt[i, hei_loc:hei_loc+size_loc, wid_loc:wid_loc+size_loc] #np.where(local_mp > 0, local_mp, tmp) #
                # img_seq_ns[i, top_i:top_i+size_loc, left_i:left_i+size_loc] = img_seq_ns[i, hei_loc:hei_loc+size_loc, wid_loc:wid_loc+size_loc]
    return img_seq_gt

def enhance_sat(raw_gt, gain=[1,6], black_level=-4095, white_level=4095):
    blk_rgb_a = np.concatenate((raw_gt[0:2], np.expand_dims(raw_gt[3],0)), 0)
    blk_rgb_b = np.concatenate((np.expand_dims(raw_gt[0],0), raw_gt[2:]), 0)

    blk_hsv_a = rgb2hsv(blk_rgb_a.transpose(1,2,0)/white_level)
    blk_hsv_b = rgb2hsv(blk_rgb_b.transpose(1,2,0)/white_level)

    gain_cur = random.random()* (gain[1]-gain[0]) + gain[0]

    blk_hsv_a[:,:,1] = blk_hsv_a[:,:,1] * gain_cur
    blk_hsv_b[:,:,1] = blk_hsv_b[:,:,1] * gain_cur

    blk_rgb_a_e = np.clip(np.floor(hsv2rgb(blk_hsv_a) * white_level + 0.5), black_level, white_level)
    blk_rgb_b_e = np.clip(np.floor(hsv2rgb(blk_hsv_b) * white_level + 0.5), black_level, white_level)

    raw_gt[0] = blk_rgb_a_e[:,:,0]
    raw_gt[1] = blk_rgb_a_e[:,:,1]
    raw_gt[2] = blk_rgb_b_e[:,:,1]
    raw_gt[3] = blk_rgb_b_e[:,:,2]

    return raw_gt

def enhance_detail_raw(raw_gt, detail_strength=[0.8, 1.5], white_level=4095, sigma=1.2, decline_ratio = 0.3):
    if random.random() < decline_ratio:
        raw_float = raw_gt.astype(np.float32) / float(white_level)
        strength_cur = random.uniform(detail_strength[0], detail_strength[1])
        # strength_cur = 1.5

        if abs(strength_cur - 1.0) < 1e-4:
            return raw_gt

        enhanced_float = np.zeros_like(raw_float)
        for c in range(4):
            channel = raw_float[c]
            low_freq = gaussian_filter(channel, sigma=sigma)
            high_freq = channel - low_freq
            enhanced_channel = low_freq + (high_freq * strength_cur)
            enhanced_float[c] = enhanced_channel
        enhanced_final = np.clip(np.floor(enhanced_float * white_level + 0.5), 0, white_level).astype(raw_gt.dtype)
    else:
        enhanced_final = raw_gt

    return enhanced_final.astype(raw_gt.dtype)

def add_local_mv_patch(img_gt, patch_folder, patch_set, localmv_ratio, patch_num):

    addback_map = np.copy(img_gt)*0

    if random.random() > localmv_ratio:
        return img_gt, addback_map
    frm_num, cha, h_gt, w_gt = img_gt.shape

    max_step = 60
    min_step = 1
    x_range_neg = np.linspace(-max_step, -min_step, max_step-min_step+1)
    x_range_pos = np.linspace(min_step, max_step, max_step-min_step+1)
    x_range = np.concatenate((x_range_neg, x_range_pos), 0)
    y_range = x_range

    # determine move step per frame
    x_step = x_range[random.randint(0, len(x_range)-1)]
    y_step = y_range[random.randint(0, len(y_range)-1)]

    for i in range(patch_num):
        patch_local = np.load(osp.join(patch_folder, patch_set[random.randint(0, len(patch_set)-1)])).astype('float32')
        addback_map_tmp = np.zeros((patch_num, frm_num, cha, h_gt, w_gt), dtype='float32')
        cha_p, h_p, w_p = patch_local.shape
        patch_gain = (random.random() * 5 + 1)

        # randomly choose top and left coordinates for lq patch
        if x_step > 0:
            left = random.randint(0, max(w_gt - w_p - x_step * (frm_num-1), 0))
        else:
            left = random.randint(min(0 - x_step * (frm_num-1),w_gt - w_p - 1), w_gt - w_p - 1)

        if y_step > 0:
            top = random.randint(0, max(h_gt - h_p - y_step * (frm_num-1), 0))
        else:
            top = random.randint(min(0 - y_step * (frm_num-1),h_gt - h_p - 1), h_gt - h_p - 1)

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

            img_gt[j, :, top_j:top_j+h_p, left_j:left_j+w_p] = np.clip(patch_local*patch_gain, 0, 4095)
            addback_map_tmp[i][j] = np.clip(addback_map_tmp[i][max(j-1, 0)] - 0.1, 0, 1)
            addback_map_tmp[i][j, :, top_j:top_j+h_p, left_j:left_j+w_p] = 1.0
            # FIXED: When new block overlaps with old position, use new block's fresh value
            # Instead of np.maximum(addback_map, addback_map_tmp[i]) which keeps old higher values
            # new_block_pos = addback_map_tmp[i][j] > 0
            # addback_map = np.where(new_block_pos, addback_map_tmp[i][j], addback_map)
    # addback_map[np.where(addback_map > 0.50)] = 0

    return img_gt, addback_map_tmp

def add_local_mv_patch_fix(img_gt, patch_folder, patch_set, localmv_ratio, patch_num, add_patch_idx):

    addback_map = np.copy(img_gt)*0

    if random.random() > localmv_ratio:
        return img_gt, addback_map
    frm_num, cha, h_gt, w_gt = img_gt.shape

    max_step = 30
    min_step = 1
    x_range_neg = np.linspace(-max_step, -min_step, max_step-min_step+1)
    x_range_pos = np.linspace(min_step, max_step, max_step-min_step+1)
    x_range = np.concatenate((x_range_neg, x_range_pos), 0)
    y_range = x_range

    # determine move step per frame
    x_step = x_range[random.randint(0, len(x_range)-1)]
    y_step = y_range[random.randint(0, len(y_range)-1)]

    for i in range(patch_num):
        patch_local = np.load(osp.join(patch_folder, patch_set[random.randint(0, len(patch_set)-1)])).astype('float32')
        addback_map_tmp = np.zeros((patch_num, frm_num, cha, h_gt, w_gt), dtype='float32')
        cha_p, h_p, w_p = patch_local.shape
        # if random.random() < 0.5:
        #     patch_gain = random.random()
        # else:
        #     patch_gain = random.random()*5+1
        patch_gain = (random.random() * 5 + 1)

        # randomly choose top and left coordinates for lq patch
        # if x_step > 0:
        #     left_j = random.randint(0, max(w_gt - w_p - x_step * (frm_num-1), 0))
        # else:
        #     left_j = random.randint(min(0 - x_step * (frm_num-1),w_gt - w_p - 1), w_gt - w_p - 1)

        # if y_step > 0:
        #     top_j = random.randint(0, max(h_gt - h_p - y_step * (frm_num-1), 0))
        # else:
        #     top_j = random.randint(min(0 - y_step * (frm_num-1),h_gt - h_p - 1), h_gt - h_p - 1)

        # randomly choose top and left coordinates for lq patch
        left_j = random.randint(0, max(w_gt - w_p, 0))
        top_j = random.randint(0, max(h_gt - h_p, 0))

        for j in range(add_patch_idx, frm_num):
            top_j = int(top_j + y_step)
            left_j = int(left_j + x_step)
            if left_j < 0 or left_j > w_gt - w_p - 1:
                x_step = -x_step
                left_j = int(left_j + x_step)
            if top_j < 0 or top_j > h_gt - h_p - 1:
                y_step = -y_step
                top_j = int(top_j + y_step)

            # 确保在有效范围内
            left_j = max(0, min(left_j, w_gt - w_p - 1))
            top_j = max(0, min(top_j, h_gt - h_p - 1))

            img_gt[j, :, top_j:top_j+h_p, left_j:left_j+w_p] = np.clip(patch_local*patch_gain, 0, 4095)

            # 第0帧设置为初始值0.5，后续帧递减
            addback_map_tmp[i][j] = np.clip(addback_map_tmp[i][j-1] - 0.1, 0, 1)
            addback_map_tmp[i][j, :, top_j:top_j+h_p, left_j:left_j+w_p] = 0.5
    addback_map_tmp[np.where(addback_map_tmp > 0.40)] = 0

    # squeeze移除patch_num维度，因为patch_num=1，返回4维 (frm_num, cha, h, w)
    addback_map = addback_map_tmp.squeeze(0)

    return img_gt, addback_map

def add_local_mv_patch_nmap(img_gt, patch_folder, patch_set, localmv_ratio,
                            patch_num, add_patch_idx, detail_map=None):

    if detail_map is not None:
        if detail_map.shape[0] != img_gt.shape[0] or detail_map.shape[-2:] != img_gt.shape[-2:]:
            raise ValueError(
                f'LocalMV GT/map shape mismatch: {img_gt.shape} vs {detail_map.shape}')

    if random.random() > localmv_ratio:
        return img_gt, detail_map
    frm_num, cha, h_gt, w_gt = img_gt.shape

    max_step = 30
    min_step = 1
    x_range_neg = np.linspace(-max_step, -min_step, max_step-min_step+1)
    x_range_pos = np.linspace(min_step, max_step, max_step-min_step+1)
    x_range = np.concatenate((x_range_neg, x_range_pos), 0)
    y_range = x_range

    # determine move step per frame
    x_step = x_range[random.randint(0, len(x_range)-1)]
    y_step = y_range[random.randint(0, len(y_range)-1)]

    for i in range(patch_num):
        patch_local = np.load(osp.join(patch_folder, patch_set[random.randint(0, len(patch_set)-1)])).astype('float32')
        cha_p, h_p, w_p = patch_local.shape

        if random.random() < 0.5:
            patch_gain = random.random()
        else:
            patch_gain = random.random()*5+1

        left_j = random.randint(0, max(w_gt - w_p, 0))
        top_j = random.randint(0, max(h_gt - h_p, 0))

        for j in range(add_patch_idx, frm_num):
            top_j = int(top_j + y_step)
            left_j = int(left_j + x_step)
            if left_j < 0 or left_j > w_gt - w_p - 1:
                x_step = -x_step
                left_j = int(left_j + x_step)
            if top_j < 0 or top_j > h_gt - h_p - 1:
                y_step = -y_step
                top_j = int(top_j + y_step)

            # 确保在有效范围内
            left_j = max(0, min(left_j, w_gt - w_p - 1))
            top_j = max(0, min(top_j, h_gt - h_p - 1))

            img_gt[j, :, top_j:top_j+h_p, left_j:left_j+w_p] = np.clip(patch_local*patch_gain, 0, 4095)
            if detail_map is not None:
                detail_map[j, :, top_j:top_j+h_p, left_j:left_j+w_p] = 0

    return img_gt, detail_map

def augment(imgs, hflip=True, rotation=True, flows=None, return_status=False):
    """Augment: horizontal flips OR rotate (0, 90, 180, 270 degrees).

    We use vertical flip and transpose for rotation implementation.
    All the images in the list use the same augmentation.

    Args:
        imgs (list[ndarray] | ndarray): Images to be augmented. If the input
            is an ndarray, it will be transformed to a list.
        hflip (bool): Horizontal flip. Default: True.
        rotation (bool): Ratotation. Default: True.
        flows (list[ndarray]: Flows to be augmented. If the input is an
            ndarray, it will be transformed to a list.
            Dimension is (h, w, 2). Default: None.
        return_status (bool): Return the status of flip and rotation.
            Default: False.

    Returns:
        list[ndarray] | ndarray: Augmented images and flows. If returned
            results only have one element, just return ndarray.

    """
    hflip = hflip and random.random() < 0.5
    vflip = rotation and random.random() < 0.5
    rot90 = rotation and random.random() < 0.5

    def _augment(img):
        if hflip:  # horizontal
            for i in range(img.shape[0]):
                img[i] = cv2.flip(img[i], 1)
        if vflip:  # vertical
            for i in range(img.shape[0]):
                img[i] = cv2.flip(img[i], 0)
        if rot90:
            img = img.transpose(0, 2, 1)
        return img

    imgs = _augment(imgs)

    return imgs
def seq_augment(imgs_gt, imgs_ns,  hflip=True, rotation=True, flows=None, return_status=False):
    """Augment: horizontal flips OR rotate (0, 90, 180, 270 degrees).

    We use vertical flip and transpose for rotation implementation.
    All the images in the list use the same augmentation.

    Args:
        imgs (list[ndarray] | ndarray): Images to be augmented. If the input
            is an ndarray, it will be transformed to a list.
        hflip (bool): Horizontal flip. Default: True.
        rotation (bool): Ratotation. Default: True.
        flows (list[ndarray]: Flows to be augmented. If the input is an
            ndarray, it will be transformed to a list.
            Dimension is (h, w, 2). Default: None.
        return_status (bool): Return the status of flip and rotation.
            Default: False.

    Returns:
        list[ndarray] | ndarray: Augmented images and flows. If returned
            results only have one element, just return ndarray.

    """
    hflip = hflip and random.random() < 0.5
    vflip = rotation and random.random() < 0.5
    rot90 = rotation and random.random() < 0.5
    seq, hei, wid, cha = imgs_ns.shape
    def _augment(imgs_gt, imgs_ns):
        if hflip:  # horizontal
            for i in range(seq):

                imgs_ns[i] = cv2.flip(imgs_ns[i], 1)
            imgs_gt = cv2.flip(imgs_gt, 1)
        if vflip:  # vertical
            for i in range(seq):

                imgs_ns[i] = cv2.flip(imgs_ns[i], 0)
            imgs_gt = cv2.flip(imgs_gt, 0)
        if rot90:
            for i in range(seq):

                imgs_ns[i] = imgs_ns[i].transpose(1, 0, 2)
            imgs_gt = imgs_gt.transpose(1, 0, 2)
        return imgs_gt, imgs_ns

    def _augment_channel(raw_gt, raw_ns):   # (N, C, H, W)
        if hflip:
            raw_gt = np.flip(raw_gt, axis=3)
            raw_ns = np.flip(raw_ns, axis=3)

        # -------- Vertical Flip (上下翻转) --------
        if vflip:
            raw_gt = np.flip(raw_gt, axis=2)
            raw_ns = np.flip(raw_ns, axis=2)

        # -------- 90° Rotate (H <-> W) --------
        if rot90:
            raw_gt = raw_gt.transpose(0, 1, 3, 2)
            raw_ns = raw_ns.transpose(0, 1, 3, 2)

        return imgs_gt, imgs_ns

    # imgs_gt, imgs_ns = _augment(imgs_gt, imgs_ns)
    imgs_gt, imgs_ns = _augment_channel(imgs_gt, imgs_ns)

    return imgs_gt, imgs_ns

def img_rotate(img, angle, center=None, scale=1.0):
    """Rotate image.

    Args:
        img (ndarray): Image to be rotated.
        angle (float): Rotation angle in degrees. Positive values mean
            counter-clockwise rotation.
        center (tuple[int]): Rotation center. If the center is None,
            initialize it as the center of the image. Default: None.
        scale (float): Isotropic scale factor. Default: 1.0.
    """
    (h, w) = img.shape[:2]

    if center is None:
        center = (w // 2, h // 2)

    matrix = cv2.getRotationMatrix2D(center, angle, scale)
    rotated_img = cv2.warpAffine(img, matrix, (w, h))
    return rotated_img
