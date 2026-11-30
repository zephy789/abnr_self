import random
import numpy as np
from data.transforms import raw_random_crop
import cv2
from os import path as osp

def inverse_wbg(rggb):
    ##IMX623 WBG lut:
    # color_temp  r_gain  b_gain
    # 2300        1.0528 0.2418
    # 2800        0.8615 0.3186
    # 4150        0.6241 0.4700
    # 5000        0.5573 0.5619
    # 6500        0.4893 0.6676
    # 7500        0.4586 0.7380
    ##Register  R_Gain 460  B_Gain 458 (12bits, 4bits integer)
    ##real r gain = (R_Gain /256) * r_gain
    tempe_color = random.randint(2300, 10000)
    bank_wbg = 1/np.array([[1.12761, 0.339783],
                         [0.900045, 0.393437],
                         [0.658048, 0.511788],
                         [0.582024,  0.56833],
                         [0.511038, 0.659668],
                         [0.48177, 0.706033],
                         [0.445465, 0.811942]], dtype=np.float32)
    temp_col_lut = np.array([2300, 2800, 4000, 5000, 6500, 7500, 10000], dtype=np.float32)

    wb_gain = sample_wbg(bank_wbg, tempe_color, temp_col_lut)

    # try enlight
    # if random.random() < 0.3:
    #     rggb = rggb * 4
    #rggb_tmp = rggb.copy()
    #rggb_tmp[np.where(rggb_tmp > 0)] = 0
    rggb[:,0,:,:] = rggb[:,0,:,:]/wb_gain[0] #R
    rggb[:,3,:,:] = rggb[:,3,:,:]/wb_gain[1] #B

    # random change R and B ratio
    # if random.random() < 0.5:
    #     b_ratio = random.random()*4
    #     r_ratio = random.random()*4
    #     rggb[:,:,3] = rggb[:,:,3] * b_ratio * b_ratio
    #     rggb[:,:,0] = rggb[:,:,0] * r_ratio * r_ratio
    # rggb = np.clip(np.floor(rggb+0.5), 0, np.max(rggb))# + rggb_tmp
    wb_gain_ = np.ones((1,4,1,1), dtype='float32')
    wb_gain_[:,0] = wb_gain[0]
    wb_gain_[:,3] = wb_gain[1]

    return rggb, wb_gain_

def add_defective_pixel(img_lq, img_gt, dp_num, add_times):
    seq, cha, hei, wid = img_lq.shape
    for j in range(add_times):
        hei_ps = random.sample(range(0, hei), dp_num)
        wid_ps = random.sample(range(0, wid), dp_num)
        for i in range(dp_num):
            tmp = random.random()
            if tmp < 0.25:
                img_lq[:, 0, hei_ps[i], wid_ps[i]] = 1
                img_gt[:, 0, hei_ps[i], wid_ps[i]] = 1
            elif tmp < 0.5:
                img_lq[:, 1, hei_ps[i], wid_ps[i]] = 1
                img_gt[:, 1, hei_ps[i], wid_ps[i]] = 1
            elif tmp < 0.75:
                img_lq[:, 2, hei_ps[i], wid_ps[i]] = 1
                img_gt[:, 2, hei_ps[i], wid_ps[i]] = 1
            else:
                img_lq[:, 3, hei_ps[i], wid_ps[i]] = 1
                img_gt[:, 3, hei_ps[i], wid_ps[i]] = 1
    return img_lq, img_gt

def add_defective_pixel_lq(img_lq, dp_num, add_times):
    seq, cha, hei, wid = img_lq.shape
    for j in range(add_times):
        for f in range(seq):
            hei_ps = random.sample(range(0, hei), dp_num)
            wid_ps = random.sample(range(0, wid), dp_num)
            for i in range(dp_num):
                tmp = random.random()
                if tmp < 0.25:
                    img_lq[f, 0, hei_ps[i], wid_ps[i]] = 1
                elif tmp < 0.5:
                    img_lq[f, 1, hei_ps[i], wid_ps[i]] = 1
                elif tmp < 0.75:
                    img_lq[f, 2, hei_ps[i], wid_ps[i]] = 1
                else:
                    img_lq[f, 3, hei_ps[i], wid_ps[i]] = 1
    return img_lq

def add_hf_random(arr_hf, arr_ori, num):
    hei, wid, cha = arr_ori.shape
    seq, hei_hf, wid_hf, cha = arr_hf.shape
    # arr_sel = np.zeros((num, hei_hf, wid_hf, cha), dtype=np.float32)
    mean_ori = np.mean(arr_ori)

    no_sel = [i % seq for i in random.sample(range(0, seq * 2), num)] if num > seq else random.sample(range(0, seq), num)
    hei_ps = [i % (hei-hei_hf) for i in random.sample(range(0, (hei-hei_hf) * 2), num)] if num > (hei-hei_hf) else random.sample(range(0, hei-hei_hf), num)
    wid_ps = [i % (wid-wid_hf) for i in random.sample(range(0, (wid-wid_hf) * 2), num)] if num > (wid-wid_hf) else random.sample(range(0, wid-wid_hf), num)
    hf_gain = random.random()*20 + 5

    for i in range(num):
        arr_ori[hei_ps[i]:hei_ps[i]+hei_hf, wid_ps[i]:wid_ps[i]+wid_hf] = arr_hf[no_sel[i]]*hf_gain
    return arr_ori

def enhance(rggb, ratio):

    if random.random() >= ratio:
        return rggb
    sat_enhance_en = False
    rggb = rggb**(1/2.2)

    if sat_enhance_en:
        hei, wid, cha = rggb.shape
        rgb = np.zeros((hei, wid, 3), dtype=np.float32)
        rgb[:,:,0] = rggb[:,:,0]
        rgb[:,:,1] = (rggb[:,:,1] + rggb[:,:,2])/2
        rgb[:,:,2] = rggb[:,:,3]
        rgb = np.clip(rgb, 0, 1)
        #sat enhance
        increment = 25/100

        max_rgb = np.max(rgb, axis=2)
        min_rgb = np.min(rgb, axis=2)
        rgb_out = np.copy(rgb)

        delta = max_rgb - min_rgb
        value = max_rgb + min_rgb

        L = value/2

        flag_arr = np.copy(L)*0
        flag_arr[np.where(L < 0.5)] = 1
        S_a = (delta * flag_arr) / (value*flag_arr)
        flag_arr = np.copy(L)*0
        flag_arr[np.where(L >= 0.5)] = 1
        S_b = (delta * flag_arr) / (2 - value*flag_arr)
        S = np.nan_to_num(S_a)+np.nan_to_num(S_b)
        S[np.where(L >= 1)] = 0

        if increment >= 0:
            flag_arr = np.copy(S)*0
            flag_arr[np.where((S + increment) >=1)] = 1
            alpha_a = flag_arr * S
            flag_arr = np.copy(S)*0
            flag_arr[np.where((S + increment) <1)] = 1
            alpha_b = flag_arr * (1-increment)
            alpha = np.nan_to_num(alpha_a)+np.nan_to_num(alpha_b)
            alpha = 1/alpha -1
            rggb[:,:,0] = rggb[:,:,0] + (rggb[:,:,0] - L)*alpha
            rggb[:,:,1] = rggb[:,:,1] + (rggb[:,:,1] - L)*alpha
            rggb[:,:,2] = rggb[:,:,2] + (rggb[:,:,2] - L)*alpha
            rggb[:,:,3] = rggb[:,:,3] + (rggb[:,:,3] - L)*alpha
        else:
            alpha = increment
            rggb[:,:,0] = L + (rggb[:,:,0] - L)*alpha
            rggb[:,:,1] = L + (rggb[:,:,1] - L)*alpha
            rggb[:,:,2] = L + (rggb[:,:,2] - L)*alpha
            rggb[:,:,3] = L + (rggb[:,:,3] - L)*alpha

    if 0:
        dgain = 1
        cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/rgb.bmp', np.clip(((rgb * dgain)**0.45) * 255, 0, 255)[:,:,::-1])
        rgb[:,:,0] = rggb[:,:,0]
        rgb[:,:,1] = (rggb[:,:,1] + rggb[:,:,2])/2
        rgb[:,:,2] = rggb[:,:,3]
        cv2.imwrite('/home/b0250/01_code/Oritek-master/dump/rgb_enhance.bmp', np.clip(((rgb * dgain)**0.45) * 255, 0, 255)[:,:,::-1])
    return rggb

def sample_wbg(bank_wbg, temp_color, temp_col_lut):

    size_lut = len(temp_col_lut)
    anchor0 = 0
    anchor1 = 0
    for i in range(size_lut-1):
        if temp_color < temp_col_lut[i+1]:
            anchor0 = i
            anchor1 = i+1
            break
        else:
            continue

    if temp_color == temp_col_lut[size_lut-1]:
        anchor1 = size_lut-1
        anchor0 = size_lut-2

    alpha = (temp_color - temp_col_lut[anchor0])/(temp_col_lut[anchor1] - temp_col_lut[anchor0])

    wbg0 = bank_wbg[anchor0]
    wbg1 = bank_wbg[anchor1]
    wbg_bld = alpha * wbg1 + wbg0 *(1-alpha)
    return wbg_bld

def pre_gen_gau(size, gau_std):
    hei_un, wid_un = size[0]
    ns_gau_bak = np.zeros((hei_un//2, wid_un//2, 4, 64)).astype(np.float32)
    # std = np.array([6,6,6,6], dtype=np.float32) #RGGB
    for i in range(64):
        for j in range(4):
            ns_gau_bak[:,:,j,i] = np.round(np.random.normal(loc=0, scale=gau_std[j], size=(hei_un//2, wid_un//2)).astype(np.float32))
        print(i)
    return ns_gau_bak

def pre_read_gau(file_path, hei=1552, wid=1936, frm_num=64):
    raw = np.fromfile(file_path, dtype='uint16')
    rggb = raw.reshape(frm_num, hei, wid).astype(np.float32)
    ns_gau_bak = np.zeros((hei//2, wid//2, 4, frm_num)).astype(np.float32)
    for i in range(frm_num):
        ns_gau_bak[:,:,0,i] = rggb[i, 0::2,0::2]
        ns_gau_bak[:,:,1,i] = rggb[i, 0::2,1::2]
        ns_gau_bak[:,:,2,i] = rggb[i, 1::2,0::2]
        ns_gau_bak[:,:,3,i] = rggb[i, 1::2,1::2]
    return ns_gau_bak

def prepare_gau_ns_bl(file_path, file_list, frm_num, patch_size):
    len_list = len(file_list)
    idx_npy = random.randint(0, len_list-1)
    raw_ns = np.load(osp.join(file_path, file_list[idx_npy])).astype('float32')
    seq, cha, hei, wid = raw_ns.shape
    sel_gau = np.zeros((frm_num, cha, patch_size, patch_size),dtype=np.float32)
    # 如果frm_num大于seq，则重复采样
    # if frm_num > seq:
    #     idx_list = [i % seq for i in random.sample(range(0, seq * 3), frm_num)]
    # else:
    #     idx_list = random.sample(range(0, seq), frm_num)
    idx_list = [random.randint(0, seq-1) for _ in range(frm_num)]

    sel_gau_mean = np.mean(sel_gau, axis=0, keepdims=True)
    left = random.randint(0, wid - patch_size -1)
    top = random.randint(0, hei - patch_size -1)
    for i in range(frm_num):
        # left = random.randint(0, wid - patch_size -1)
        # top = random.randint(0, hei - patch_size -1)
        sel_gau[i,:] = raw_ns[idx_list[i],:,top:top+patch_size, left:left+patch_size]
        # sel_gau[i,:] = sel_gau[i,:] - sel_gau_mean[0,:] - np.mean(sel_gau[i,:])

    return sel_gau

def prepare_gau_ns(file_path, file_list, frm_num, patch_size):
    len_list = len(file_list)
    idx_npy = random.randint(0, len_list-1)
    raw_ns = np.load(osp.join(file_path, file_list[idx_npy])).astype('float32')
    seq, cha, hei, wid = raw_ns.shape
    sel_gau = np.zeros((frm_num, cha, patch_size, patch_size),dtype=np.float32)
    # 如果frm_num大于seq，则重复采样
    # if frm_num > seq:
    #     idx_list = [i % seq for i in random.sample(range(0, seq * 3), frm_num)]
    # else:
    #     idx_list = random.sample(range(0, seq), frm_num)
    idx_list = [random.randint(0, seq-1) for _ in range(frm_num)]

    sel_gau_mean = np.mean(sel_gau, axis=0, keepdims=True)
    for i in range(frm_num):
        left = random.randint(0, wid - patch_size -1)
        top = random.randint(0, hei - patch_size -1)
        sel_gau[i,:] = raw_ns[idx_list[i],:,top:top+patch_size, left:left+patch_size]
        sel_gau[i,:] = sel_gau[i,:] - sel_gau_mean[0,:] - np.mean(sel_gau[i,:])

    return sel_gau

def sel_gau_random(ns_gau_bak, frm_num=1):
    hei, wid, cha, seq = ns_gau_bak.shape
    sel_gau = np.zeros((frm_num, hei, wid, cha),dtype=np.float32)
    idx_list = [i % seq for i in random.sample(range(0, seq * 2), frm_num)] if frm_num > seq else random.sample(range(0, seq), frm_num)
    for i in range(frm_num):
        sel_gau[i,:,:,:] = ns_gau_bak[:,:,:,idx_list[i]]
    if frm_num == 1:
        return sel_gau[0]
    return sel_gau

def sel_ns_random(ns_gau_bak, frm_num=1):
    seq, hei, wid, cha = ns_gau_bak.shape
    sel_gau = np.zeros((frm_num, hei, wid, cha),dtype=np.float32)
    idx_list = [i % seq for i in random.sample(range(0, seq * 2), frm_num)] if frm_num > seq else random.sample(range(0, seq), frm_num)
    for i in range(frm_num):
        sel_gau[i] = ns_gau_bak[idx_list[i]]
    if frm_num == 1:
        return sel_gau[0]
    return sel_gau

def gen_gau_ns(size_raw, size_patch):
    ns_gau = np.zeros((size_raw[0]//2, size_raw[1]//2, 4)).astype(np.float32)
    std = np.array([6,6,6,6], dtype=np.float32) #RGGB
    for i in range(4):
        ns_gau[:,:,i] = np.round(np.random.normal(loc=0, scale=std[i], size=(size_raw[0]//2, size_raw[1]//2))).astype(np.float32)
    ns_gau = raw_random_crop(ns_gau, size_patch)
    return ns_gau

def gaussianblur(patch_ori, kernelsize = 5, bld_ratio = 0.5, enable = True):
    if enable:
        patch_lq = np.copy(patch_ori)
        patch_lq[:,:,0] = cv2.GaussianBlur(patch_ori[:,:,0], (kernelsize,kernelsize), 0)
        patch_lq[:,:,1] = cv2.GaussianBlur(patch_ori[:,:,1], (kernelsize,kernelsize), 0)
        patch_lq[:,:,2] = cv2.GaussianBlur(patch_ori[:,:,2], (kernelsize,kernelsize), 0)
        patch_lq[:,:,3] = cv2.GaussianBlur(patch_ori[:,:,3], (kernelsize,kernelsize), 0)
        out = patch_lq * bld_ratio + patch_ori * (1-bld_ratio)
    else:
        out = patch_ori

    return out

def bright_decline_glb(patch_ori, max_level, min_level, decline_ratio):
    decline_en = True
    scale = 1
    if decline_en:
        if random.random() < decline_ratio: #30% 0.001
            target_hi =  max_level
            target_lo = min_level

            mean_raw = np.mean(patch_ori)
            # mean_phot_ori = mean_raw/again
            # print(np.mean(mean_phot_ori))
            mean_phot_cur = random.random() * (target_hi - target_lo) + target_lo
            if mean_phot_cur < 0.00001 or mean_raw < mean_phot_cur:
                scale = 1
            else:
                scale = mean_raw / mean_phot_cur
        else:
            scale = 1

        patch_ori = patch_ori/scale
    # print('final photon range ', np.mean(patch_ori))
    # out = np.floor(patch_ori * white_level + 0.5)
    return patch_ori

def bright_decline_v1(patch_ori, max_level, min_level, decline_ratio,
                   change_point_num_range=None, min_segment_len=1, change_points=None):
    decline_en = True

    if not decline_en or random.random() >= decline_ratio:
        return patch_ori

    if patch_ori.ndim != 4:
        mean_raw = np.mean(patch_ori)
        mean_phot_cur = random.random() * (max_level - min_level) + min_level
        if mean_phot_cur < 0.00001 or mean_raw < mean_phot_cur:
            scale = 1
        else:
            scale = mean_raw / mean_phot_cur
        return patch_ori / scale

    seq = patch_ori.shape[0]
    if seq <= 0:
        return patch_ori

    patch_out = np.copy(patch_ori)

    if change_points is None:
        if change_point_num_range is None:
            change_points = [0]
        else:
            min_num = int(change_point_num_range[0])
            max_num = int(change_point_num_range[1])
            min_num = max(0, min_num)
            max_num = max(min_num, max_num)
            if max_num == 0:
                change_points = [0]
            else:
                change_num = random.randint(min_num, max_num)
                change_num = min(change_num, seq)
                change_num = change_num - 1  # config means segment count; convert to internal change point count
                if change_num <= 0:
                    change_points = [0]
                else:
                    min_segment_len = max(1, int(min_segment_len))
                    candidate_points = list(range(seq))
                    random.shuffle(candidate_points)
                    selected_points = []
                    for point in candidate_points:
                        if all(abs(point - selected_point) >= min_segment_len for selected_point in selected_points):
                            selected_points.append(point)
                            if len(selected_points) >= change_num:
                                break
                    change_points = sorted(selected_points)
                    if len(change_points) == 0:
                        change_points = [0]
    else:
        change_points = sorted(set(int(point) for point in change_points if 0 <= int(point) < seq))
        if len(change_points) == 0:
            change_points = [0]

    if change_points[0] != 0:
        change_points = [0] + change_points

    for idx, start in enumerate(change_points):
        end = change_points[idx + 1] if idx + 1 < len(change_points) else seq
        mean_raw = np.mean(patch_out[start])
        mean_phot_cur = random.random() * (max_level - min_level) + min_level
        if mean_phot_cur < 0.00001 or mean_raw < mean_phot_cur:
            scale = 1
        else:
            scale = mean_raw / mean_phot_cur
        patch_out[start:end] = patch_out[start:end] / scale

    return patch_out

def bright_decline(patch_ori, max_level, min_level, decline_ratio,
                   change_point_num_range=None, min_segment_len=1, change_points=None,
                   max_level2=None, min_level2=None):
    """亮度衰减模拟，支持两个decline_range交替。

    图像序列被分为多段，每段从两个range中随机选一个来计算scale，
    相邻段可能使用不同的range，模拟帧间亮度闪烁。

    Args:
        patch_ori: 输入图像 (seq, 4, H, W) 归一化到 [0,1]
        max_level, min_level: 第一个亮度范围（归一化后）
        decline_ratio: 触发概率
        change_point_num_range: 变化点数量范围
        min_segment_len: 最小段长度
        change_points: 指定变化点（可选）
        max_level2, min_level2: 第二个亮度范围（归一化后），None表示只用第一个范围
    """
    decline_en = True

    if not decline_en or random.random() >= decline_ratio:
        return patch_ori

    if patch_ori.ndim != 4:
        mean_raw = np.mean(patch_ori)
        mean_phot_cur = random.random() * (max_level - min_level) + min_level
        if mean_phot_cur < 0.00001 or mean_raw < mean_phot_cur:
            scale = 1
        else:
            scale = mean_raw / mean_phot_cur
        return patch_ori / scale

    seq = patch_ori.shape[0]
    if seq <= 0:
        return patch_ori

    patch_out = np.copy(patch_ori)

    if change_points is None:
        if change_point_num_range is None:
            change_points = [0]
        else:
            min_num = int(change_point_num_range[0])
            max_num = int(change_point_num_range[1])
            min_num = max(0, min_num)
            max_num = max(min_num, max_num)
            if max_num == 0:
                change_points = [0]
            else:
                change_num = random.randint(min_num, max_num)
                change_num = min(change_num, seq)
                change_num = change_num - 1  # config means segment count; convert to internal change point count
                if change_num <= 0:
                    change_points = [0]
                else:
                    min_segment_len = max(1, int(min_segment_len))
                    candidate_points = list(range(seq))
                    random.shuffle(candidate_points)
                    selected_points = []
                    for point in candidate_points:
                        if all(abs(point - selected_point) >= min_segment_len for selected_point in selected_points):
                            selected_points.append(point)
                            if len(selected_points) >= change_num:
                                break
                    change_points = sorted(selected_points)
                    if len(change_points) == 0:
                        change_points = [0]
    else:
        change_points = sorted(set(int(point) for point in change_points if 0 <= int(point) < seq))
        if len(change_points) == 0:
            change_points = [0]

    if change_points[0] != 0:
        change_points = [0] + change_points

    has_two_ranges = (max_level2 is not None and min_level2 is not None)

    # Compute scale for each segment, strictly alternating between two ranges
    segments = []
    for idx, start in enumerate(change_points):
        end = change_points[idx + 1] if idx + 1 < len(change_points) else seq
        mean_raw = np.mean(patch_out[start])

        if has_two_ranges:
            # 严格交替：段0用range1，段1用range2，段2用range1 ...
            if idx % 2 == 0:
                cur_min, cur_max = min_level, max_level
            else:
                cur_min, cur_max = min_level2, max_level2
        else:
            cur_min, cur_max = min_level, max_level

        mean_phot_cur = random.random() * (cur_max - cur_min) + cur_min
        if mean_phot_cur < 0.00001 or mean_raw < mean_phot_cur:
            scale = 1
        else:
            scale = mean_raw / mean_phot_cur
        segments.append((start, end, scale))

    # Apply all scales
    for start, end, scale in segments:
        patch_out[start:end] = patch_out[start:end] / scale

    return patch_out

def quantize(patch_ori, white_level, blur_en):
    # decline_en = False
    scale = 1
    # blur lq
    patch_lq = gaussianblur(patch_ori, enable = blur_en)
    # if decline_en:
    #     pho_lvl_0 = max_phot_level[1]
    #     pho_lvl_1 = max_phot_level[0]
    #     if random.random() < 0.3: #30% 0.001
    #         target_hi =  pho_lvl_0
    #         target_lo = 0
    #     else:                     #70% 0.001~0.01
    #         target_hi = pho_lvl_1
    #         target_lo = pho_lvl_0
    #     mean_raw = np.mean(patch_ori)
    #     # mean_phot_ori = mean_raw/again
    #     # print(np.mean(mean_phot_ori))
    #     mean_phot_cur = random.random() * (target_hi - target_lo) + target_lo
    #     if mean_phot_cur < 0.00001 or mean_raw < mean_phot_cur:
    #         scale = 1
    #     else:
    #         scale = mean_raw / mean_phot_cur
    #     # print('mean_raw: ', mean_raw)
    #     # print('mean_phot_ori: ', mean_phot_ori)
    #     # print('phot_cur: ', mean_phot_cur)
    #     # print('scale ', scale)
    #     #quantize to 14bits

    #     patch_ori = patch_ori/scale
    # print('final photon range ', np.mean(patch_ori))
    return np.floor(patch_ori * white_level + 0.5), np.floor(patch_lq * white_level + 0.5)

def gen_poi_ns(gt, again):

    phot_gt = np.copy(gt)
    phot_gt[:,0] = gt[:,0] / again[0]
    phot_gt[:,1] = gt[:,1] / again[1]
    phot_gt[:,2] = gt[:,2] / again[2]
    phot_gt[:,3] = gt[:,3] / again[3]

    poi_ns = np.random.poisson(phot_gt)
    poi_ns[:,0] = poi_ns[:,0] * again[0]
    poi_ns[:,1] = poi_ns[:,1] * again[1]
    poi_ns[:,2] = poi_ns[:,2] * again[2]
    poi_ns[:,3] = poi_ns[:,3] * again[3]

    return np.floor(poi_ns + 0.5)

def pwl_l2h(img):
    pwl_y = np.array([0, 96, 208, 448, 960, 2032, 4288, 9104, 19312, 40960, 86880, 184272, 390864, 829008, 1758320, 3729392, 7910048, 16777215], np.float32)
    pwl_x = np.array([0, 96, 176, 304, 416, 624, 768, 1008, 1168, 1456, 1648, 2000, 2240, 2640, 2928, 3424, 3760, 4095], np.float32)
    imgo = np.zeros_like(img)
    for i in range(0, 17):
        left = pwl_x[i]
        right = pwl_x[i+1]
        left_o = pwl_y[i]
        right_o = pwl_y[i+1]

        imgo = np.where((img > left) & (img <= right), (img - left) * (right_o - left_o) / (right - left) + left_o, imgo)
    return imgo

def pwl_l2h_es3(img):
    pwl_y = np.array([0, 4864, 8000, 16000, 32000, 64000, 144000, 320000, 480000, 800000, 1120000, 2240000, 4000000, 8000000, 12000000, 16777215], np.float32)
    pwl_x = np.array([0, 4864, 6656, 9984, 12288, 16128, 18688, 23296, 26368, 32000, 35840, 42240, 46848, 54784, 60160, 65535], np.float32)
    imgo = np.zeros_like(img)
    for i in range(0, 15):
        left = pwl_x[i]
        right = pwl_x[i+1]
        left_o = pwl_y[i]
        right_o = pwl_y[i+1]

        imgo = np.where((img > left) & (img <= right), (img - left) * (right_o - left_o) / (right - left) + left_o, imgo)
    return imgo

def pwl_l2h_es2_16b(img):
    pwl_y = np.array([0, 96, 208, 448, 960, 2032, 4288, 9104, 19312, 40960, 86880, 184272, 390864, 829008, 1758320, 3729392, 7910048, 16777215], np.float32)
    pwl_x = np.array([0, 96, 176, 304, 416, 624, 768, 1008, 1168, 1456, 1648, 2000, 2240, 2640, 2928, 3424, 3760, 4095], np.float32) * 16
    pwl_x[-1] = 65535
    imgo = np.zeros_like(img)
    for i in range(0, 17):
        left = pwl_x[i]
        right = pwl_x[i+1]
        left_o = pwl_y[i]
        right_o = pwl_y[i+1]

        imgo = np.where((img > left) & (img <= right), (img - left) * (right_o - left_o) / (right - left) + left_o, imgo)
    return imgo

def get_composit_gain(sensor_no):
    if sensor_no == 'es2':
        sp1_gain = np.array([282437, 284157, 284354, 282515], dtype = np.float32) / 4095       #10.12
        sp2_gain = np.array([147431, 149046, 148735, 147889], dtype = np.float32) / 4095  #8.12
        # sp12_gain = np.array([142, 133, 135, 126], dtype = np.float32) + np.array([1623, 3874, 706, 1359], dtype = np.float32) / 4095   #24.12
        sp12_gain = np.array([567, 533, 538, 503], dtype = np.float32) + np.array([501, 1910, 1441, 584], dtype = np.float32) / 4095   #24.12
    elif sensor_no == 'es3':
        sp1_gain = np.array([280193, 284416, 286546, 286263], dtype = np.float32) / 4095       #10.12
        sp2_gain = np.array([147386, 148794, 149060, 148598], dtype = np.float32) / 4095  #8.12
        sp12_gain = np.array([476, 448, 454, 439], dtype = np.float32) + np.array([204, 3237, 1850, 3883], dtype = np.float32) / 4095   #24.12

    return sp1_gain, sp2_gain, sp12_gain

def inverse_wdr(wdr_set, pwl_en, sensor_no, max_level, decline_ratio):
    sp1_gain, sp2_gain, sp12_gain = get_composit_gain(sensor_no)

    if pwl_en:
        if sensor_no == 'es2':
            raw = np.clip(np.floor(wdr_set*4095+0.5), 0, 4095)
            raw_pwl = pwl_l2h(raw)
        elif sensor_no == 'es3':
            # luma decline
            wdr_set = bright_decline(wdr_set, max_level, decline_ratio)
            raw = np.clip(np.floor(wdr_set*65535+0.5), 0, 65535)
            raw_pwl = pwl_l2h_es2_16b(raw) #follow es2 gt range
    else:
        raw_pwl = np.clip(np.floor(wdr_set*16777215+0.5), 0, 16777215)

    raw = raw_pwl

    if len(raw.shape) == 3:
        img_sp2 = np.copy(raw)
        img_sp2[:,:,0] = raw[:,:,0] / sp12_gain[0]
        img_sp2[:,:,1] = raw[:,:,1] / sp12_gain[1]
        img_sp2[:,:,2] = raw[:,:,2] / sp12_gain[2]
        img_sp2[:,:,3] = raw[:,:,3] / sp12_gain[3]
        img_sp1 = raw

        img_sp2lcg = np.copy(img_sp2)
        img_sp2lcg[:,:,0] = img_sp2[:,:,0] / sp2_gain[0]
        img_sp2lcg[:,:,1] = img_sp2[:,:,1] / sp2_gain[1]
        img_sp2lcg[:,:,2] = img_sp2[:,:,2] / sp2_gain[2]
        img_sp2lcg[:,:,3] = img_sp2[:,:,3] / sp2_gain[3]
        # img_sp2lcg = np.clip(img_sp2lcg, 0, 4095)
        # img_sp2hcg = np.clip(img_sp2, 0, 4095)
        img_sp2hcg = img_sp2

        img_sp1lcg = np.copy(img_sp1)
        img_sp1lcg[:,:,0] = img_sp1[:,:,0] / sp1_gain[0]
        img_sp1lcg[:,:,1] = img_sp1[:,:,1] / sp1_gain[1]
        img_sp1lcg[:,:,2] = img_sp1[:,:,2] / sp1_gain[2]
        img_sp1lcg[:,:,3] = img_sp1[:,:,3] / sp1_gain[3]
        # img_sp1lcg = np.clip(img_sp1lcg, 0, 4095)
        # img_sp1hcg = np.clip(img_sp1, 0, 4095)
        img_sp1hcg = img_sp1

    if len(raw.shape) == 4:
        img_sp2 = np.copy(raw)
        img_sp2[:,:,:,0] = raw[:,:,:,0] / sp12_gain[0]
        img_sp2[:,:,:,1] = raw[:,:,:,1] / sp12_gain[1]
        img_sp2[:,:,:,2] = raw[:,:,:,2] / sp12_gain[2]
        img_sp2[:,:,:,3] = raw[:,:,:,3] / sp12_gain[3]
        img_sp1 = raw

        img_sp2lcg = np.copy(img_sp2)
        img_sp2lcg[:,:,:,0] = img_sp2[:,:,:,0] / sp2_gain[0]
        img_sp2lcg[:,:,:,1] = img_sp2[:,:,:,1] / sp2_gain[1]
        img_sp2lcg[:,:,:,2] = img_sp2[:,:,:,2] / sp2_gain[2]
        img_sp2lcg[:,:,:,3] = img_sp2[:,:,:,3] / sp2_gain[3]
        # img_sp2lcg = np.clip(img_sp2lcg, 0, 4095)
        # img_sp2hcg = np.clip(img_sp2, 0, 4095)
        img_sp2hcg = img_sp2

        img_sp1lcg = np.copy(img_sp1)
        img_sp1lcg[:,:,:,0] = img_sp1[:,:,:,0] / sp1_gain[0]
        img_sp1lcg[:,:,:,1] = img_sp1[:,:,:,1] / sp1_gain[1]
        img_sp1lcg[:,:,:,2] = img_sp1[:,:,:,2] / sp1_gain[2]
        img_sp1lcg[:,:,:,3] = img_sp1[:,:,:,3] / sp1_gain[3]
        # img_sp1lcg = np.clip(img_sp1lcg, 0, 4095)
        # img_sp1hcg = np.clip(img_sp1, 0, 4095)
        img_sp1hcg = img_sp1

    return np.floor(img_sp1hcg+0.5), np.floor(img_sp1lcg+0.5), np.floor(img_sp2hcg+0.5), np.floor(img_sp2lcg+0.5)

def add_gau_ns(poi_ns, ns_gau, offset_gau, black_level, white_level, scale_en=False, scale_ratio=1):
    if scale_en:
        rand_scale_ratio = random.random()*(scale_ratio - 1) + 1
    else:
        rand_scale_ratio = 1

    patch_ns = poi_ns + (ns_gau + offset_gau)*rand_scale_ratio

    patch_ns = np.clip(patch_ns, black_level, white_level)

    return patch_ns

def align_luma(patch_gt, ns_gau, offset_gau, white_level):
    if len(patch_gt.shape) == 3:
        patch_gt[:,:,0] = patch_gt[:,:,0] + np.mean(ns_gau[:,:,0]) + offset_gau
        patch_gt[:,:,1] = patch_gt[:,:,1] + np.mean(ns_gau[:,:,1]) + offset_gau
        patch_gt[:,:,2] = patch_gt[:,:,2] + np.mean(ns_gau[:,:,2]) + offset_gau
        patch_gt[:,:,3] = patch_gt[:,:,3] + np.mean(ns_gau[:,:,3]) + offset_gau

    if len(patch_gt.shape) == 4:
        patch_gt[:,:,:,0] = patch_gt[:,:,:,0] + np.mean(ns_gau[:,:,:,0]) + offset_gau
        patch_gt[:,:,:,1] = patch_gt[:,:,:,1] + np.mean(ns_gau[:,:,:,1]) + offset_gau
        patch_gt[:,:,:,2] = patch_gt[:,:,:,2] + np.mean(ns_gau[:,:,:,2]) + offset_gau
        patch_gt[:,:,:,3] = patch_gt[:,:,:,3] + np.mean(ns_gau[:,:,:,3]) + offset_gau

    patch_gt = np.clip(patch_gt, np.min(patch_gt), white_level)
    return patch_gt

def pwl_h2l(img):
    pwl_x = np.array([0, 96, 208, 448, 960, 2032, 4288, 9104, 19312, 40960, 86880, 184272, 390864, 829008, 1758320, 3729392, 7910048, 16777215], np.float32)
    pwl_y = np.array([0, 96, 176, 304, 416, 624, 768, 1008, 1168, 1456, 1648, 2000, 2240, 2640, 2928, 3424, 3760, 4095], np.float32)
    imgo = np.zeros_like(img)
    for i in range(0, 17):
        left = pwl_x[i]
        right = pwl_x[i+1]
        left_o = pwl_y[i]
        right_o = pwl_y[i+1]

        imgo = np.where((img > left) & (img <= right), (img - left) * (right_o - left_o) / (right - left) + left_o, imgo)
    return imgo

def pwl_h2l_es3(img):
    pwl_x = np.array([0, 4864, 8000, 16000, 32000, 64000, 144000, 320000, 480000, 800000, 1120000, 2240000, 4000000, 8000000, 12000000, 16777215], np.float32)
    pwl_y = np.array([0, 4864, 6656, 9984, 12288, 16128, 18688, 23296, 26368, 32000, 35840, 42240, 46848, 54784, 60160, 65535], np.float32)
    imgo = np.zeros_like(img)
    for i in range(0, 15):
        left = pwl_x[i]
        right = pwl_x[i+1]
        left_o = pwl_y[i]
        right_o = pwl_y[i+1]

        imgo = np.where((img > left) & (img <= right), (img - left) * (right_o - left_o) / (right - left) + left_o, imgo)
    return imgo

def blc(img, black_level=240):
    img_24b = np.clip(pwl_l2h_es3(img) - 240, 0, 2**24 -1)
    img_16b = pwl_h2l_es3(img_24b)
    return np.clip(np.floor(img_16b + 0.5), 0, 65535)

def wdr_623mode(imglist, black_level, white_level, sensor_no, wi_bl_en=False):
    # in dim: seq, cha, hei, wid
    sp1_h_th = 3750
    sp1_l_th = 3250

    sp2_h_th = 3750
    sp2_l_th = 3250

    sp12_h_th = 2500
    sp12_l_th = 2000

    sp1_gain, sp2_gain, sp12_gain = get_composit_gain(sensor_no)

    sp1_hcg = imglist[0]
    sp1_lcg = imglist[1] * np.expand_dims(np.expand_dims(sp1_gain, 1), 2)
    img_sp1 = np.where(sp1_hcg > sp1_h_th, sp1_lcg, sp1_hcg)
    img_sp1 = np.where((sp1_hcg >= sp1_l_th) & (sp1_hcg <= sp1_h_th),
                       sp1_hcg * (1 - ((sp1_hcg - sp1_l_th)/(sp1_h_th - sp1_l_th))) + sp1_lcg * ((sp1_hcg - sp1_l_th)/(sp1_h_th - sp1_l_th)),
                       img_sp1)

    sp2h = imglist[2]
    sp2l = imglist[3] * np.expand_dims(np.expand_dims(sp2_gain, 1), 2)
    img_sp2 = np.where(sp2h > sp2_h_th, sp2l, sp2h)
    img_sp2 = np.where((sp2h >= sp2_l_th) & (sp2h <= sp2_h_th),
                       sp2h * (1 - ((sp2h - sp2_l_th)/(sp2_h_th - sp2_l_th))) + sp2l * ((sp2h - sp2_l_th)/(sp2_h_th - sp2_l_th)),
                       img_sp2)

    img_sp2_ = img_sp2 * np.expand_dims(np.expand_dims(sp12_gain, 1), 2)

    img = np.where(imglist[1] > sp12_h_th, img_sp2_, img_sp1)
    img = np.where((imglist[1] >= sp12_l_th) & (imglist[1] <= sp12_h_th),
                    img_sp1 * (1 - ((imglist[1] - sp12_l_th)/(sp12_h_th - sp12_l_th))) + img_sp2_ * ((imglist[1] - sp12_l_th)/(sp12_h_th - sp12_l_th)),
                    img)
    if wi_bl_en:
        img = np.floor(img + black_level[0] + 0.5)
    else:
        img = np.floor(img + 0.5)
    img = np.clip(img, 0, (2**24 - 1))
    if sensor_no == 'es2':
        imgo = pwl_h2l(img)
    elif sensor_no == 'es3':
        imgo = pwl_h2l_es3(img)

    imgo[0,:,:] = imgo[0,:,:] / white_level
    imgo[1,:,:] = imgo[1,:,:] / white_level
    imgo[2,:,:] = imgo[2,:,:] / white_level
    imgo[3,:,:] = imgo[3,:,:] / white_level

    if wi_bl_en:
        # imgo = imgo - (black_level[0]-1)/white_level
        imgo = imgo
    else:
        imgo = imgo - black_level[0]/white_level

    # imgo = np.clip(imgo, 0, 1)
    # out dim: seq, cha, hei, wid
    return imgo
