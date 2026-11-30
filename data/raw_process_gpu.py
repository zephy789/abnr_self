import random
import numpy as np
from data.transforms import raw_random_crop
import cv2, torch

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
    tempe_color = random.randint(2300, 7500)
    bank_wbg = np.array([[1.0528, 0.2418],
                         [0.8615, 0.3186],
                         [0.6241, 0.4700],
                         [0.5573, 0.5619],
                         [0.4893, 0.6676],
                         [0.4586, 0.7380]], dtype=np.float32)
    temp_col_lut = np.array([2300, 2800, 4150, 5000, 6500, 7500], dtype=np.float32)
    # bank_wbg[:, 0] = bank_wbg[:, 0] * (460/256)
    # bank_wbg[:, 1] = bank_wbg[:, 1] * (458/256)
    bank_wbg[:, 0] = 1/bank_wbg[:, 0]
    bank_wbg[:, 1] = 1/bank_wbg[:, 1]

    wb_gain = sample_wbg(bank_wbg, tempe_color, temp_col_lut)

    # try enlight
    # if random.random() < 0.3:
    #     rggb = rggb * 4
    if len(rggb.shape) == 3:
        rggb[:,:,0] = rggb[:,:,0]/wb_gain[0] #R
        rggb[:,:,3] = rggb[:,:,3]/wb_gain[1] #B
    elif len(rggb.shape) == 4:
        rggb[:,:,:,0] = rggb[:,:,:,0]/wb_gain[0] #R
        rggb[:,:,:,3] = rggb[:,:,:,3]/wb_gain[1] #B
        

    # random change R and B ratio
    # if random.random() < 0.5:
    #     b_ratio = random.random()*4
    #     r_ratio = random.random()*4
    #     rggb[:,:,3] = rggb[:,:,3] * b_ratio * b_ratio
    #     rggb[:,:,0] = rggb[:,:,0] * r_ratio * r_ratio

    return torch.clip(rggb, 0, torch.max(rggb))

def add_hf_random(arr_hf, arr_ori, num):
    hei, wid, cha = arr_ori.shape
    seq, hei_hf, wid_hf, cha = arr_hf.shape
    # arr_sel = np.zeros((num, hei_hf, wid_hf, cha), dtype=np.float32)
    mean_ori = np.mean(arr_ori)

    no_sel = random.sample(range(0, seq), num)
    hei_ps = random.sample(range(0, hei-hei_hf), num)
    wid_ps = random.sample(range(0, wid-wid_hf), num)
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

def pre_read_gau(file_path, hei=1552, wid=1936, frm_num=64, ns_gau_bak=None):
    raw = np.fromfile(file_path, dtype='uint16')
    rggb = raw.reshape(frm_num, hei, wid).astype(np.float32)
    
    for i in range(frm_num):
        ns_gau_bak[:,:,0,i] = torch.from_numpy(rggb[i, 0::2,0::2])
        ns_gau_bak[:,:,1,i] = torch.from_numpy(rggb[i, 0::2,1::2])
        ns_gau_bak[:,:,2,i] = torch.from_numpy(rggb[i, 1::2,0::2])
        ns_gau_bak[:,:,3,i] = torch.from_numpy(rggb[i, 1::2,1::2])
    return ns_gau_bak

def sel_gau_random(ns_gau_bak, frm_num=1, bat_size=1, sel_gau=None):
    
    hei, wid, cha, seq = ns_gau_bak.shape
    for j in range(bat_size): 
        idx_list = np.random.randint(0, seq, frm_num)    
        for i in range(frm_num):
            sel_gau[j,i,:,:,:] = ns_gau_bak[:,:,:,idx_list[i]]
    if frm_num == 1:
        return sel_gau[:,0]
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

def bright_decline(patch_ori, max_level, decline_ratio):
    decline_en = True
    scale = 1
    if decline_en:
        pho_lvl_0 = max_level
        if random.random() < decline_ratio: #30% 0.001
            target_hi =  pho_lvl_0
            target_lo = 0

            mean_raw = torch.mean(patch_ori)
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
    # phot_gt = gt/again
    # # print(np.max(phot_gt))
    # poi_ns = np.random.poisson(phot_gt)
    # return np.floor(poi_ns * again + 0.5).astype(np.float32)

    if len(gt.shape) == 5:
        phot_gt = torch.zeros_like(gt)
        phot_gt[:,:,:,:,0] = gt[:,:,:,:,0]/again[0]
        phot_gt[:,:,:,:,1] = gt[:,:,:,:,1]/again[1]
        phot_gt[:,:,:,:,2] = gt[:,:,:,:,2]/again[2]
        phot_gt[:,:,:,:,3] = gt[:,:,:,:,3]/again[3]
        # print(np.max(phot_gt))
        poi_ns = torch.poisson(phot_gt)
        poi_ns[:,:,:,:,0] = poi_ns[:,:,:,:,0] * again[0]
        poi_ns[:,:,:,:,1] = poi_ns[:,:,:,:,1] * again[1]
        poi_ns[:,:,:,:,2] = poi_ns[:,:,:,:,2] * again[2]
        poi_ns[:,:,:,:,3] = poi_ns[:,:,:,:,3] * again[3]
        
    return torch.floor(poi_ns + 0.5)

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
    imgo = torch.zeros_like(img)
    for i in range(0, 15):
        left = pwl_x[i]
        right = pwl_x[i+1]
        left_o = pwl_y[i]
        right_o = pwl_y[i+1]

        imgo = torch.where((img > left) & (img <= right), (img - left) * (right_o - left_o) / (right - left) + left_o, imgo)
    return imgo

def pwl_h2l_03c(img):
    pwl_y = np.array([0, 512, 1024, 2048, 3072, 4096, 5632, 6912, 
                      8448, 9984, 11264, 12288, 14336, 16128, 17152, 18176, 
                      19968, 21760, 24832, 27392, 31744, 35072, 37120, 38656, 
                      41472, 43264, 44800, 47360, 49408, 51456, 55296, 58112, 60928, 65535], np.float32)
    pwl_x = np.array([0, 512, 1024, 2048, 3072, 4096, 6144, 8192, 
                      12288, 16384, 24576, 32768, 49152, 65536, 98304, 131072,
                      196608, 262144, 393216, 524288, 786432, 1048576, 1310720, 1572864,
                      2097152, 2621440, 3145728, 4194304, 5242880, 6291456, 8388608, 10485760, 12582912, 16777216], np.float32)
    imgo = torch.zeros_like(img)
    for i in range(0, 33):
        left = pwl_x[i]
        right = pwl_x[i+1]
        left_o = pwl_y[i]
        right_o = pwl_y[i+1]

        imgo = torch.where((img > left) & (img <= right), (img - left) * (right_o - left_o) / (right - left) + left_o, imgo)
    return imgo

def pwl_l2h_03c(img):
    pwl_x = np.array([0, 512, 1024, 2048, 3072, 4096, 5632, 6912, 
                      8448, 9984, 11264, 12288, 14336, 16128, 17152, 18176, 
                      19968, 21760, 24832, 27392, 31744, 35072, 37120, 38656, 
                      41472, 43264, 44800, 47360, 49408, 51456, 55296, 58112, 60928, 65535], np.float32)
    pwl_y = np.array([0, 512, 1024, 2048, 3072, 4096, 6144, 8192, 
                      12288, 16384, 24576, 32768, 49152, 65536, 98304, 131072,
                      196608, 262144, 393216, 524288, 786432, 1048576, 1310720, 1572864,
                      2097152, 2621440, 3145728, 4194304, 5242880, 6291456, 8388608, 10485760, 12582912, 16777216], np.float32)
    imgo = torch.zeros_like(img)
    for i in range(0, 33):
        left = pwl_x[i]
        right = pwl_x[i+1]
        left_o = pwl_y[i]
        right_o = pwl_y[i+1]

        imgo = torch.where((img > left) & (img <= right), (img - left) * (right_o - left_o) / (right - left) + left_o, imgo)
    return imgo

def pwl_l2h_es2_16b(img):
    pwl_y = np.array([0, 96, 208, 448, 960, 2032, 4288, 9104, 19312, 40960, 86880, 184272, 390864, 829008, 1758320, 3729392, 7910048, 16777215], np.float32)
    pwl_x = np.array([0, 96, 176, 304, 416, 624, 768, 1008, 1168, 1456, 1648, 2000, 2240, 2640, 2928, 3424, 3760, 4095], np.float32) * 16
    pwl_x[-1] = 65535
    imgo = torch.zeros_like(img)
    for i in range(0, 17):
        left = pwl_x[i]
        right = pwl_x[i+1]
        left_o = pwl_y[i]
        right_o = pwl_y[i+1]

        imgo = torch.where((img > left) & (img <= right), (img - left) * (right_o - left_o) / (right - left) + left_o, imgo)
    return imgo

def get_composit_gain(sensor_no):
    if sensor_no == 'es2':
        sp1_gain = torch.array([282437, 284157, 284354, 282515]) / 4095       #10.12
        sp2_gain = torch.array([147431, 149046, 148735, 147889]) / 4095  #8.12
        # sp12_gain = np.array([142, 133, 135, 126], dtype = np.float32) + np.array([1623, 3874, 706, 1359], dtype = np.float32) / 4095   #24.12
        sp12_gain = torch.array([567, 533, 538, 503]) + np.array([501, 1910, 1441, 584]) / 4095   #24.12        
    elif sensor_no == 'es3':
        sp1_gain = torch.tensor([280193, 284416, 286546, 286263]) / 4095       #10.12
        sp2_gain = torch.tensor([147386, 148794, 149060, 148598]) / 4095  #8.12
        sp12_gain = torch.tensor([476, 448, 454, 439]) + torch.tensor([204, 3237, 1850, 3883]) / 4095   #24.12
        
    return sp1_gain, sp2_gain, sp12_gain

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

def aug_wbg(rggb):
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
    tempe_color0 = random.randint(2300, 7500)
    tempe_color1 = random.randint(2300, 7500)
    bank_wbg = np.array([[1.0528, 0.2418],
                         [0.8615, 0.3186],
                         [0.6241, 0.4700],
                         [0.5573, 0.5619],
                         [0.4893, 0.6676],
                         [0.4586, 0.7380]], dtype=np.float32)
    temp_col_lut = np.array([2300, 2800, 4150, 5000, 6500, 7500], dtype=np.float32)
    bank_wbg[:, 0] = bank_wbg[:, 0] * (460/256)
    bank_wbg[:, 1] = bank_wbg[:, 1] * (458/256)
    # bank_wbg[:, 0] = 1/bank_wbg[:, 0]
    # bank_wbg[:, 1] = 1/bank_wbg[:, 1]

    wb_gain0 = sample_wbg(bank_wbg, tempe_color0, temp_col_lut)
    wb_gain1 = sample_wbg(bank_wbg, tempe_color1, temp_col_lut)

    # try enlight
    # if random.random() < 0.3:
    #     rggb = rggb * 4
    # rggb_tmp = rggb.copy()
    # rggb_tmp[torch.where(rggb_tmp > 0)] = 0
    if len(rggb.shape) == 3:
        rggb[:,:,0] = (rggb[:,:,0]*wb_gain0[0])/wb_gain1[0] #R
        rggb[:,:,3] = (rggb[:,:,3]*wb_gain0[1])/wb_gain1[1] #B
    elif len(rggb.shape) == 4:
        rggb[:,:,:,0] = (rggb[:,:,:,0]*wb_gain0[0])/wb_gain1[0] #R
        rggb[:,:,:,3] = (rggb[:,:,:,3]*wb_gain0[1])/wb_gain1[1] #B
    elif len(rggb.shape) == 5:
        rggb[:,:,:,:,0] = (rggb[:,:,:,:,0]*wb_gain0[0])/wb_gain1[0] #R
        rggb[:,:,:,:,3] = (rggb[:,:,:,:,3]*wb_gain0[1])/wb_gain1[1] #B
    
    # random change R and B ratio
    # if random.random() < 0.5:
    #     b_ratio = random.random()*4
    #     r_ratio = random.random()*4
    #     rggb[:,:,3] = rggb[:,:,3] * b_ratio * b_ratio
    #     rggb[:,:,0] = rggb[:,:,0] * r_ratio * r_ratio
    rggb = torch.clamp(rggb, 0, torch.max(rggb))
    
    return rggb

def aug_wbg_03c(rggb):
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
    if random.random() < 1:
        tempe_color0 = random.randint(2300, 10000)
        tempe_color1 = random.randint(2300, 10000)
    else:
        tempe_color0 = 2300
        tempe_color1 = 10000
    bank_wbg = np.array([[0.9603, 0.2628],
                         [0.7801, 0.3200],
                         [0.5807, 0.4527],
                         [0.5104, 0.5185],
                         [0.4533, 0.6176],
                         [0.4279, 0.6700],
                         [0.3996, 0.7848]], dtype=np.float32)
    # bank_wbg = np.array([[1.5, 0.15],
    #                      [1.16, 0.27],
    #                      [0.83, 0.39],
    #                      [0.5, 0.5],
    #                      [0.39, 0.83],
    #                      [0.27, 1.16],
    #                      [0.15, 1.5]], dtype=np.float32)
    temp_col_lut = np.array([2300, 2800, 4000, 5000, 6500, 7500, 10000], dtype=np.float32)
    bank_wbg[:, 0] = bank_wbg[:, 0] * (495/256)
    bank_wbg[:, 1] = bank_wbg[:, 1] * (495/256)
    # bank_wbg[:, 0] = 1/bank_wbg[:, 0]
    # bank_wbg[:, 1] = 1/bank_wbg[:, 1]
    

    wb_gain0 = sample_wbg(bank_wbg, tempe_color0, temp_col_lut)
    wb_gain1 = sample_wbg(bank_wbg, tempe_color1, temp_col_lut)

    # try enlight
    # if random.random() < 0.3:
    #     rggb = rggb * 4
    # rggb_tmp = rggb.copy()
    # rggb_tmp[torch.where(rggb_tmp > 0)] = 0
    if len(rggb.shape) == 3:
        rggb[:,:,0] = (rggb[:,:,0]*wb_gain0[1])/wb_gain1[1] #R
        rggb[:,:,3] = (rggb[:,:,3]*wb_gain0[0])/wb_gain1[0] #B
    elif len(rggb.shape) == 4:
        rggb[:,:,:,0] = (rggb[:,:,:,0]*wb_gain0[1])/wb_gain1[1] #R
        rggb[:,:,:,3] = (rggb[:,:,:,3]*wb_gain0[0])/wb_gain1[0] #B
    elif len(rggb.shape) == 5:
        rggb[:,:,:,:,0] = (rggb[:,:,:,:,0]*wb_gain0[1])/wb_gain1[1] #R0
        rggb[:,:,:,:,3] = (rggb[:,:,:,:,3]*wb_gain0[0])/wb_gain1[0] #B
    
    # random change R and B ratio
    # if random.random() < 0.5:
    #     b_ratio = random.random()*4
    #     r_ratio = random.random()*4
    #     rggb[:,:,3] = rggb[:,:,3] * b_ratio * b_ratio
    #     rggb[:,:,0] = rggb[:,:,0] * r_ratio * r_ratio
    rggb = torch.clamp(rggb, 0, torch.max(rggb))
    
    return rggb

def inverse_wdr_03c(wdr_set):
    ratio_lcg = 118.924
    ratio_spd = 13094.2 #spd sensordgain x1, 3092
    ratio_vs = 362568
    th0_lcg = 0
    th1_lcg = 121659
    th0_spd = 0
    th1_spd = 13395366 #3163481
    th0_vs = 0
    th1_vs = 2**24 -1 
    
    
    raw_pwl = pwl_l2h_03c(wdr_set)
    #augment wb
    raw = aug_wbg_03c(raw_pwl)
    # raw = raw_pwl
    hcg_raw_10b = torch.clamp(torch.floor(raw+0.5), 0, 1023)
    
    

    lcg_raw_10b = torch.clamp(raw, th0_lcg, th1_lcg)/ ratio_lcg
    lcg_raw_10b = torch.clamp(torch.floor(lcg_raw_10b+0.5), 0, 1023)
    
    

    spd_raw_10b = torch.clamp(raw, th0_spd, th1_spd) / ratio_spd
    spd_raw_10b = torch.clamp(torch.floor(spd_raw_10b+0.5), 0, 1023)
    
    

    vs_raw_10b = torch.clamp(raw, th0_vs, th1_vs) / ratio_vs
    vs_raw_10b = torch.clamp(torch.floor(vs_raw_10b+0.5), 0, 1023)
    
    return hcg_raw_10b, lcg_raw_10b, spd_raw_10b, vs_raw_10b
    
def inverse_wdr(wdr_set, pwl_en, sensor_no, sp1_gain, sp2_gain, sp12_gain):
    # sp1_gain, sp2_gain, sp12_gain = get_composit_gain(sensor_no)
    

    if pwl_en:
        if sensor_no == 'es2':
            raw = torch.clip(np.floor(wdr_set*4095+0.5), 0, 4095)
            raw_pwl = pwl_l2h(raw)
        elif sensor_no == 'es3':
            # luma decline
            # if 1:
            #     # wdr_set = bright_decline(wdr_set, max_level, decline_ratio)
            #     raw = torch.clip(torch.floor(wdr_set*65535+0.5), 0, 65535)
            #     # raw_pwl = pwl_l2h_es2_16b(raw) #follow es2 gt range
            #     raw_pwl = pwl_l2h_es3(raw) #follow es3 gt range
            # else:
            #     # wdr_set = bright_decline(wdr_set, max_level, decline_ratio)
            #     raw = torch.clip(torch.floor(wdr_set*65535+0.5), 0, 65535)
            #     # raw_pwl = pwl_l2h_es2_16b(raw) - 240
            #     raw_pwl = pwl_l2h_es3(raw) - 240
            raw_pwl = pwl_l2h_es3(wdr_set)
        elif sensor_no == 'es3_bl':
            # wdr_set_dark = bright_decline(torch.clip(wdr_set,0,1), max_level, decline_ratio)
            # wdr_set[wdr_set>0] = 0
            # wdr_set = wdr_set_dark + wdr_set
            # wdr_set = torch.clip(wdr_set + (2048/(65535-2048)), 0, 2)
            # raw = torch.clip(torch.floor(wdr_set*(65535-2048)+0.5), 0, 65535)
            raw_pwl = pwl_l2h_es3(wdr_set) - 240
    else:
        raw_pwl = torch.clip(torch.floor(wdr_set*16777215+0.5), 0, 16777215)
        
    #augment wb
    raw = aug_wbg(raw_pwl)
    # raw = raw_pwl

    if len(raw.shape) == 5:
        img_sp2 = torch.zeros_like(raw)
        img_sp2[:,:,:,:,0] = raw[:,:,:,:,0] / sp12_gain[0]
        img_sp2[:,:,:,:,1] = raw[:,:,:,:,1] / sp12_gain[1]
        img_sp2[:,:,:,:,2] = raw[:,:,:,:,2] / sp12_gain[2]
        img_sp2[:,:,:,:,3] = raw[:,:,:,:,3] / sp12_gain[3]
        img_sp1 = raw

        img_sp2lcg = torch.zeros_like(img_sp2)
        img_sp2lcg[:,:,:,:,0] = img_sp2[:,:,:,:,0] / sp2_gain[0]
        img_sp2lcg[:,:,:,:,1] = img_sp2[:,:,:,:,1] / sp2_gain[1]
        img_sp2lcg[:,:,:,:,2] = img_sp2[:,:,:,:,2] / sp2_gain[2]
        img_sp2lcg[:,:,:,:,3] = img_sp2[:,:,:,:,3] / sp2_gain[3]
        # img_sp2lcg = np.clip(img_sp2lcg, 0, 4095)
        # img_sp2hcg = np.clip(img_sp2, 0, 4095)
        img_sp2hcg = img_sp2

        img_sp1lcg = torch.zeros_like(img_sp1)
        img_sp1lcg[:,:,:,:,0] = img_sp1[:,:,:,:,0] / sp1_gain[0]
        img_sp1lcg[:,:,:,:,1] = img_sp1[:,:,:,:,1] / sp1_gain[1]
        img_sp1lcg[:,:,:,:,2] = img_sp1[:,:,:,:,2] / sp1_gain[2]
        img_sp1lcg[:,:,:,:,3] = img_sp1[:,:,:,:,3] / sp1_gain[3]
        # img_sp1lcg = np.clip(img_sp1lcg, 0, 4095)
        # img_sp1hcg = np.clip(img_sp1, 0, 4095)
        img_sp1hcg = img_sp1

    return torch.floor(img_sp1hcg+0.5), torch.floor(img_sp1lcg+0.5), torch.floor(img_sp2hcg+0.5), torch.floor(img_sp2lcg+0.5)

def add_gau_ns(poi_ns, ns_gau, offset_gau, white_level, scale_en=False, scale_ratio=1):
    patch_ns = torch.zeros_like(poi_ns)
    if scale_en:
        rand_scale_ratio = random.random()*(scale_ratio - 1) + 1
    else:
        rand_scale_ratio = 1
        
    if len(patch_ns.shape) == 5:
        patch_ns[:,:,:,:,0] = poi_ns[:,:,:,:,0] + (ns_gau[:,:,:,:,0] + offset_gau)*rand_scale_ratio
        patch_ns[:,:,:,:,1] = poi_ns[:,:,:,:,1] + (ns_gau[:,:,:,:,1] + offset_gau)*rand_scale_ratio
        patch_ns[:,:,:,:,2] = poi_ns[:,:,:,:,2] + (ns_gau[:,:,:,:,2] + offset_gau)*rand_scale_ratio
        patch_ns[:,:,:,:,3] = poi_ns[:,:,:,:,3] + (ns_gau[:,:,:,:,3] + offset_gau)*rand_scale_ratio
    patch_ns = torch.clip(patch_ns, torch.min(patch_ns), white_level)

    return patch_ns

def align_luma(patch_gt, ns_gau, offset_gau, white_level):
    
    if len(patch_gt.shape) == 5:
        patch_gt[:,:,:,:,0] = patch_gt[:,:,:,:,0] + torch.mean(ns_gau[:,:,:,:,0]) + offset_gau
        patch_gt[:,:,:,:,1] = patch_gt[:,:,:,:,1] + torch.mean(ns_gau[:,:,:,:,1]) + offset_gau
        patch_gt[:,:,:,:,2] = patch_gt[:,:,:,:,2] + torch.mean(ns_gau[:,:,:,:,2]) + offset_gau
        patch_gt[:,:,:,:,3] = patch_gt[:,:,:,:,3] + torch.mean(ns_gau[:,:,:,:,3]) + offset_gau
        
    patch_gt = torch.clip(patch_gt, torch.min(patch_gt), white_level)
    return patch_gt

def pwl_h2l(img):
    pwl_x = np.array([0, 96, 208, 448, 960, 2032, 4288, 9104, 19312, 40960, 86880, 184272, 390864, 829008, 1758320, 3729392, 7910048, 16777215], np.float32)
    pwl_y = np.array([0, 96, 176, 304, 416, 624, 768, 1008, 1168, 1456, 1648, 2000, 2240, 2640, 2928, 3424, 3760, 4095], np.float32)
    imgo = torch.zeros_like(img)
    for i in range(0, 17):
        left = pwl_x[i]
        right = pwl_x[i+1]
        left_o = pwl_y[i]
        right_o = pwl_y[i+1]

        imgo = torch.where((img > left) & (img <= right), (img - left) * (right_o - left_o) / (right - left) + left_o, imgo)
    return imgo

def pwl_h2l_es3(img):
    pwl_x = np.array([0, 4864, 8000, 16000, 32000, 64000, 144000, 320000, 480000, 800000, 1120000, 2240000, 4000000, 8000000, 12000000, 16777215], np.float32)
    pwl_y = np.array([0, 4864, 6656, 9984, 12288, 16128, 18688, 23296, 26368, 32000, 35840, 42240, 46848, 54784, 60160, 65535], np.float32)
    imgo = torch.zeros_like(img)
    for i in range(0, 15):
        left = pwl_x[i]
        right = pwl_x[i+1]
        left_o = pwl_y[i]
        right_o = pwl_y[i+1]

        imgo = torch.where((img > left) & (img <= right), (img - left) * (right_o - left_o) / (right - left) + left_o, imgo)
    return imgo

def get_combin_weight(x, y, thres_x, thres_y, gain_2dlut, pos_tensor, weight_tensor):
    hei, wid = x.shape[1:3]
    pos_left = pos_tensor[0]
    pos_right = pos_tensor[1]
    pos_top = pos_tensor[2]
    pos_bot = pos_tensor[3]
    weight_lt = weight_tensor[0]
    weight_lb = weight_tensor[1]
    weight_rt = weight_tensor[2]
    weight_rb = weight_tensor[3]
    x_size = len(thres_x)
    y_size = len(thres_y)
    pos_left = pos_left + thres_x[x_size -1]
    pos_right = pos_right + thres_x[x_size -1]
    pos_top = pos_top + thres_y[y_size-1]
    pos_bot = pos_bot + thres_y[y_size-1]

    for i in range(x_size-1):
        pos_left = torch.where((x >= thres_x[i]) & (x <= thres_x[i+1]), thres_x[i], pos_left)
        pos_right = torch.where((x >= thres_x[i]) & (x <= thres_x[i+1]), thres_x[i+1], pos_right)
        

    for i in range(y_size-1):
        pos_top = torch.where((y >= thres_y[i]) & (y <= thres_y[i+1]), thres_y[i], pos_top)
        pos_bot = torch.where((y >= thres_y[i]) & (y <= thres_y[i+1]), thres_y[i+1], pos_bot)

    for i in range(y_size):
        for j in range(x_size):
            weight_lt = torch.where((pos_left == thres_x[j]) & (pos_top == thres_y[i]), gain_2dlut[i][j], weight_lt)
            weight_lb = torch.where((pos_left == thres_x[j]) & (pos_bot == thres_y[i]), gain_2dlut[i][j], weight_lb)
            weight_rt = torch.where((pos_right == thres_x[j]) & (pos_top == thres_y[i]), gain_2dlut[i][j], weight_rt)
            weight_rb = torch.where((pos_right == thres_x[j]) & (pos_bot == thres_y[i]), gain_2dlut[i][j], weight_rb)

    weight_t_intp = torch.where(pos_left < pos_right, ((x - pos_left)/(pos_right - pos_left)) * weight_rt + ((pos_right - x)/(pos_right - pos_left)) * weight_lt, 0)  
    weight_b_intp = torch.where(pos_left < pos_right, ((x - pos_left)/(pos_right - pos_left)) * weight_rb + ((pos_right - x)/(pos_right - pos_left)) * weight_lb, 0)
    weight = torch.where(pos_top < pos_bot, ((y - pos_top)/(pos_bot - pos_top)) * weight_b_intp + ((pos_bot - y)/(pos_bot - pos_top)) * weight_t_intp, 0)

    return weight

def wdr_03cmode(imglist, black_level, white_level, wi_bl_en=False, pos_tensor=None, weight_tensor=None):
    ratio_lcg = 118.924
    ratio_spd = 13094.2 #spd dgain x1 #3092, x4
    ratio_vs = 362568
    hcg_raw_10b = imglist[0]
    lcg_raw_10b = imglist[1]
    spd_raw_10b = imglist[2]
    vs_raw_10b = imglist[3]
    #HCG and LCG combine
    gain_2dlut_HCG = [[1, 1, 1, 1, 1],
                    [1, 1, 1, 1, 0.75],
                    [1, 1, 1, 0.75, 0.5],
                    [1, 1, 1, 0.5, 0.25],
                    [1, 1, 1, 0.25, 0],
                    [1, 1, 1, 0, 0]]
    thres_HCG = [0, 512, 776, 1023]
    thres_LCG = [0, 256, 512, 776, 1023, 2047]
    
    pos_tensor = pos_tensor * 0
    weight_tensor = weight_tensor * 0
    weight0 = get_combin_weight(hcg_raw_10b, lcg_raw_10b * ratio_lcg, thres_HCG, thres_LCG, gain_2dlut_HCG, pos_tensor, weight_tensor)
    hdr_combin_0 =   weight0 * hcg_raw_10b + (1-weight0) * (lcg_raw_10b * ratio_lcg)

    #SPD combine
    gain_2dlut_LCG = [[1, 1, 1, 1, 0.75],
                    [1, 1, 1, 0.75, 0.25],
                    [1, 1, 1, 0.25, 0],
                    [1, 0.5, 0.25, 0, 0],
                    [1, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0]]
    thres_LCG = [0, 512, 630, 776, 1023]
    thres_SPD = [0, 128, 192, 256, 1023, 2047]
    pos_tensor = pos_tensor * 0
    weight_tensor = weight_tensor * 0
    weight1 = get_combin_weight(lcg_raw_10b, spd_raw_10b, thres_LCG, thres_SPD, gain_2dlut_LCG, pos_tensor, weight_tensor)
    hdr_combin_1 =   weight1 * hdr_combin_0 + (1-weight1) * (spd_raw_10b * ratio_spd)

    #VS combine
    gain_2dlut_SPD = [[1, 1, 1, 1, 0.75],
                    [1, 1, 1, 1, 0.25],
                    [1, 1, 1, 0.25, 0],
                    [1, 0.5, 0.25, 0, 0],
                    [1, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0]]
    thres_SPD = [0, 512, 630, 776, 1023]
    thres_VS = [0, 128, 192, 256, 1023, 2047]
    pos_tensor = pos_tensor * 0
    weight_tensor = weight_tensor * 0
    weight2 = get_combin_weight(spd_raw_10b, vs_raw_10b, thres_SPD, thres_VS, gain_2dlut_SPD, pos_tensor, weight_tensor)
    hdr_combin_final = weight2 * hdr_combin_1 + (1-weight2) * (vs_raw_10b * ratio_vs)
    
    hdr_combin_final = torch.clamp(hdr_combin_final, 0, (2**24 - 1))
    
    
    imgo = torch.clamp(torch.floor(pwl_h2l_03c(hdr_combin_final) + 0.5), 0, 65535)/white_level
    
    return imgo

def wdr_623mode(imglist, black_level, white_level, wi_bl_en=False, sp1_gain=None, sp2_gain=None, sp12_gain=None, sensor_no=None, lumafilter=None, sp1l_bayer=None, sensor_dgain_cur=1):
    # in dim: seq, cha, hei, wid
    sp1_h_th = 3750
    sp1_l_th = 3250

    sp2_h_th = 3750
    sp2_l_th = 3250

    sp12_h_th = 2500
    sp12_l_th = 2000

    if 1:
        sp1l_bayer[0,0,0::2,0::2] = imglist[1][0]
        sp1l_bayer[0,0,0::2,1::2] = imglist[1][1]
        sp1l_bayer[0,0,1::2,0::2] = imglist[1][2]
        sp1l_bayer[0,0,1::2,1::2] = imglist[1][3]
        sp1l_bayer = lumafilter(sp1l_bayer)
        sp1_lcg_f = torch.cat((sp1l_bayer[0,:,0::2,0::2],
                               sp1l_bayer[0,:,0::2,1::2],
                               sp1l_bayer[0,:,1::2,0::2],
                               sp1l_bayer[0,:,1::2,1::2]),0)
    else:
        sp1_lcg_f = imglist[1]
    
    sp1_hcg = imglist[0]
    sp1_lcg = imglist[1] * sp1_gain.unsqueeze(1).unsqueeze(2).expand(imglist[1].shape)
    img_sp1 = torch.where(sp1_hcg > sp1_h_th, sp1_lcg, sp1_hcg)
    img_sp1 = torch.where((sp1_hcg >= sp1_l_th) & (sp1_hcg <= sp1_h_th),
                       sp1_hcg * (1 - ((sp1_hcg - sp1_l_th)/(sp1_h_th - sp1_l_th))) + sp1_lcg * ((sp1_hcg - sp1_l_th)/(sp1_h_th - sp1_l_th)),
                       img_sp1)

    sp2h = imglist[2]
    sp2l = imglist[3] * sp2_gain.unsqueeze(1).unsqueeze(2).expand(imglist[1].shape)
    img_sp2 = torch.where(sp2h > sp2_h_th, sp2l, sp2h)
    img_sp2 = torch.where((sp2h >= sp2_l_th) & (sp2h <= sp2_h_th),
                       sp2h * (1 - ((sp2h - sp2_l_th)/(sp2_h_th - sp2_l_th))) + sp2l * ((sp2h - sp2_l_th)/(sp2_h_th - sp2_l_th)),
                       img_sp2)

    img_sp2_ = img_sp2 * sp12_gain.unsqueeze(1).unsqueeze(2).expand(imglist[1].shape) 
    
    
    img = torch.where(sp1_lcg_f > sp12_h_th, img_sp2_, img_sp1)
    img = torch.where((sp1_lcg_f >= sp12_l_th) & (sp1_lcg_f <= sp12_h_th),
                    img_sp1 * (1 - ((sp1_lcg_f - sp12_l_th)/(sp12_h_th - sp12_l_th))) + img_sp2_ * ((sp1_lcg_f - sp12_l_th)/(sp12_h_th - sp12_l_th)),
                    img)
    if wi_bl_en:
        img = torch.floor(img*sensor_dgain_cur + black_level + 0.5)
    else:
        # sensor_dgain = 16
        
        img = torch.floor(img*sensor_dgain_cur + 0.5)  #*16 for keep low 4bits for LQ560V100
    img = torch.clamp(img, 0, (2**24 - 1))
    
    if sensor_no == 'es2':
        imgo = pwl_h2l(img)
    elif sensor_no == 'es3':
        imgo = pwl_h2l_es3(img)

    # imgo[0,:,:] = imgo[0,:,:] / white_level
    # imgo[1,:,:] = imgo[1,:,:] / white_level
    # imgo[2,:,:] = imgo[2,:,:] / white_level
    # imgo[3,:,:] = imgo[3,:,:] / white_level

    imgo = imgo / white_level
    # if wi_bl_en:
    #     # imgo = imgo - (black_level[0]-1)/white_level
    #     imgo = imgo
    # else:
    #     imgo = imgo - black_level/white_level
    
    # imgo = np.clip(imgo, 0, 1)
    # out dim: seq, cha, hei, wid
    return imgo
