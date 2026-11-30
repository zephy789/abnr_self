import torch
# import onnxruntime
import onnx
import numpy as np
import cv2
import os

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

def demosaic(raw_tensor):
    out_arr = raw_tensor
    bat, cha, hei, wid = out_arr.shape
    out_rgb = np.zeros((hei*2, wid*2, 3), dtype=np.float32)
    out_rgb[:,:,0] = cv2.resize(out_arr[0,0,:,:], (wid*2, hei*2), interpolation=cv2.INTER_LINEAR)
    out_rgb[:,:,2] = cv2.resize(out_arr[0,3,:,:], (wid*2, hei*2), interpolation=cv2.INTER_LINEAR)
    out_rgb[:,:,1] = (cv2.resize(out_arr[0,1,:,:], (wid*2, hei*2), interpolation=cv2.INTER_LINEAR) + cv2.resize(out_arr[0,2,:,:], (wid*2, hei*2), interpolation=cv2.INTER_LINEAR))/2
    return out_rgb

def preprocess(lq_path, frm_start, frm_end):
    hei = 1552
    wid = 1936
    white_levl = 1

    lq_raw = np.fromfile(lq_path,dtype='float32').astype(np.float32)
    frm = int(len(lq_raw) / (hei * wid))
    lq_raw = lq_raw.reshape(frm, hei, wid)
    lq_raw = lq_raw[frm_start:frm_end]
            
    lq_raw = lq_raw/white_levl
        
            
    frm_count = frm_end - frm_start

    hei_pad = int(np.floor((hei//2)/4 + 0.5)*4)
    wid_pad = int(np.floor((wid//2)/4 + 0.5)*4)

    lq_rggb = np.zeros((frm_count, hei_pad, wid_pad, 4), dtype=np.float32)
    lq_rggb[:, :hei//2,:wid//2,0] = lq_raw[:, 0::2,0::2]
    lq_rggb[:, :hei//2,:wid//2,1] = lq_raw[:, 0::2,1::2]
    lq_rggb[:, :hei//2,:wid//2,2] = lq_raw[:, 1::2,0::2]
    lq_rggb[:, :hei//2,:wid//2,3] = lq_raw[:, 1::2,1::2]
              
    img_lq_tensor = lq_rggb.transpose(0, 3, 1, 2)
    
    return img_lq_tensor

def postprocess(tensor, out_type=np.uint8, min_max=(0, 1), sensor_no='es2'):
    bl = np.array([ 0, 0, 0, 0])   #([6.043391092, 6.5228594, 6.732135987, 5.561059327])
    img_rgb = demosaic(tensor)
    hei, wid = [1280, 1920]
    
    img_rgb = img_rgb[:hei, :wid, :]
    if out_type == np.uint8:
        img_rgb = pwl_l2h_es3(np.clip(np.floor(img_rgb*65535+0.5),0,65535))/(2**24 -1)
        bl = bl/(2**24 -1)

        #blc
        img_rgb[:,:,0] = np.clip(img_rgb[:,:,0] - bl[0],0,1)
        img_rgb[:,:,1] = np.clip(img_rgb[:,:,1] - ((bl[1]+bl[2])/2),0,1)
        img_rgb[:,:,2] = np.clip(img_rgb[:,:,2] - bl[3],0,1)

        #Gamma
        if img_rgb.shape[1]>400:
            dgain = 0.5 / np.mean(img_rgb)
        else:            
            dgain = 2**12
        img_rgb = np.clip(img_rgb*dgain, 0, 1)
        img_rgb = img_rgb**(1/2.2)
        img_np = np.clip(np.floor(img_rgb * 255 + 0.5), 0, 255)
        img_np = img_np.astype(out_type)

    return img_np[:,:,::-1]

def bin2img():

    input_path = "/LocalSSD/b0250/01_code/NPU_tools/V100/daily_250507/samples/ainr/convert_model/input_1080p_16b_3in_2/"
    imglist = os.listdir(input_path)

    # raw0 = np.fromfile(os.path.join(input_path, imglist[0]), dtype='float32').astype(np.float32)
    # raw1 = np.fromfile(os.path.join(input_path, imglist[1]), dtype='float32').astype(np.float32)
    h = 1080
    w = 1920
    for imgname in imglist:
        if "1" in imgname:
            raw = np.fromfile(os.path.join(input_path, imgname), dtype='float16') #.astype(np.float32)
            raw = raw.reshape((1,  32, h//4, w//4))
            raw_out = np.clip(np.floor(raw[0]*65535 + 0.5), 0, 65535).astype('uint16') #raw[0,0]
            # rggb = np.zeros((4, 640, 960), dtype='uint16')
            # raw = raw.reshape(h, w)
            # rggb[0] = raw[0::2,0::2]
            # rggb[1] = raw[0::2,1::2]
            # rggb[2] = raw[1::2,0::2]
            # rggb[3] = raw[1::2,1::2]
            # raw = raw.astype('uint16')
            raw_out.tofile(input_path+'RAW_480x270_16bits_RGGB_L_hidden_16b_in.raw')
            # tmp = raw[0,0]
            # cv2.imwrite(os.path.join(input_path, 'input_0.png'), tmp/255)
            # raw = raw.reshape((1, 1, h, w))
            # raw = np.concatenate((raw[:,:, 0:h:2, 0:w:2],  raw[:,:, 1:h:2, 0:w:2], raw[:,:, 0:h:2, 1:w:2], raw[:,:, 1:h:2, 1:w:2]), 1)
            # raw = raw / 65535
            # rawo = postprocess(raw)
            # cv2.imwrite(os.path.join(input_path, imgname.split('.')[0] +'.png'), rawo)
        
        # if "0_0" in imgname:
        #     raw = raw / 65535
        # rawo = postprocess(raw)
        # cv2.imwrite(os.path.join(input_path, imgname.split('.')[0] +'.png'), rawo)

def txt2img():
    h = 1080
    w = 1920
    input_path = "/LocalSSD/b0250/01_code/NPU_tools/V100/daily_250507/samples/ainr/convert_model/LayerDump/"
    if "LayerDump" in input_path:
        name = "52-op_default_ImgPostprocess_133-681.txt"
        raw = np.loadtxt(input_path+name)
        if 0:
            raw = raw.reshape((1,  4, h//2, w//2))
            raw_out = np.zeros((h, w),dtype='uint16')
            # raw = raw[:614400]
            # raw = raw.reshape((h//2, w//2))
            tmp = np.clip(np.floor(raw[0] + 0.5), 0, 65535).astype('uint16') #raw[0,0] #
            raw_out[0::2,0::2] = tmp[0]
            raw_out[0::2,1::2] = tmp[1]
            raw_out[1::2,0::2] = tmp[2]
            raw_out[1::2,1::2] = tmp[3]
        if 1:
            raw_out = raw.astype('uint16')

        if 0:
            raw = raw.reshape((1,  64, h//4, w//4))
            # raw_out = np.zeros((64, h//4, w//4),dtype='uint16')
            raw_out = np.clip(np.floor(raw[0]*65535 + 0.5), 0, 65535).astype('uint16') #raw[0,0]

        # cv2.imwrite(os.path.join(input_path, 'RawPostprocess_out_bchannel_1_4.png'), tmp)
        raw_out.tofile(input_path+'RAW_480x270_16bits_RGGB_LayerDump_681_16b.raw')
    else:
        name = "0-op_default_Preprocess_13-preprocess_out_28.txt"
        raw = np.loadtxt(input_path+name)
        raw = raw.reshape((1, 1, h, w))
        # raw = raw[:614400]
        # raw = raw.reshape((h//2, w//2))
        tmp = np.clip(np.floor(raw[0,0] * 65535 + 0.5), 0, 65535).astype('uint16') #raw[0,0] #
        tmp.tofile(input_path+'RAW_1920x1280_16bits_Q_Relu_out.raw')
        # cv2.imwrite(os.path.join(input_path, 'Q_Relu_out_bchannel_1_4.png'), tmp/255)
        # raw = raw.reshape((1, 1, h, w))
        # raw = np.concatenate((raw[:,:, 0:h:2, 0:w:2],  raw[:,:, 1:h:2, 0:w:2], raw[:,:, 0:h:2, 1:w:2], raw[:,:, 1:h:2, 1:w:2]), 1)
        # raw = raw / 65535
    rawo = postprocess(raw)
    cv2.imwrite(os.path.join(input_path, 'relu_out.png'), rawo)

def txtcompare():
    h = 1280
    w = 1920
    input_path = "/home/b0250/01_code/lq560v100_nputool/1.7.2/samples/ainr_1012_03C/convert_model/LayerDump/"
    name0 = "0-op_default_Preprocess_13-preprocess_out_28.txt"
    txt_val = np.loadtxt(input_path+name0)
    
    bin_path = "/home/b0250/01_code/lq560v100_nputool/1.7.2/samples/ainr_1012_03C/convert_model/input_03C/0"
    bin_val = np.fromfile(os.path.join(bin_path), dtype='uint16').astype(np.float32)/65535
    
    
    # fea0 = fea0.reshape((1, 4, h//2, w//2))
    # scale =  np.round((0.25/255)*(2**33))/(2**33) #0.0009803922148421407 #0.000015259021893143654 #1/65535
    # clip_bits = 2**7
    # a = np.floor((fea0 / scale) + 0.5 - clip_bits)
    # a = np.clip(a, -clip_bits, clip_bits-1)
    # a = (a + clip_bits) * scale
    
    # name1 = "5-_inc_c_act_Relu-_inc_c_act_Relu_output_0.txt"
    # fea1 = np.loadtxt(input_path+name1)
    # fea1 = fea1.reshape((1, 8, h//2, w//2))
    
    # b = np.floor((fea1 / scale) + 0.5 - clip_bits)
    # b = np.clip(b, -clip_bits, clip_bits-1)
    # b = (b + clip_bits) * scale
    
    print('done')
    

if __name__ == '__main__':
    # imgname = "/home/c0199/PROJ/04_npu/1_npu_tool/lq560_0208/samples/pic/test/pre_1x16x388x484_frm10_u8"
    # raw = np.fromfile(imgname, dtype='uint8').astype(np.float32)
    # bin2img()
    txt2img()
    # txtcompare()
