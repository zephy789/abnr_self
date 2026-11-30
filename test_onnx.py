import torch
import onnxruntime
import numpy as np
import cv2
import os
from os import path as osp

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
    hei = 1080
    wid = 1920
    white_levl = 4095  # 12-bit RAW

    lq_raw = np.fromfile(lq_path,dtype='uint16').astype(np.float32)
    frm = int(len(lq_raw) / (hei * wid))
    lq_raw = lq_raw.reshape(frm, hei, wid)
    lq_raw = lq_raw[frm_start:frm_end]
    # lq_raw = np.repeat(lq_raw, 6, axis=0)

    lq_raw = lq_raw/white_levl

    frm_count, h, w = lq_raw.shape
    # frm_count = frm_end - frm_start
    hei_pad = int(np.floor((hei//2)/4 + 0.5)*4)
    wid_pad = int(np.floor((wid//2)/4 + 0.5)*4)

    lq_rggb = np.zeros((frm_count, hei_pad, wid_pad, 4), dtype=np.float32)
    lq_rggb[:, :hei//2,:wid//2,0] = lq_raw[:, 0::2,0::2]
    lq_rggb[:, :hei//2,:wid//2,1] = lq_raw[:, 0::2,1::2]
    lq_rggb[:, :hei//2,:wid//2,2] = lq_raw[:, 1::2,0::2]
    lq_rggb[:, :hei//2,:wid//2,3] = lq_raw[:, 1::2,1::2]

    img_lq_tensor = torch.from_numpy(lq_rggb.transpose(0, 3, 1, 2))
    return img_lq_tensor

def postprocess(tensor, out_type=np.uint8):
    bl = np.array([ 0, 0, 0, 0])
    img_rgb = demosaic(tensor)
    hei, wid = [1080, 1920]
    img_rgb = img_rgb[:hei, :wid, :]

    if out_type == np.uint8:
        img_rgb = pwl_l2h_es3(np.clip(np.floor(img_rgb*65535+0.5),0,65535))/(2**24 -1)
        bl = bl/(2**24 -1)
        img_rgb[:,:,0] = np.clip(img_rgb[:,:,0] - bl[0],0,1)
        img_rgb[:,:,1] = np.clip(img_rgb[:,:,1] - ((bl[1]+bl[2])/2),0,1)
        img_rgb[:,:,2] = np.clip(img_rgb[:,:,2] - bl[3],0,1)

        dgain = 0.5 / np.mean(img_rgb) if img_rgb.shape[1]>400 else 2**12
        img_rgb = np.clip(img_rgb*dgain, 0, 1)
        img_rgb = img_rgb**(1/2.2)
        img_np = np.clip(np.floor(img_rgb * 255 + 0.5), 0, 255).astype(out_type)

    return img_np[:,:,::-1]

def test_pipeline():
    onnx_path = "/defaultShare/oritek_datasets/user-fs/c0367/01_code/Oritek-master-ABNR/dump/onnx_1/20260520_tbnrd4res_allqdq.onnx"

    input_path = "/defaultShare/oritek_datasets/user-fs/c0367/03_testpattern/ABNR_IMX385/20260529_problem/concat_0_1_2.raw"
    output_path = "/defaultShare/oritek_datasets/user-fs/c0367/01_code/Oritek-master-ABNR/dump/onnx_1/"

    # 创建输出目录
    os.makedirs(output_path, exist_ok=True)

    print(f"Model: {onnx_path}")
    print(f"Input: {input_path}")

    # 加载数据
    input = preprocess(input_path, 0, 200)
    input = input.to('cpu').detach().numpy()

    # 加载ONNX模型 - 捕获错误
    print("\nLoading ONNX model...")
    try:
        ort_session = onnxruntime.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    except Exception as e:
        print(f"ERROR loading model: {e}")
        print("\n这是QDQ量化模型的已知问题.")
        print("需要重新导出非量化ONNX模型")
        return

    print(f"Inputs: {[i.name for i in ort_session.get_inputs()]}")
    print(f"Outputs: {[o.name for o in ort_session.get_outputs()]}")

    # 获取输入名称
    input_names = [i.name for i in ort_session.get_inputs()]
    input_name1 = input_names[0]
    input_name2 = input_names[1] if len(input_names) > 1 else None
    input_name3 = input_names[2] if len(input_names) > 2 else None
    print(f"Using inputs: {input_names}")

    # 推理
    print("\nRunning inference...")
    for i in range(len(input)):
        lq = np.expand_dims(input[i], 0)
        b, c, h, w = lq.shape

        # 收集输入LQ (网络处理前的原始数据)
        if i == 0:
            all_lq = [lq]
        else:
            all_lq.append(lq)

        if i == 0:
            output = lq
            h0 = np.zeros((b, 32, h//2, w//2), dtype=np.float32)
            addback_ratio = np.ones((b, 4, 1, 1), dtype=np.float32)
            addback_ratio = 255*addback_ratio

            if input_name3:
                result = ort_session.run(None, {input_name1: lq, input_name2: h0, input_name3: addback_ratio})
            else:
                result = ort_session.run(None, {input_name1: lq, input_name2: h0})
        else:
            if input_name3:
                result = ort_session.run(None, {input_name1: lq, input_name2: h0, input_name3: addback_ratio})
            else:
                result = ort_session.run(None, {input_name1: lq, input_name2: h0})

        output = result[0]
        h0 = result[1] if len(result) > 1 else np.zeros_like(h0)

        if i == 0:
            h0_fp16 = h0[0].astype(np.float16)
            h0_fp16_path = osp.join(output_path, f'h0_frame1_{h0_fp16.shape[0]}x{h0_fp16.shape[1]}x{h0_fp16.shape[2]}_fp16.raw')
            h0_fp16.tofile(h0_fp16_path)
            print(f"Saved second-frame h0 fp16 to {h0_fp16_path}, shape={h0_fp16.shape}")

            h0_dump = np.clip(np.floor(h0[0] * 65535 + 0.5), 0, 65535).astype(np.uint16)
            h0_dump_path = osp.join(output_path, f'h0_frame1_{h0_dump.shape[0]}x{h0_dump.shape[1]}x{h0_dump.shape[2]}.raw')
            h0_dump.tofile(h0_dump_path)
            print(f"Saved second-frame h0 to {h0_dump_path}, shape={h0_dump.shape}")

        # 收集所有输出帧
        if i == 0:
            all_outputs = [output]
        else:
            all_outputs.append(output)

        if i % 5 == 0:
            print(f"Frame {i}/{len(input)}")

    # 保存为raw序列
    print("\nSaving as raw sequences...")

    # 保存LQ输入
    all_lq = np.concatenate(all_lq, axis=0)  # (T, C, H, W)
    T, C, H, W = all_lq.shape
    raw_lq = np.zeros((T, H*2, W*2), dtype=np.uint16)
    raw_lq[:, 0::2, 0::2] = np.clip(np.floor(all_lq[:, 0] * 4095 + 0.5), 0, 4095).astype(np.uint16)
    raw_lq[:, 0::2, 1::2] = np.clip(np.floor(all_lq[:, 1] * 4095 + 0.5), 0, 4095).astype(np.uint16)
    raw_lq[:, 1::2, 0::2] = np.clip(np.floor(all_lq[:, 2] * 4095 + 0.5), 0, 4095).astype(np.uint16)
    raw_lq[:, 1::2, 1::2] = np.clip(np.floor(all_lq[:, 3] * 4095 + 0.5), 0, 4095).astype(np.uint16)
    raw_lq = raw_lq.reshape(T, H*2, W*2)
    raw_lq.tofile(osp.join(output_path, 'lq.raw'))
    print(f"Saved {T} LQ frames to {osp.join(output_path, 'lq.raw')}")

    # 保存为raw序列
    print("\nSaving as raw sequence...")
    # Concatenate all frames: (T, C, H, W)
    all_outputs = np.concatenate(all_outputs, axis=0)
    # shape: (T, 4, 540, 960)
    T, C, H, W = all_outputs.shape

    # 转换为原始格式 (RGGB, 16-bit)
    raw_output = np.zeros((T, H*2, W*2), dtype=np.uint16)
    raw_output[:, 0::2, 0::2] = np.clip(np.floor(all_outputs[:, 0]  + 0.5), 0, 4095).astype(np.uint16)  # R
    raw_output[:, 0::2, 1::2] = np.clip(np.floor(all_outputs[:, 1]  + 0.5), 0, 4095).astype(np.uint16)  # Gr
    raw_output[:, 1::2, 0::2] = np.clip(np.floor(all_outputs[:, 2]  + 0.5), 0, 4095).astype(np.uint16)  # Gb
    raw_output[:, 1::2, 1::2] = np.clip(np.floor(all_outputs[:, 3]  + 0.5), 0, 4095).astype(np.uint16)  # B

    # 保存为.raw文件
    raw_output = raw_output.reshape(T, H*2, W*2)
    raw_output.tofile(osp.join(output_path, 'output.raw'))
    print(f"Saved {T} frames to {osp.join(output_path, 'output.raw')}")

    print(f"\nDone! Output shape: {all_outputs.shape}")

if __name__ == '__main__':
    test_pipeline()
