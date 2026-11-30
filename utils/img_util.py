import cv2
import math
import numpy as np
import os
import torch
from torchvision.utils import make_grid
from skimage.color import rgb2hsv, hsv2rgb

def img2tensor(imgs, bgr2rgb=True, float32=True):
    """Numpy array to tensor.

    Args:
        imgs (list[ndarray] | ndarray): Input images.
        bgr2rgb (bool): Whether to change bgr to rgb.
        float32 (bool): Whether to change to float32.

    Returns:
        list[tensor] | tensor: Tensor images. If returned results only have
            one element, just return tensor.
    """

    def _totensor(img, bgr2rgb, float32):
        if img.shape[2] == 3 and bgr2rgb:
            if img.dtype == 'float64':
                img = img.astype('float32')
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = torch.from_numpy(img.transpose(2, 0, 1))
        if float32:
            img = img.float()
        return img

    if isinstance(imgs, list):
        return [_totensor(img, bgr2rgb, float32) for img in imgs]
    else:
        return _totensor(imgs, bgr2rgb, float32)

def tensor2img(tensor, rgb2bgr=True, out_type=np.uint8, min_max=(0, 1)):
    """Convert torch Tensors into image numpy arrays.

    After clamping to [min, max], values will be normalized to [0, 1].

    Args:
        tensor (Tensor or list[Tensor]): Accept shapes:
            1) 4D mini-batch Tensor of shape (B x 3/1 x H x W);
            2) 3D Tensor of shape (3/1 x H x W);
            3) 2D Tensor of shape (H x W).
            Tensor channel should be in RGB order.
        rgb2bgr (bool): Whether to change rgb to bgr.
        out_type (numpy type): output types. If ``np.uint8``, transform outputs
            to uint8 type with range [0, 255]; otherwise, float type with
            range [0, 1]. Default: ``np.uint8``.
        min_max (tuple[int]): min and max values for clamp.

    Returns:
        (Tensor or list): 3D ndarray of shape (H x W x C) OR 2D ndarray of
        shape (H x W). The channel order is BGR.
    """
    if not (torch.is_tensor(tensor) or (isinstance(tensor, list) and all(torch.is_tensor(t) for t in tensor))):
        raise TypeError(f'tensor or list of tensors expected, got {type(tensor)}')

    if torch.is_tensor(tensor):
        tensor = [tensor]
    result = []
    for _tensor in tensor:
        _tensor = _tensor.squeeze(0).float().detach().cpu().clamp_(*min_max)
        _tensor = (_tensor - min_max[0]) / (min_max[1] - min_max[0])

        n_dim = _tensor.dim()
        if n_dim == 4:
            img_np = make_grid(_tensor, nrow=int(math.sqrt(_tensor.size(0))), normalize=False).numpy()
            img_np = img_np.transpose(1, 2, 0)
            if rgb2bgr:
                img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        elif n_dim == 3:
            img_np = _tensor.numpy()
            img_np = img_np.transpose(1, 2, 0)
            if img_np.shape[2] == 1:  # gray image
                img_np = np.squeeze(img_np, axis=2)
            else:
                if rgb2bgr:
                    img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        elif n_dim == 2:
            img_np = _tensor.numpy()
        else:
            raise TypeError(f'Only support 4D, 3D or 2D tensor. But received with dimension: {n_dim}')
        if out_type == np.uint8:
            # Unlike MATLAB, numpy.unit8() WILL NOT round by default.
            img_np = (img_np * 255.0).round()
        img_np = img_np.astype(out_type)
        result.append(img_np)
    if len(result) == 1:
        result = result[0]
    return result

def addnoiseback(nr_tensor, lq_tensor, ratio=0):
    nr_tensor[0] = nr_tensor[0] * (1-ratio) + lq_tensor[0] * ratio
    return nr_tensor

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

def pwl_l2h_03c(img):
    pwl_x = np.array([0, 512, 1024, 2048, 3072, 4096, 5632, 6912, 
                      8448, 9984, 11264, 12288, 14336, 16128, 17152, 18176, 
                      19968, 21760, 24832, 27392, 31744, 35072, 37120, 38656, 
                      41472, 43264, 44800, 47360, 49408, 51456, 55296, 58112, 60928, 65535], np.float32)
    pwl_y = np.array([0, 512, 1024, 2048, 3072, 4096, 6144, 8192, 
                      12288, 16384, 24576, 32768, 49152, 65536, 98304, 131072,
                      196608, 262144, 393216, 524288, 786432, 1048576, 1310720, 1572864,
                      2097152, 2621440, 3145728, 4194304, 5242880, 6291456, 8388608, 10485760, 12582912, 16777216], np.float32)
    imgo = np.zeros_like(img)
    for i in range(0, 33):
        left = pwl_x[i]
        right = pwl_x[i+1]
        left_o = pwl_y[i]
        right_o = pwl_y[i+1]

        imgo = np.where((img > left) & (img <= right), (img - left) * (right_o - left_o) / (right - left) + left_o, imgo)
    return imgo

def pwl_l2h_es3_20b(img):
    pwl_y = np.array([0, 4864//16, 8000//16, 16000//16, 32000//16, 64000//16, 144000//16, 320000//16, 480000//16, 800000//16, 1120000//16, 2240000//16, 4000000//16, 8000000//16, 12000000//16, 16777215//16], np.float32)
    pwl_x = np.array([0, 4864, 6656, 9984, 12288, 16128, 18688, 23296, 26368, 32000, 35840, 42240, 46848, 54784, 60160, 65535], np.float32)
    imgo = np.zeros_like(img)
    for i in range(0, 15):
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

def blc_for928(img, bl_val):
    img_24b = pwl_l2h_es3(img)
    img_24bl = np.clip((img_24b - bl_val)*16, 0, 16777215) #x16 for 928 expander
    img_16b = pwl_h2l_es3(img_24bl)
    return np.clip(np.floor(img_16b + 0.5), 0, 65535).astype(np.uint16)

def raw2rgb(tensor, out_type=np.uint8, min_max=(0, 1), sensor_no='es2', wi_bl_en=False):
    """Convert torch Tensors into image numpy arrays.

    After clamping to [min, max], values will be normalized to [0, 1].

    Args:
        tensor (Tensor or list[Tensor]): Accept shapes:
            1) 4D mini-batch Tensor of shape (B x 3/1 x H x W);
            2) 3D Tensor of shape (3/1 x H x W);
            3) 2D Tensor of shape (H x W).
            Tensor channel should be in RGB order.
        rgb2bgr (bool): Whether to change rgb to bgr.
        out_type (numpy type): output types. If ``np.uint8``, transform outputs
            to uint8 type with range [0, 255]; otherwise, float type with
            range [0, 1]. Default: ``np.uint8``.
        min_max (tuple[int]): min and max values for clamp.

    Returns:
        (Tensor or list): 3D ndarray of shape (H x W x C) OR 2D ndarray of
        shape (H x W). The channel order is BGR.
    """
    if wi_bl_en:
        # tensor[0] = tensor[0] + 239/65535
        bl = np.array([ 240, 240, 240, 240])   #np.array([ 0, 0, 0, 0]) #([6.043391092, 6.5228594, 6.732135987, 5.561059327])
    else:
        bl = np.array([ 0, 0, 0, 0]) 
    img_rgb = demosaic(tensor[0])
    hei, wid = [1552, 1936]
    
    
    
    img_rgb = img_rgb[:hei, :wid, :]
    
    #Sat enhance
    # img_hsv = rgb2hsv(img_rgb)
    # img_hsv[:,:,1] = np.clip(img_hsv[:,:,1] * 1.2, 0, 1)
    # img_rgb = hsv2rgb(img_hsv)
    
    if out_type == np.uint8:
        # Unlike MATLAB, numpy.unit8() WILL NOT round by default.
        #pwl
        if 'es2' == sensor_no:
            img_rgb = pwl_l2h(np.clip(np.floor(img_rgb*4095+0.5),0,4095))/(2**24 -1)
            bl = bl/4095
        elif 'es3' == sensor_no:
            if 1:
                img_rgb = np.floor(pwl_l2h_es3(np.clip(np.floor(img_rgb*65535+0.5),0,65535))+0.5)/(2**24 -1)
                bl = bl/(2**24 -1)
            else:
                img_rgb = np.floor(pwl_l2h_es3_20b(np.clip(np.floor(img_rgb*65535+0.5),0,65535))+0.5)/(2**20 -1)
                bl = bl * 0
        elif '03c' == sensor_no:
            img_rgb = np.floor(pwl_l2h_03c(np.clip(np.floor(img_rgb*65535+0.5),0,65535))+0.5)/(2**24 -1)
            bl = bl/(2**24 -1)
            

        #blc
        
        img_rgb[:,:,0] = np.clip(img_rgb[:,:,0] - bl[0],0,1)
        img_rgb[:,:,1] = np.clip(img_rgb[:,:,1] - ((bl[1]+bl[2])/2),0,1)
        img_rgb[:,:,2] = np.clip(img_rgb[:,:,2] - bl[3],0,1)
        # print('r/g:', np.mean(img_rgb[0:100,500:600,0])/np.mean(img_rgb[0:100,500:600,1]))
        # print('b/g:', np.mean(img_rgb[0:100,500:600,2])/np.mean(img_rgb[0:100,500:600,1]))

        #Gamma
        if img_rgb.shape[1]>400:
            dgain = 0.35 / np.mean(img_rgb)
        else:            
            dgain = 2**12
        # dgain = 100
        img_rgb = np.clip(img_rgb*dgain, 0, 1)
        img_rgb = img_rgb**(1/2.2)
        img_np = np.clip(np.floor(img_rgb * 255 + 0.5), 0, 255)
        img_np = img_np.astype(out_type)
        if 'es3' == sensor_no:
            img_np =  img_np[:,:,::-1]

    return img_np #
def tensor2img_fast(tensor, rgb2bgr=True, min_max=(0, 1)):
    """This implementation is slightly faster than tensor2img.
    It now only supports torch tensor with shape (1, c, h, w).

    Args:
        tensor (Tensor): Now only support torch tensor with (1, c, h, w).
        rgb2bgr (bool): Whether to change rgb to bgr. Default: True.
        min_max (tuple[int]): min and max values for clamp.
    """
    output = tensor.squeeze(0).detach().clamp_(*min_max).permute(1, 2, 0)
    output = (output - min_max[0]) / (min_max[1] - min_max[0]) * 255
    output = output.type(torch.uint8).cpu().numpy()
    if rgb2bgr:
        output = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
    return output

def imfrombytes(content, flag='color', float32=False):
    """Read an image from bytes.

    Args:
        content (bytes): Image bytes got from files or other streams.
        flag (str): Flags specifying the color type of a loaded image,
            candidates are `color`, `grayscale` and `unchanged`.
        float32 (bool): Whether to change to float32., If True, will also norm
            to [0, 1]. Default: False.

    Returns:
        ndarray: Loaded image array.
    """
    img_np = np.frombuffer(content, np.uint8)
    imread_flags = {'color': cv2.IMREAD_COLOR, 'grayscale': cv2.IMREAD_GRAYSCALE, 'unchanged': cv2.IMREAD_UNCHANGED}
    img = cv2.imdecode(img_np, imread_flags[flag])
    if float32:
        img = img.astype(np.float32) / 255.
    return img

def imwrite(img, file_path, params=None, auto_mkdir=True):
    """Write image to file.

    Args:
        img (ndarray): Image array to be written.
        file_path (str): Image file path.
        params (None or list): Same as opencv's :func:`imwrite` interface.
        auto_mkdir (bool): If the parent folder of `file_path` does not exist,
            whether to create it automatically.

    Returns:
        bool: Successful or not.
    """
    if auto_mkdir:
        dir_name = os.path.abspath(os.path.dirname(file_path))
        os.makedirs(dir_name, exist_ok=True)
    ok = cv2.imwrite(file_path, img, params)
    if not ok:
        raise IOError('Failed in writing images.')

def crop_border(imgs, crop_border):
    """Crop borders of images.

    Args:
        imgs (list[ndarray] | ndarray): Images with shape (h, w, c).
        crop_border (int): Crop border for each end of height and weight.

    Returns:
        list[ndarray]: Cropped images.
    """
    if crop_border == 0:
        return imgs
    else:
        if isinstance(imgs, list):
            return [v[crop_border:-crop_border, crop_border:-crop_border, ...] for v in imgs]
        else:
            return imgs[crop_border:-crop_border, crop_border:-crop_border, ...]

def demosaic(raw_tensor):
    out_arr = raw_tensor.cpu().detach().numpy()
    bat, cha, hei, wid = out_arr.shape
    out_rgb = np.zeros((hei*2, wid*2, 3), dtype=np.float32)
    out_rgb[:,:,0] = cv2.resize(out_arr[0,0,:,:], (wid*2, hei*2), interpolation=cv2.INTER_LINEAR)
    out_rgb[:,:,2] = cv2.resize(out_arr[0,3,:,:], (wid*2, hei*2), interpolation=cv2.INTER_LINEAR)
    out_rgb[:,:,1] = (cv2.resize(out_arr[0,1,:,:], (wid*2, hei*2), interpolation=cv2.INTER_LINEAR) + cv2.resize(out_arr[0,2,:,:], (wid*2, hei*2), interpolation=cv2.INTER_LINEAR))/2
    return out_rgb

def demosaic_np(out_arr):
    bat, cha, hei, wid = out_arr.shape
    out_rgb = np.zeros((hei*2, wid*2, 3), dtype=np.float32)
    out_rgb[:,:,0] = cv2.resize(out_arr[0,0,:,:], (wid*2, hei*2), interpolation=cv2.INTER_LINEAR)
    out_rgb[:,:,2] = cv2.resize(out_arr[0,3,:,:], (wid*2, hei*2), interpolation=cv2.INTER_LINEAR)
    out_rgb[:,:,1] = (cv2.resize(out_arr[0,1,:,:], (wid*2, hei*2), interpolation=cv2.INTER_LINEAR) + cv2.resize(out_arr[0,2,:,:], (wid*2, hei*2), interpolation=cv2.INTER_LINEAR))/2
    return out_rgb
