import torch
from torch import nn as nn
from torch.nn import functional as F

from archs.vgg_arch import VGGFeatureExtractor
from utils.registry import LOSS_REGISTRY
from .loss_util import weighted_loss

_reduction_modes = ['none', 'mean', 'sum']

@weighted_loss
def l1_loss(pred, target):
    return F.l1_loss(pred, target, reduction='none')

@weighted_loss
def logl1_loss(pred, target, eps=1e-6):
    """Log L1 loss: log(|pred - target| + 1)"""
    return torch.log(torch.abs(pred - target) + eps + 1)

@weighted_loss
def mse_loss(pred, target):
    return F.mse_loss(pred, target, reduction='none')

@weighted_loss
def charbonnier_loss(pred, target, eps=1e-12):
    return torch.sqrt((pred - target)**2 + eps)

@LOSS_REGISTRY.register()
class L1Loss(nn.Module):
    """L1 (mean absolute error, MAE) loss.

    Args:
        loss_weight (float): Loss weight for L1 loss. Default: 1.0.
        reduction (str): Specifies the reduction to apply to the output.
            Supported choices are 'none' | 'mean' | 'sum'. Default: 'mean'.
    """

    def __init__(self, loss_weight=1.0, reduction='mean'):
        super(L1Loss, self).__init__()
        if reduction not in ['none', 'mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. Supported ones are: {_reduction_modes}')

        self.loss_weight = loss_weight
        self.reduction = reduction
        self.black_level = black_level

    def forward(self, pred, target, weight=None, **kwargs):
        """
        Args:
            pred (Tensor): of shape (N, C, H, W). Predicted tensor.
            target (Tensor): of shape (N, C, H, W). Ground truth tensor.
            weight (Tensor, optional): of shape (N, C, H, W). Element-wise weights. Default: None.
        """
        return self.loss_weight * l1_loss(pred, target, weight, reduction=self.reduction)

@LOSS_REGISTRY.register()
class L1BetaLoss(nn.Module):
    """L1 (mean absolute error, MAE) loss.

    Args:
        loss_weight (float): Loss weight for L1 loss. Default: 1.0.
        reduction (str): Specifies the reduction to apply to the output.
            Supported choices are 'none' | 'mean' | 'sum'. Default: 'mean'.
    """

    def __init__(self, loss_weight=1.0, reduction='mean'):
        super(L1BetaLoss, self).__init__()
        if reduction not in ['none', 'mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. Supported ones are: {_reduction_modes}')

        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, pred, target, weight=None, **kwargs):
        """
        Args:
            pred (Tensor): of shape (N, C, H, W). Predicted tensor.
            target (Tensor): of shape (N, C, H, W). Ground truth tensor.
            weight (Tensor, optional): of shape (N, C, H, W). Element-wise weights. Default: None.
        """
        tmp = (l1_loss(pred[:,0], target[:,0], weight, reduction=self.reduction) + \
                l1_loss(pred[:,3], target[:,3], weight, reduction=self.reduction) + \
                l1_loss(pred[:,1:3], target[:,1:3], weight, reduction=self.reduction))/3
        return self.loss_weight * l1_loss(pred, target, weight, reduction=self.reduction)

@LOSS_REGISTRY.register()
class NlinearBetaL1Loss(nn.Module):
    """Nonlinear L1 (mean absolute error, MAE) loss.

    Args:
        loss_weight (float): Loss weight for L1 loss. Default: 1.0.
        reduction (str): Specifies the reduction to apply to the output.
            Supported choices are 'none' | 'mean' | 'sum'. Default: 'mean'.
    """
    def __init__(self, loss_weight=1.0, reduction='mean', gamma_eps=0.0):
        super(NlinearBetaL1Loss, self).__init__()
        if reduction not in ['none', 'mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. Supported ones are: {_reduction_modes}')

        self.loss_weight = loss_weight
        self.reduction = reduction
        self.gamma_eps = gamma_eps

    def forward(self, pred, target, weight=None, **kwargs):
        """
        Args:
            pred (Tensor): of shape (N, C, H, W). Predicted tensor.
            target (Tensor): of shape (N, C, H, W). Ground truth tensor.
            weight (Tensor, optional): of shape (N, C, H, W). Element-wise weights. Default: None.
        """
        # clip到0以上避免负数导致nan
        # pred = torch.clamp(((pred-447/4096)*5+447/4096),min=0)**(1/2.2)
        # target = torch.clamp(((target-447/4096)*5+447/4096),min=0)**(1/2.2)
        if self.gamma_eps > 0:
            pred = (torch.clamp(pred * 10, min=0) + self.gamma_eps)**(1/2.2)
            target = (torch.clamp(target * 10, min=0) + self.gamma_eps)**(1/2.2)
        else:
            pred = (pred * 10)**(1/2.2)
            target = (target * 10)**(1/2.2)
        # pred = (pred*10)
        # target = (target*10)
        # pred = (pred)**(1/2.2)
        # target = (target)**(1/2.2)
        # return self.loss_weight * l1_loss(pred, target, weight, reduction=self.reduction)
        tmp = (l1_loss(pred[:,0], target[:,0], weight, reduction=self.reduction) + \
                l1_loss(pred[:,3], target[:,3], weight, reduction=self.reduction) + \
                l1_loss(pred[:,1:3], target[:,1:3], weight, reduction=self.reduction))/3
        return self.loss_weight * tmp

    # def forward(self, pred, target, weight=None, **kwargs):
    #     """
    #     Args:
    #         pred (Tensor): of shape (N, C, H, W). Predicted tensor.
    #         target (Tensor): of shape (N, C, H, W). Ground truth tensor.
    #         weight (Tensor, optional): of shape (N, C, H, W). Element-wise weights. Default: None.
    #     """
    #     pred = (pred*10)**(1/2.2)
    #     target = (target*10)**(1/2.2)
    #     # pred = (pred)**(1/2.2)
    #     # target = (target)**(1/2.2)
    #     # return self.loss_weight * l1_loss(pred, target, weight, reduction=self.reduction)
    #     tmp = (l1_loss(pred[:,0], target[:,0], weight, reduction=self.reduction) + \
    #             l1_loss(pred[:,3], target[:,3], weight, reduction=self.reduction) + \
    #             l1_loss(pred[:,1:3], target[:,1:3], weight, reduction=self.reduction))/3
    #     return self.loss_weight * tmp

@LOSS_REGISTRY.register()
class NlinearBetaL1LossSigned(nn.Module):
    """Nonlinear L1 loss with sign preservation for negative values.

    Applies gamma correction while preserving sign for negative values.
    This ensures gradients can flow through negative values without NaN.

    Args:
        loss_weight (float): Loss weight. Default: 1.0.
        reduction (str): Specifies the reduction. Supported: 'none' | 'mean' | 'sum'. Default: 'mean'.
    """
    def __init__(self, loss_weight=1.0, reduction='mean'):
        super(NlinearBetaL1LossSigned, self).__init__()
        if reduction not in ['none', 'mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. Supported ones are: {_reduction_modes}')

        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, pred, target, weight=None, **kwargs):
        """
        Args:
            pred (Tensor): of shape (N, C, H, W). Predicted tensor.
            target (Tensor): of shape (N, C, H, W). Ground truth tensor.
            weight (Tensor, optional): of shape (N, C, H, W). Element-wise weights. Default: None.
        """
        # Preserve sign: apply gamma correction to absolute value, then restore sign
        pred_sign = torch.sign(pred)
        target_sign = torch.sign(target)
        pred = pred_sign * (torch.abs(pred) ** (1 / 2.2))
        target = target_sign * (torch.abs(target) ** (1 / 2.2))
        return self.loss_weight * l1_loss(pred, target, weight, reduction=self.reduction)

@LOSS_REGISTRY.register()
class RGGBColorLoss(nn.Module):
    """Low-frequency color consistency loss for 4-channel Bayer raw in RGGB order.

    The loss first removes black level, optionally maps to a nonlinear domain, then
    low-pass filters the 4-channel raw before comparing chroma relations:
    1. R-G difference
    2. B-G difference
    3. Gr-Gb balance

    Args:
        loss_weight (float): Loss weight. Default: 1.0.
        reduction (str): Specifies the reduction. Supported: 'none' | 'mean' | 'sum'. Default: 'mean'.
        black_level (float): Black level to subtract before computing color loss. Default: 0.0.
        use_gamma (bool): Apply the same nonlinear domain used by the pixel loss. Default: True.
        scale (float): Pre-gamma scaling factor. Default: 10.0.
        gamma (float): Gamma exponent denominator. Default: 2.2.
        gamma_eps (float): Small positive bias added before safe gamma to avoid huge gradients near zero. Default: 1e-4.
        green_balance_weight (float): Extra weight for Gr/Gb consistency. Default: 0.5.
        lowpass_kernel_size (int): Avg-pool kernel size for low-frequency color constraint. Default: 5.
    """

    def __init__(self,
                 loss_weight=1.0,
                 reduction='mean',
                 black_level=0.0,
                 use_gamma=True,
                 scale=10.0,
                 gamma=2.2,
                 gamma_eps=1e-4,
                 green_balance_weight=0.5,
                 lowpass_kernel_size=5):
        super(RGGBColorLoss, self).__init__()
        if reduction not in ['none', 'mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. Supported ones are: {_reduction_modes}')

        self.loss_weight = loss_weight
        self.reduction = reduction
        self.black_level = black_level
        self.use_gamma = use_gamma
        self.scale = scale
        self.gamma = gamma
        self.gamma_eps = gamma_eps
        self.green_balance_weight = green_balance_weight
        self.lowpass_kernel_size = max(1, int(lowpass_kernel_size))
        if self.lowpass_kernel_size % 2 == 0:
            self.lowpass_kernel_size += 1

    def _lowpass(self, x):
        if self.lowpass_kernel_size <= 1:
            return x
        pad = self.lowpass_kernel_size // 2
        return F.avg_pool2d(x, kernel_size=self.lowpass_kernel_size, stride=1, padding=pad)

    def forward(self, pred, target, weight=None, black_level=None, **kwargs):
        if pred.size(1) != 4 or target.size(1) != 4:
            raise ValueError('RGGBColorLoss expects 4-channel input in RGGB order.')

        # Prefer the per-sample, per-RGGB-channel black level supplied by the
        # dataset. The configured scalar is retained only as a generic fallback.
        black_level = self.black_level if black_level is None else black_level
        if torch.is_tensor(black_level):
            black_level = black_level.to(device=pred.device, dtype=pred.dtype)

        pred = pred - black_level
        target = target - black_level

        if self.use_gamma:
            pred = (torch.clamp(pred * self.scale, min=0) + self.gamma_eps) ** (1 / self.gamma)
            target = (torch.clamp(target * self.scale, min=0) + self.gamma_eps) ** (1 / self.gamma)

        pred = self._lowpass(pred)
        target = self._lowpass(target)

        pred_r = pred[:, 0:1]
        pred_gr = pred[:, 1:2]
        pred_gb = pred[:, 2:3]
        pred_b = pred[:, 3:4]
        target_r = target[:, 0:1]
        target_gr = target[:, 1:2]
        target_gb = target[:, 2:3]
        target_b = target[:, 3:4]

        pred_g = (pred_gr + pred_gb) * 0.5
        target_g = (target_gr + target_gb) * 0.5

        loss_rg = l1_loss(pred_r - pred_g, target_r - target_g, weight, reduction=self.reduction)
        loss_bg = l1_loss(pred_b - pred_g, target_b - target_g, weight, reduction=self.reduction)
        loss_gg = l1_loss(pred_gr - pred_gb, target_gr - target_gb, weight, reduction=self.reduction)

        loss = (loss_rg + loss_bg + self.green_balance_weight * loss_gg) / (2 + self.green_balance_weight)
        return self.loss_weight * loss

@LOSS_REGISTRY.register()
class L1LossDark(nn.Module):
    """Nonlinear L1 (mean absolute error, MAE) loss.

    Args:
        loss_weight (float): Loss weight for L1 loss. Default: 1.0.
        reduction (str): Specifies the reduction to apply to the output.
            Supported choices are 'none' | 'mean' | 'sum'. Default: 'mean'.
    """
    def __init__(self, loss_weight=1.0, reduction='mean'):
        super(L1LossDark, self).__init__()
        if reduction not in ['none', 'mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. Supported ones are: {_reduction_modes}')

        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, pred, target, weight=None, **kwargs):
        """
        Args:
            pred (Tensor): of shape (N, C, H, W). Predicted tensor.
            target (Tensor): of shape (N, C, H, W). Ground truth tensor.
            weight (Tensor, optional): of shape (N, C, H, W). Element-wise weights. Default: None.
        """

        pred = (pred)**(1/2.2)
        target = (target)**(1/2.2)

        threshold = 0.2
        luminance = target.mean(dim=1, keepdim=True)
        wgt = threshold / (luminance + 1e-6)
        wgt = torch.clamp(wgt, min=1.0, max=10.0)
        # mask_dark = (luminance <= threshold)
        # wgt = torch.ones_like(luminance)
        # wgt[mask_dark] = 10

        # loss_map = (l1_loss(pred[:,0], target[:,0], weight, reduction='none') + \
        #         l1_loss(pred[:,3], target[:,3], weight, reduction='none') + \
        #         l1_loss(pred[:,1:3], target[:,1:3], weight, reduction='none').mean(dim=1))/3
        loss_map = l1_loss(pred, target, weight, reduction='none')
        # loss_map = torch.abs(pred - target)
        loss_map = (loss_map * wgt)
        tmp = loss_map.mean()

        # tmp = l1_loss(pred, target, weight, reduction=self.reduction)

        return self.loss_weight * tmp

@LOSS_REGISTRY.register()
class LinearL1Loss(nn.Module):
    """Nonlinear L1 (mean absolute error, MAE) loss.

    Args:
        loss_weight (float): Loss weight for L1 loss. Default: 1.0.
        reduction (str): Specifies the reduction to apply to the output.
            Supported choices are 'none' | 'mean' | 'sum'. Default: 'mean'.
    """
    def __init__(self, loss_weight=1.0, reduction='mean'):
        super(LinearL1Loss, self).__init__()
        if reduction not in ['none', 'mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. Supported ones are: {_reduction_modes}')

        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, pred, target, weight=None, **kwargs):
        """
        Args:
            pred (Tensor): of shape (N, C, H, W). Predicted tensor.
            target (Tensor): of shape (N, C, H, W). Ground truth tensor.
            weight (Tensor, optional): of shape (N, C, H, W). Element-wise weights. Default: None.
        """
        pred = pred*10
        target = target*10
        return self.loss_weight * l1_loss(pred, target, weight, reduction=self.reduction)

@LOSS_REGISTRY.register()
class FrmDiffLoss(nn.Module):
    """Nonlinear L1 (mean absolute error, MAE) loss.

    Args:
        loss_weight (float): Loss weight for L1 loss. Default: 1.0.
        reduction (str): Specifies the reduction to apply to the output.
            Supported choices are 'none' | 'mean' | 'sum'. Default: 'mean'.
    """
    def __init__(self, loss_weight=1.0, reduction='mean'):
        super(FrmDiffLoss, self).__init__()
        if reduction not in ['none', 'mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. Supported ones are: {_reduction_modes}')

        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, pred_cur, pred_pre, target_cur, target_pre, weight=None, **kwargs):
        """
        Args:
            pred (Tensor): of shape (N, C, H, W). Predicted tensor.
            target (Tensor): of shape (N, C, H, W). Ground truth tensor.
            weight (Tensor, optional): of shape (N, C, H, W). Element-wise weights. Default: None.
        """
        pred_cur = (pred_cur*10)**(1/2.2)
        pred_pre = (pred_pre*10)**(1/2.2)
        target_cur = (target_cur*10)**(1/2.2)
        target_pre = (target_pre*10)**(1/2.2)
        pred_diff = pred_cur - pred_pre
        target_diff = target_cur - target_pre

        return self.loss_weight * l1_loss(pred_diff, target_diff, weight, reduction=self.reduction)

@LOSS_REGISTRY.register()
class FrmDiffBetaLoss(nn.Module):
    """Nonlinear L1 (mean absolute error, MAE) loss.

    Args:
        loss_weight (float): Loss weight for L1 loss. Default: 1.0.
        reduction (str): Specifies the reduction to apply to the output.
            Supported choices are 'none' | 'mean' | 'sum'. Default: 'mean'.
    """
    def __init__(self, loss_weight=1.0, reduction='mean', gamma_eps=0.0):
        super(FrmDiffBetaLoss, self).__init__()
        if reduction not in ['none', 'mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. Supported ones are: {_reduction_modes}')

        self.loss_weight = loss_weight
        self.reduction = reduction
        self.gamma_eps = gamma_eps

    def forward(self, pred_cur, pred_pre, target_cur, target_pre, weight=None, **kwargs):
        """
        Args:
            pred (Tensor): of shape (N, C, H, W). Predicted tensor.
            target (Tensor): of shape (N, C, H, W). Ground truth tensor.
            weight (Tensor, optional): of shape (N, C, H, W). Element-wise weights. Default: None.
        """

        # pred_cur = torch.clamp(((pred_cur-447/4096)*5+447/4096), min=0)**(1/2.2)
        # pred_pre = torch.clamp(((pred_pre-447/4096)*5+447/4096), min=0)**(1/2.2)
        # target_cur = torch.clamp(((target_cur-447/4096)*5+447/4096), min=0)**(1/2.2)
        # target_pre = torch.clamp(((target_pre-447/4096)*5+447/4096), min=0)**(1/2.2)
        if self.gamma_eps > 0:
            pred_cur = (torch.clamp(pred_cur * 10, min=0) + self.gamma_eps)**(1/2.2)
            pred_pre = (torch.clamp(pred_pre * 10, min=0) + self.gamma_eps)**(1/2.2)
            target_cur = (torch.clamp(target_cur * 10, min=0) + self.gamma_eps)**(1/2.2)
            target_pre = (torch.clamp(target_pre * 10, min=0) + self.gamma_eps)**(1/2.2)
        else:
            pred_cur = (pred_cur * 10)**(1/2.2)
            pred_pre = (pred_pre * 10)**(1/2.2)
            target_cur = (target_cur * 10)**(1/2.2)
            target_pre = (target_pre * 10)**(1/2.2)
        # pred_cur = (pred_cur*10)
        # pred_pre = (pred_pre*10)
        # target_cur = (target_cur*10)
        # target_pre = (target_pre*10)
        # pred_cur = (pred_cur)**(1/2.2)
        # pred_pre = (pred_pre)**(1/2.2)
        # target_cur = (target_cur)**(1/2.2)
        # target_pre = (target_pre)**(1/2.2)
        pred_diff = pred_cur - pred_pre
        target_diff = target_cur - target_pre
        loss = (l1_loss(pred_diff[0], target_diff[0], reduction=self.reduction) +
                l1_loss(pred_diff[3], target_diff[3], reduction=self.reduction) +\
                l1_loss(pred_diff[1:3], target_diff[1:3], reduction=self.reduction))/3
        return self.loss_weight * loss

@LOSS_REGISTRY.register()
class FrmDiffBetaLossSigned(nn.Module):
    """Frame difference loss with sign preservation for negative values.

    Applies gamma correction while preserving sign for negative values.

    Args:
        loss_weight (float): Loss weight. Default: 1.0.
        reduction (str): Specifies the reduction. Supported: 'none' | 'mean' | 'sum'. Default: 'mean'.
    """
    def __init__(self, loss_weight=1.0, reduction='mean'):
        super(FrmDiffBetaLossSigned, self).__init__()
        if reduction not in ['none', 'mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. Supported ones are: {_reduction_modes}')

        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, pred_cur, pred_pre, target_cur, target_pre, weight=None, **kwargs):
        """
        Args:
            pred_cur, pred_pre: Predicted tensors for current and previous frames.
            target_cur, target_pre: Ground truth tensors for current and previous frames.
        """
        # Preserve sign: apply gamma correction to absolute value, then restore sign
        pred_cur_sign = torch.sign(pred_cur)
        pred_pre_sign = torch.sign(pred_pre)
        target_cur_sign = torch.sign(target_cur)
        target_pre_sign = torch.sign(target_pre)

        pred_cur = pred_cur_sign * (torch.abs(pred_cur) ** (1 / 2.2))
        pred_pre = pred_pre_sign * (torch.abs(pred_pre) ** (1 / 2.2))
        target_cur = target_cur_sign * (torch.abs(target_cur) ** (1 / 2.2))
        target_pre = target_pre_sign * (torch.abs(target_pre) ** (1 / 2.2))

        pred_diff = pred_cur - pred_pre
        target_diff = target_cur - target_pre
        loss = (l1_loss(pred_diff[0], target_diff[0], reduction=self.reduction) +
                l1_loss(pred_diff[3], target_diff[3], reduction=self.reduction) +
                l1_loss(pred_diff[1:3], target_diff[1:3], reduction=self.reduction)) / 3
        return self.loss_weight * loss

@LOSS_REGISTRY.register()
class FrmDiffYLoss(nn.Module):
    """Nonlinear L1 (mean absolute error, MAE) loss.

    Args:
        loss_weight (float): Loss weight for L1 loss. Default: 1.0.
        reduction (str): Specifies the reduction to apply to the output.
            Supported choices are 'none' | 'mean' | 'sum'. Default: 'mean'.
    """
    def __init__(self, loss_weight=1.0, reduction='mean'):
        super(FrmDiffYLoss, self).__init__()
        if reduction not in ['none', 'mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. Supported ones are: {_reduction_modes}')

        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, pred_cur, pred_pre, target_cur, target_pre, weight=None, **kwargs):
        """
        Args:
            pred (Tensor): of shape (N, C, H, W). Predicted tensor.
            target (Tensor): of shape (N, C, H, W). Ground truth tensor.
            weight (Tensor, optional): of shape (N, C, H, W). Element-wise weights. Default: None.
        """
        pred_cur_y = pred_cur[0] * 0.299 + pred_cur[3] * 0.114 + (pred_cur[1] + pred_cur[2]) *0.587/ 2
        pred_cur_y = (pred_cur_y*10)**(1/2.2)
        pred_pre_y = pred_pre[0] * 0.299 + pred_pre[3] * 0.114 + (pred_pre[1] + pred_pre[2]) *0.587/ 2
        pred_pre_y = (pred_pre_y*10)**(1/2.2)

        target_cur_y = target_cur[0] * 0.299 + target_cur[3] * 0.114 + (target_cur[1] + target_cur[2]) *0.587/ 2
        target_cur_y = (target_cur_y*10)**(1/2.2)
        target_pre_y = target_pre[0] * 0.299 + target_pre[3] * 0.114 + (target_pre[1] + target_pre[2]) *0.587/ 2
        target_pre_y = (target_pre_y*10)**(1/2.2)

        pred_diff = pred_cur_y - pred_pre_y
        target_diff = target_cur_y - target_pre_y
        # loss = (l1_loss(pred_diff[0], target_diff[0], reduction=self.reduction) +
        #         l1_loss(pred_diff[3], target_diff[3], reduction=self.reduction) +\
        #         l1_loss(pred_diff[1:3], target_diff[1:3], reduction=self.reduction))/3
        return self.loss_weight * l1_loss(pred_diff, target_diff, reduction=self.reduction)

@LOSS_REGISTRY.register()
class LinearFrmDiffLoss(nn.Module):
    """Nonlinear L1 (mean absolute error, MAE) loss.

    Args:
        loss_weight (float): Loss weight for L1 loss. Default: 1.0.
        reduction (str): Specifies the reduction to apply to the output.
            Supported choices are 'none' | 'mean' | 'sum'. Default: 'mean'.
    """
    def __init__(self, loss_weight=1.0, reduction='mean'):
        super(LinearFrmDiffLoss, self).__init__()
        if reduction not in ['none', 'mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. Supported ones are: {_reduction_modes}')

        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, pred_cur, pred_pre, target_cur, target_pre, weight=None, **kwargs):
        """
        Args:
            pred (Tensor): of shape (N, C, H, W). Predicted tensor.
            target (Tensor): of shape (N, C, H, W). Ground truth tensor.
            weight (Tensor, optional): of shape (N, C, H, W). Element-wise weights. Default: None.
        """
        # pred_cur = (pred_cur*10)**(1/2.2)
        # pred_pre = (pred_pre*10)**(1/2.2)
        # target_cur = (target_cur*10)**(1/2.2)
        # target_pre = (target_pre*10)**(1/2.2)
        pred_diff = pred_cur - pred_pre
        target_diff = target_cur - target_pre

        return self.loss_weight * l1_loss(pred_diff, target_diff, weight, reduction=self.reduction)

@LOSS_REGISTRY.register()
class FrmDiffWLoss(nn.Module):
    """Nonlinear L1 (mean absolute error, MAE) loss.

    Args:
        loss_weight (float): Loss weight for L1 loss. Default: 1.0.
        reduction (str): Specifies the reduction to apply to the output.
            Supported choices are 'none' | 'mean' | 'sum'. Default: 'mean'.
    """
    def __init__(self, loss_weight=1.0, reduction='mean'):
        super(FrmDiffWLoss, self).__init__()
        if reduction not in ['none', 'mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. Supported ones are: {_reduction_modes}')

        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, pred_cur, pred_pre, target_cur, target_pre, weight=None, **kwargs):
        """
        Args:
            pred (Tensor): of shape (N, C, H, W). Predicted tensor.
            target (Tensor): of shape (N, C, H, W). Ground truth tensor.
            weight (Tensor, optional): of shape (N, C, H, W). Element-wise weights. Default: None.
        """
        pred_cur = pred_cur + 1e-5
        pred_pre = pred_pre + 1e-5
        pred_cur = (pred_cur*10)**(1/2.2)
        pred_pre = (pred_pre*10)**(1/2.2)
        target_cur = (pred_cur*10)**(1/2.2)
        target_pre = (pred_pre*10)**(1/2.2)
        pred_diff = pred_cur - pred_pre
        target_diff = target_cur - target_pre

        return self.loss_weight * l1_loss(pred_diff, target_diff, weight, reduction=self.reduction)

@LOSS_REGISTRY.register()
class MSGLoss(nn.Module):
    def __init__(self, loss_weight=1.0):
        super(MSGLoss, self).__init__()
        self.avgdownsampling = nn.AvgPool2d(2, stride=2)
        self.GradLoss0 = GradientLoss()
        self.GradLoss1 = GradientLoss()
        self.GradLoss2 = GradientLoss()
        self.loss_weight = loss_weight
    def forward(self, est_img, gt_img):
        est_img = (est_img*10)**(1/2.2)
        gt_img = (gt_img*10)**(1/2.2)
        tmp_est_img1 = self.avgdownsampling(est_img)
        tmp_gt_img1 = self.avgdownsampling(gt_img)
        tmp_est_img2 = self.avgdownsampling(tmp_est_img1)
        tmp_gt_img2 = self.avgdownsampling(tmp_gt_img1)

        MSGLoss0 = self.GradLoss0(est_img, gt_img)
        MSGLoss1 = self.GradLoss1(tmp_est_img1, tmp_gt_img1)
        MSGLoss2 = self.GradLoss2(tmp_est_img2, tmp_gt_img2)
        return self.loss_weight * (MSGLoss0 + MSGLoss1 + MSGLoss2)

@LOSS_REGISTRY.register()
class MSGBetaLoss(nn.Module):
    def __init__(self, loss_weight=1.0, gamma_eps=0.0):
        super(MSGBetaLoss, self).__init__()
        self.avgdownsampling = nn.AvgPool2d(2, stride=2)
        self.GradLoss0 = GradientLoss()
        self.GradLoss1 = GradientLoss()
        self.GradLoss2 = GradientLoss()
        self.loss_weight = loss_weight
        self.gamma_eps = gamma_eps

    def get_gt_gradient_maps(self, gt_img):
        """Return the exact GT tensors differentiated at each MSG scale."""
        with torch.no_grad():
            if self.gamma_eps > 0:
                gt_gamma = (torch.clamp(gt_img * 10, min=0) + self.gamma_eps)**(1/2.2)
            else:
                gt_gamma = (gt_img * 10)**(1/2.2)

            scales = [gt_gamma]
            scales.append(self.avgdownsampling(scales[-1]))
            scales.append(self.avgdownsampling(scales[-1]))

            maps = []
            for scale_index, image in enumerate(scales):
                maps.append({
                    'scale_index': scale_index,
                    'gamma_gt': image,
                    'grad_h': image[:, :, 1:, :] - image[:, :, :-1, :],
                    'grad_w': image[:, :, :, 1:] - image[:, :, :, :-1]
                })
            return maps

    def forward(self, est_img, gt_img):
        if self.gamma_eps > 0:
            est_img = (torch.clamp(est_img * 10, min=0) + self.gamma_eps)**(1/2.2)
            gt_img = (torch.clamp(gt_img * 10, min=0) + self.gamma_eps)**(1/2.2)
        else:
            est_img = (est_img * 10)**(1/2.2)
            gt_img = (gt_img * 10)**(1/2.2)
        tmp_est_img1 = self.avgdownsampling(est_img)
        tmp_gt_img1 = self.avgdownsampling(gt_img)
        tmp_est_img2 = self.avgdownsampling(tmp_est_img1)
        tmp_gt_img2 = self.avgdownsampling(tmp_gt_img1)

        MSGLoss0 = (self.GradLoss0(est_img[:,0].unsqueeze(1), gt_img[:,0].unsqueeze(1)) +\
                    self.GradLoss0(est_img[:,3].unsqueeze(1), gt_img[:,3].unsqueeze(1)) +\
                    self.GradLoss0(est_img[:,1:3], gt_img[:,1:3]))/3
        MSGLoss1 = (self.GradLoss1(tmp_est_img1[:,0].unsqueeze(1), tmp_gt_img1[:,0].unsqueeze(1)) +\
                    self.GradLoss1(tmp_est_img1[:,3].unsqueeze(1), tmp_gt_img1[:,3].unsqueeze(1)) +\
                    self.GradLoss1(tmp_est_img1[:,1:3], tmp_gt_img1[:,1:3]))/3
        MSGLoss2 = (self.GradLoss2(tmp_est_img2[:,0].unsqueeze(1), tmp_gt_img2[:,0].unsqueeze(1)) +\
                    self.GradLoss2(tmp_est_img2[:,3].unsqueeze(1), tmp_gt_img2[:,3].unsqueeze(1)) +\
                    self.GradLoss2(tmp_est_img2[:,1:3], tmp_gt_img2[:,1:3]))/3
        return self.loss_weight * (MSGLoss0 + MSGLoss1 + MSGLoss2)/3

@LOSS_REGISTRY.register()
class MSGBetaLossSigned(nn.Module):
    """Multi-scale gradient loss with sign preservation for negative values.

    Applies gamma correction while preserving sign for negative values.

    Args:
        loss_weight (float): Loss weight. Default: 1.0.
    """
    def __init__(self, loss_weight=1.0):
        super(MSGBetaLossSigned, self).__init__()
        self.avgdownsampling = nn.AvgPool2d(2, stride=2)
        self.GradLoss0 = GradientLoss()
        self.GradLoss1 = GradientLoss()
        self.GradLoss2 = GradientLoss()
        self.loss_weight = loss_weight

    def forward(self, est_img, gt_img):
        # Preserve sign: apply gamma correction to absolute value, then restore sign
        est_sign = torch.sign(est_img)
        gt_sign = torch.sign(gt_img)
        est_img = est_sign * (torch.abs(est_img) ** (1 / 2.2))
        gt_img = gt_sign * (torch.abs(gt_img) ** (1 / 2.2))

        tmp_est_img1 = self.avgdownsampling(est_img)
        tmp_gt_img1 = self.avgdownsampling(gt_img)
        tmp_est_img2 = self.avgdownsampling(tmp_est_img1)
        tmp_gt_img2 = self.avgdownsampling(tmp_gt_img1)

        MSGLoss0 = (self.GradLoss0(est_img[:,0].unsqueeze(1), gt_img[:,0].unsqueeze(1)) +\
                    self.GradLoss0(est_img[:,3].unsqueeze(1), gt_img[:,3].unsqueeze(1)) +\
                    self.GradLoss0(est_img[:,1:3], gt_img[:,1:3]))/3
        MSGLoss1 = (self.GradLoss1(tmp_est_img1[:,0].unsqueeze(1), tmp_gt_img1[:,0].unsqueeze(1)) +\
                    self.GradLoss1(tmp_est_img1[:,3].unsqueeze(1), tmp_gt_img1[:,3].unsqueeze(1)) +\
                    self.GradLoss1(tmp_est_img1[:,1:3], tmp_gt_img1[:,1:3]))/3
        MSGLoss2 = (self.GradLoss2(tmp_est_img2[:,0].unsqueeze(1), tmp_gt_img2[:,0].unsqueeze(1)) +\
                    self.GradLoss2(tmp_est_img2[:,3].unsqueeze(1), tmp_gt_img2[:,3].unsqueeze(1)) +\
                    self.GradLoss2(tmp_est_img2[:,1:3], tmp_gt_img2[:,1:3]))/3
        return self.loss_weight * (MSGLoss0 + MSGLoss1 + MSGLoss2)/3

def gaussian(window_size, sigma):
    gauss = torch.Tensor([torch.exp(torch.tensor(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2))) for x in range(window_size)])
    return gauss / gauss.sum()

def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    return window

def _ssim(img1, img2, window, channel, size_average=True):
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    # Data range [0, 1]
    img1 = img1 * 4095  # Convert to [0, 4095] for 12-bit RAW
    img2 = img2 * 4095

    mu1 = F.conv2d(img1, window, padding=window.size(-1)//2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window.size(-1)//2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window.size(-1)//2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window.size(-1)//2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window.size(-1)//2, groups=channel) - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(dim=(1, 2, 3))

@LOSS_REGISTRY.register()
class SSIMLoss(nn.Module):
    """SSIM (Structural Similarity Index) Loss for RAW images.

    Args:
        loss_weight (float): Loss weight. Default: 1.0.
        window_size (int): Window size for SSIM computation. Default: 11.
    """
    def __init__(self, loss_weight=1.0, window_size=11):
        super(SSIMLoss, self).__init__()
        self.loss_weight = loss_weight
        self.window_size = window_size

    def forward(self, pred, target):
        """
        Args:
            pred: Predicted images, shape (B, C, H, W), range [0, 1]
            target: Ground truth images, shape (B, C, H, W), range [0, 1]
        """
        channel = pred.size(1)
        window = create_window(self.window_size, channel).to(pred.device)

        ssim_value = _ssim(pred, target, window, channel, size_average=True)
        # Convert SSIM to loss: SSIM=1 means identical, so loss=0
        ssim_loss = (1 - ssim_value) / 2
        return self.loss_weight * ssim_loss

@LOSS_REGISTRY.register()
class SSGLoss(nn.Module):
    def __init__(self, loss_weight=1.0):
        super(SSGLoss, self).__init__()
        self.avgdownsampling = nn.AvgPool2d(2, stride=2)
        self.GradLoss0 = GradientLoss()
        self.GradLoss1 = GradientLoss()
        self.GradLoss2 = GradientLoss()
        self.loss_weight = loss_weight
    def forward(self, est_img, gt_img):
        est_img = (est_img*10)**(1/2.2)
        gt_img = (gt_img*10)**(1/2.2)

        MSGLoss0 = self.GradLoss0(est_img, gt_img)
        return self.loss_weight * MSGLoss0

@LOSS_REGISTRY.register()
class LinearMSGLoss(nn.Module):
    def __init__(self, loss_weight=1.0):
        super(LinearMSGLoss, self).__init__()
        self.avgdownsampling = nn.AvgPool2d(2, stride=2)
        self.GradLoss0 = GradientLoss()
        self.GradLoss1 = GradientLoss()
        self.GradLoss2 = GradientLoss()
        self.loss_weight = loss_weight
    def forward(self, est_img, gt_img):
        tmp_est_img1 = self.avgdownsampling(est_img)
        tmp_gt_img1 = self.avgdownsampling(gt_img)
        tmp_est_img2 = self.avgdownsampling(tmp_est_img1)
        tmp_gt_img2 = self.avgdownsampling(tmp_gt_img1)

        MSGLoss0 = self.GradLoss0(est_img, gt_img)
        MSGLoss1 = self.GradLoss1(tmp_est_img1, tmp_gt_img1)
        MSGLoss2 = self.GradLoss2(tmp_est_img2, tmp_gt_img2)
        return self.loss_weight * (MSGLoss0 + MSGLoss1 + MSGLoss2)

@LOSS_REGISTRY.register()
class BMSGLoss(nn.Module):
    def __init__(self, loss_weight=1.0):
        super(BMSGLoss, self).__init__()
        self.avgdownsampling = nn.AvgPool2d(2, stride=2)
        self.GradLoss0 = GradientLoss()
        self.GradLoss1 = GradientLoss()
        self.GradLoss2 = GradientLoss()
        self.loss_weight = loss_weight
    def forward(self, est_img, gt_img):
        est_img = (est_img*10)**(1/2.2)
        gt_img = (gt_img*10)**(1/2.2)
        tmp_est_img1 = self.avgdownsampling(est_img)
        tmp_gt_img1 = self.avgdownsampling(gt_img)
        tmp_est_img2 = self.avgdownsampling(tmp_est_img1)
        tmp_gt_img2 = self.avgdownsampling(tmp_gt_img1)

        MSGLoss0_r = self.GradLoss0(est_img[:,0].unsqueeze(1), gt_img[:,0].unsqueeze(1))
        MSGLoss1_r = self.GradLoss1(tmp_est_img1[:,0].unsqueeze(1), tmp_gt_img1[:,0].unsqueeze(1))
        MSGLoss2_r = self.GradLoss2(tmp_est_img2[:,0].unsqueeze(1), tmp_gt_img2[:,0].unsqueeze(1))

        MSGLoss0_g = (self.GradLoss0(est_img[:,1].unsqueeze(1), gt_img[:,1].unsqueeze(1)) + self.GradLoss0(est_img[:,2].unsqueeze(1), gt_img[:,2].unsqueeze(1)))/2
        MSGLoss1_g = (self.GradLoss1(tmp_est_img1[:,1].unsqueeze(1), tmp_gt_img1[:,1].unsqueeze(1)) + self.GradLoss1(tmp_est_img1[:,2].unsqueeze(1), tmp_gt_img1[:,2].unsqueeze(1)))/2
        MSGLoss2_g = (self.GradLoss2(tmp_est_img2[:,1].unsqueeze(1), tmp_gt_img2[:,1].unsqueeze(1)) + self.GradLoss2(tmp_est_img2[:,2].unsqueeze(1), tmp_gt_img2[:,2].unsqueeze(1)))/2

        MSGLoss0_b = self.GradLoss0(est_img[:,3].unsqueeze(1), gt_img[:,3].unsqueeze(1))
        MSGLoss1_b = self.GradLoss1(tmp_est_img1[:,3].unsqueeze(1), tmp_gt_img1[:,3].unsqueeze(1))
        MSGLoss2_b = self.GradLoss2(tmp_est_img2[:,3].unsqueeze(1), tmp_gt_img2[:,3].unsqueeze(1))

        return self.loss_weight * (MSGLoss0_r + MSGLoss1_r + MSGLoss2_r + MSGLoss0_g + MSGLoss1_g + MSGLoss2_g + MSGLoss0_b + MSGLoss1_b + MSGLoss2_b)/3

class GradientLoss(nn.Module):
    def __init__(self):
        super(GradientLoss, self).__init__()

    def _tensor_size(self, x):
        return x.size()[1] * x.size()[2] * x.size()[3]
    def forward(self, est_img, gt_img):
        B, C, H, W = est_img.size()
        count_h = self._tensor_size(est_img[:,:,1:,:])
        count_w = self._tensor_size(est_img[:,:,:,1:])
        est_h_gard = est_img[:,:,1:,:] - est_img[:,:,:H-1,:]
        est_w_gard = est_img[:,:,:,1:] - est_img[:,:,:,:W-1]

        gt_h_gard = gt_img[:,:,1:,:] - gt_img[:,:,:H-1,:]
        gt_w_gard = gt_img[:,:,:,1:] - gt_img[:,:,:,:W-1]

        gradloss_h = torch.abs(est_h_gard - gt_h_gard).sum()
        gradloss_w = torch.abs(est_w_gard - gt_w_gard).sum()
        return ((gradloss_h/count_h) + (gradloss_w/count_w))/B

@LOSS_REGISTRY.register()
class MSELoss(nn.Module):
    """MSE (L2) loss.

    Args:
        loss_weight (float): Loss weight for MSE loss. Default: 1.0.
        reduction (str): Specifies the reduction to apply to the output.
            Supported choices are 'none' | 'mean' | 'sum'. Default: 'mean'.
    """

    def __init__(self, loss_weight=1.0, reduction='mean'):
        super(MSELoss, self).__init__()
        if reduction not in ['none', 'mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. Supported ones are: {_reduction_modes}')

        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, pred, target, weight=None, **kwargs):
        """
        Args:
            pred (Tensor): of shape (N, C, H, W). Predicted tensor.
            target (Tensor): of shape (N, C, H, W). Ground truth tensor.
            weight (Tensor, optional): of shape (N, C, H, W). Element-wise weights. Default: None.
        """
        return self.loss_weight * mse_loss(pred, target, weight, reduction=self.reduction)

@LOSS_REGISTRY.register()
class CosineLoss(nn.Module):
    """L1 (mean absolute error, MAE) loss.

    Args:
        loss_weight (float): Loss weight for Cosine loss. Default: 1.0.
        reduction (str): Specifies the reduction to apply to the output.
            Supported choices are 'none' | 'mean' | 'sum'. Default: 'mean'.
    """

    def __init__(self, loss_weight=1.0, reduction='mean'):
        super(CosineLoss, self).__init__()
        if reduction not in ['none', 'mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. Supported ones are: {_reduction_modes}')
        self.similarity = torch.nn.CosineSimilarity(dim=1, eps=1e-20)
        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, pred, target, weight=None, **kwargs):
        """
        Args:
            pred (Tensor): of shape (N, C, H, W). Predicted tensor.
            target (Tensor): of shape (N, C, H, W). Ground truth tensor.
            weight (Tensor, optional): of shape (N, C, H, W). Element-wise weights. Default: None.
        """
        pred = (pred*10)**(1/2.2)
        target = (target*10)**(1/2.2)
        tmp = (1 - self.similarity(pred, target)).mean()
        return self.loss_weight * tmp

@LOSS_REGISTRY.register()
class CharbonnierLoss(nn.Module):
    """Charbonnier loss (one variant of Robust L1Loss, a differentiable
    variant of L1Loss).

    Described in "Deep Laplacian Pyramid Networks for Fast and Accurate
        Super-Resolution".

    Args:
        loss_weight (float): Loss weight for L1 loss. Default: 1.0.
        reduction (str): Specifies the reduction to apply to the output.
            Supported choices are 'none' | 'mean' | 'sum'. Default: 'mean'.
        eps (float): A value used to control the curvature near zero. Default: 1e-12.
    """

    def __init__(self, loss_weight=1.0, reduction='mean', eps=1e-12):
        super(CharbonnierLoss, self).__init__()
        if reduction not in ['none', 'mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. Supported ones are: {_reduction_modes}')

        self.loss_weight = loss_weight
        self.reduction = reduction
        self.eps = eps

    def forward(self, pred, target, weight=None, **kwargs):
        """
        Args:
            pred (Tensor): of shape (N, C, H, W). Predicted tensor.
            target (Tensor): of shape (N, C, H, W). Ground truth tensor.
            weight (Tensor, optional): of shape (N, C, H, W). Element-wise weights. Default: None.
        """
        return self.loss_weight * charbonnier_loss(pred, target, weight, eps=self.eps, reduction=self.reduction)

@LOSS_REGISTRY.register()
class LogL1Loss(nn.Module):
    """Log L1 loss: log(|pred - target| + 1).

    This loss is more robust to outliers compared to L1 loss.

    Args:
        loss_weight (float): Loss weight for Log L1 loss. Default: 1.0.
        reduction (str): Specifies the reduction to apply to the output.
            Supported choices are 'none' | 'mean' | 'sum'. Default: 'mean'.
        eps (float): A small constant to avoid log(0). Default: 1e-6.
    """

    def __init__(self, loss_weight=1.0, reduction='mean', eps=1e-6):
        super(LogL1Loss, self).__init__()
        if reduction not in _reduction_modes:
            raise ValueError(f'Unsupported reduction mode: {reduction}. Supported ones are: {_reduction_modes}')

        self.loss_weight = loss_weight
        self.reduction = reduction
        self.eps = eps

    def forward(self, pred, target, weight=None, **kwargs):
        """
        Args:
            pred (Tensor): of shape (N, C, H, W). Predicted tensor.
            target (Tensor): of shape (N, C, H, W). Ground truth tensor.
            weight (Tensor, optional): of shape (N, C, H, W). Element-wise weights. Default: None.
        """
        return self.loss_weight * logl1_loss(pred, target, weight, eps=self.eps, reduction=self.reduction)

@LOSS_REGISTRY.register()
class WeightedTVLoss(L1Loss):
    """Weighted TV loss.

    Args:
        loss_weight (float): Loss weight. Default: 1.0.
    """

    def __init__(self, loss_weight=1.0, reduction='mean'):
        if reduction not in ['mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. Supported ones are: mean | sum')
        super(WeightedTVLoss, self).__init__()
        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, pred, weight=None):
        if weight is None:
            y_weight = None
            x_weight = None
        else:
            y_weight = weight[:, :, :-1, :]
            x_weight = weight[:, :, :, :-1]

        y_diff = super().forward(pred[:, :, :-1, :], pred[:, :, 1:, :], weight=y_weight)
        x_diff = super().forward(pred[:, :, :, :-1], pred[:, :, :, 1:], weight=x_weight)

        loss = x_diff + y_diff

        return self.loss_weight*loss

@LOSS_REGISTRY.register()
class PerceptualLoss(nn.Module):
    """Perceptual loss with commonly used style loss.

    Args:
        layer_weights (dict): The weight for each layer of vgg feature.
            Here is an example: {'conv5_4': 1.}, which means the conv5_4
            feature layer (before relu5_4) will be extracted with weight
            1.0 in calculating losses.
        vgg_type (str): The type of vgg network used as feature extractor.
            Default: 'vgg19'.
        use_input_norm (bool):  If True, normalize the input image in vgg.
            Default: True.
        range_norm (bool): If True, norm images with range [-1, 1] to [0, 1].
            Default: False.
        perceptual_weight (float): If `perceptual_weight > 0`, the perceptual
            loss will be calculated and the loss will multiplied by the
            weight. Default: 1.0.
        style_weight (float): If `style_weight > 0`, the style loss will be
            calculated and the loss will multiplied by the weight.
            Default: 0.
        criterion (str): Criterion used for perceptual loss. Default: 'l1'.
    """

    def __init__(self,
                 layer_weights,
                 vgg_type='vgg19',
                 use_input_norm=True,
                 range_norm=False,
                 perceptual_weight=1.0,
                 style_weight=0.,
                 criterion='l1'):
        super(PerceptualLoss, self).__init__()
        self.perceptual_weight = perceptual_weight
        self.style_weight = style_weight
        self.layer_weights = layer_weights
        self.vgg = VGGFeatureExtractor(
            layer_name_list=list(layer_weights.keys()),
            vgg_type=vgg_type,
            use_input_norm=use_input_norm,
            range_norm=range_norm)

        self.criterion_type = criterion
        if self.criterion_type == 'l1':
            self.criterion = torch.nn.L1Loss()
        elif self.criterion_type == 'l2':
            self.criterion = torch.nn.MSELoss()
        elif self.criterion_type == 'fro':
            self.criterion = None
        else:
            raise NotImplementedError(f'{criterion} criterion has not been supported.')

    def forward(self, x, gt):
        """Forward function.

        Args:
            x (Tensor): Input tensor with shape (n, c, h, w).
            gt (Tensor): Ground-truth tensor with shape (n, c, h, w).

        Returns:
            Tensor: Forward results.
        """
        # extract vgg features
        x_features = self.vgg(x)
        gt_features = self.vgg(gt.detach())

        # calculate perceptual loss
        if self.perceptual_weight > 0:
            percep_loss = 0
            for k in x_features.keys():
                if self.criterion_type == 'fro':
                    percep_loss += torch.norm(x_features[k] - gt_features[k], p='fro') * self.layer_weights[k]
                else:
                    percep_loss += self.criterion(x_features[k], gt_features[k]) * self.layer_weights[k]
            percep_loss *= self.perceptual_weight
        else:
            percep_loss = None

        # calculate style loss
        if self.style_weight > 0:
            style_loss = 0
            for k in x_features.keys():
                if self.criterion_type == 'fro':
                    style_loss += torch.norm(
                        self._gram_mat(x_features[k]) - self._gram_mat(gt_features[k]), p='fro') * self.layer_weights[k]
                else:
                    style_loss += self.criterion(self._gram_mat(x_features[k]), self._gram_mat(
                        gt_features[k])) * self.layer_weights[k]
            style_loss *= self.style_weight
        else:
            style_loss = None

        return percep_loss, style_loss

    def _gram_mat(self, x):
        """Calculate Gram matrix.

        Args:
            x (torch.Tensor): Tensor with shape of (n, c, h, w).

        Returns:
            torch.Tensor: Gram matrix.
        """
        n, c, h, w = x.size()
        features = x.view(n, c, w * h)
        features_t = features.transpose(1, 2)
        gram = features.bmm(features_t) / (c * h * w)
        return gram

@LOSS_REGISTRY.register()
class FFTLoss(nn.Module):
    def __init__(self, loss_weight=1.0, reduction='mean'):
        super(FFTLoss, self).__init__()
        self.loss_weight = loss_weight
        self.criterion = torch.nn.L1Loss(reduction=reduction)

    def forward(self, pred, target):
        pred_fft = torch.fft.rfft2(pred)
        target_fft = torch.fft.rfft2(target)

        pred_fft = torch.stack([pred_fft.real, pred_fft.imag], dim=-1)
        target_fft = torch.stack([target_fft.real, target_fft.imag], dim=-1)

        return self.loss_weight * self.criterion(pred_fft, target_fft)

@LOSS_REGISTRY.register()
class FFTBetaLoss(nn.Module):
    def __init__(self, loss_weight=1.0, reduction='mean'):
        super(FFTBetaLoss, self).__init__()
        self.loss_weight = loss_weight
        # self.criterion = torch.nn.L1Loss(reduction=reduction)
        self.reduction = reduction

    def forward(self, pred, target, weight=None, **kwargs):
        pred = (pred*10)**(1/2.2)
        target = (target*10)**(1/2.2)
        pred_fft = torch.fft.rfft2(pred)
        target_fft = torch.fft.rfft2(target)

        pred_fft = torch.stack([pred_fft.real, pred_fft.imag], dim=-1)
        target_fft = torch.stack([target_fft.real, target_fft.imag], dim=-1)
        tmp = (l1_loss(pred_fft[:,0], target_fft[:,0], weight, reduction=self.reduction) + \
                l1_loss(pred_fft[:,3], target_fft[:,3], weight, reduction=self.reduction) + \
                l1_loss(pred_fft[:,1:3], target_fft[:,1:3], weight, reduction=self.reduction))/3
        return self.loss_weight * tmp
