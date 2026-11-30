import torch.nn as nn
import torch
from torch.nn import functional as F
import torch.nn.functional as fnn
from torch.autograd import Variable
import numpy as np
from torchvision import models
from utils.registry import LOSS_REGISTRY
from collections import OrderedDict
from archs.vgg_arch import VGGFeatureExtractor
import cv2

class DM(torch.nn.Module):
    def __init__(self, requires_grad=False):
        super(DM, self).__init__()
        
        self.dm = nn.Conv2d(4, 3, 1, padding=0)
        
        if not requires_grad:
            for param in self.parameters():
                param.requires_grad = False
                
                
        for k, v in self.named_parameters():     
            if 'weight' in k:
                v.data = v.data*0
                v.data[0, 0] = 1
                v.data[1, 1] = 0.5
                v.data[1, 2] = 0.5
                v.data[2, 3] = 1
            if 'bias' in k:
                v.data = v.data*0
    def forward(self, X):
        return self.dm(X)
    

@LOSS_REGISTRY.register()
class PerceptualFeature(nn.Module):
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
        super(PerceptualFeature, self).__init__()
        self.perceptual_weight = perceptual_weight
        self.style_weight = style_weight
        self.layer_weights = layer_weights
        self.vgg = VGGFeatureExtractor(
            layer_name_list=list(layer_weights.keys()),
            vgg_type=vgg_type,
            use_input_norm=use_input_norm,
            range_norm=range_norm,
            remove_pooling=False)
        
    #     perceptual_opt:
    # type: PerceptualLoss
    # layer_weights:
    #   'conv5_4': 1  # before relu
    # vgg_type: vgg19
    # use_input_norm: true
    # range_norm: false
    # perceptual_weight: 1.0
    # style_weight: 0
    # criterion: l1

    def forward(self, x):
        """Forward function.

        Args:
            x (Tensor): Input tensor with shape (n, c, h, w).
            gt (Tensor): Ground-truth tensor with shape (n, c, h, w).

        Returns:
            Tensor: Forward results.
        """
        # extract vgg features
        x_features = self.vgg(x)

        return x_features

@LOSS_REGISTRY.register()
class ContrastLoss(nn.Module):
    def __init__(self, layer_weights, loss_weight=1.0, ablation=False):

        super(ContrastLoss, self).__init__()
        # layer_weight=OrderedDict()
        # layer_weight[0] = ['conv5_4', 1]
        # 
        self.vgg = PerceptualFeature(layer_weights=layer_weights).cuda()
        self.convert = DM().cuda()
        self.l1 = nn.L1Loss()
        # self.weights = [1]
        self.ab = ablation
        self.loss_weight = loss_weight
        self.layer_weights = layer_weights

    def forward(self, pred, target, input):
        a_vgg, p_vgg, n_vgg = self.vgg(self.convert(pred)), self.vgg(self.convert(target)), self.vgg(self.convert(input))
        loss = 0
        for k in a_vgg.keys():
            d_ap = self.l1(a_vgg[k], p_vgg[k])
            if not self.ab:
                d_an = self.l1(a_vgg[k], n_vgg[k])
                contrastive = d_ap / (d_an + 1e-7)
            else:
                contrastive = d_ap

            loss  += contrastive
        return self.loss_weight * loss

@LOSS_REGISTRY.register()
class VGGLoss(nn.Module):
    def __init__(self, layer_weights, loss_weight=1.0, ablation=False):

        super(VGGLoss, self).__init__()
        # layer_weight=OrderedDict()
        # layer_weight[0] = ['conv5_4', 1]
        # 
        self.vgg = PerceptualFeature(layer_weights=layer_weights).cuda()
        self.convert = DM().cuda()
        self.l1 = nn.L1Loss()
        # self.weights = [1]
        self.ab = ablation
        self.loss_weight = loss_weight
        self.layer_weights = layer_weights

    def forward(self, pred, target):
        pred = (pred*10)**(1/2.2)
        target = (target*10)**(1/2.2)
        a_vgg, p_vgg = self.vgg(self.convert(pred)), self.vgg(self.convert(target))
        if 0:
            for i in range(64):
                tg_vgg_fea = p_vgg['relu1_2'][0,i].cpu().detach().numpy()
                pr_vgg_fea = a_vgg['relu1_2'][0,i].cpu().detach().numpy()
                if np.max(tg_vgg_fea) > 0:
                    tg_vgg_fea = np.clip(np.round((tg_vgg_fea/np.max(tg_vgg_fea))*255), 0, 255) 
                if np.max(pr_vgg_fea) > 0:
                    pr_vgg_fea = np.clip(np.round((pr_vgg_fea/np.max(pr_vgg_fea))*255), 0, 255) 
                cv2.imwrite('/home/b0250/01_code/Oritek-master-Pruning/dump/target_vgg_fea_' + str(i).zfill(2)+'.png', tg_vgg_fea)
                cv2.imwrite('/home/b0250/01_code/Oritek-master-Pruning/dump/pred_vgg_fea_' + str(i).zfill(2)+'.png', pr_vgg_fea)
                    
        loss = 0
        for k in a_vgg.keys():
            contrastive = self.l1(a_vgg[k], p_vgg[k])
            loss  += contrastive
        return self.loss_weight * loss
