import torch
from torch import nn
from torch.nn import functional as F

from utils.registry import LOSS_REGISTRY


@LOSS_REGISTRY.register()
class MapL1Loss(nn.Module):
    """L1 loss after applying a fixed edge/detail map to prediction and GT."""

    def __init__(self,
                 loss_weight=1.0,
                 reduction='mean',
                 edge_weight=1.0,
                 detail_weight=0.75):
        super(MapL1Loss, self).__init__()
        if reduction not in ('none', 'mean', 'sum'):
            raise ValueError(
                f'Unsupported reduction mode: {reduction}. '
                "Supported ones are: ('none', 'mean', 'sum')")
        self.loss_weight = loss_weight
        self.reduction = reduction
        self.edge_weight = edge_weight
        self.detail_weight = detail_weight

    def forward(self, pred, target, detail_map, **kwargs):
        if pred.shape != target.shape:
            raise ValueError(
                f'Prediction/target shape mismatch: {pred.shape} vs {target.shape}')
        if detail_map.ndim != 4 or detail_map.shape[0] != pred.shape[0]:
            raise ValueError(
                f'Expected map shape [N, 1|2, H, W], got {detail_map.shape}')
        if detail_map.shape[-2:] != pred.shape[-2:]:
            raise ValueError(
                f'Prediction/map spatial mismatch: {pred.shape} vs {detail_map.shape}')

        if detail_map.shape[1] == 1:
            combined_map = detail_map * self.edge_weight
        elif detail_map.shape[1] == 2:
            edge = detail_map[:, 0:1] * self.edge_weight
            detail = detail_map[:, 1:2] * self.detail_weight
            combined_map = torch.maximum(edge, detail)
        else:
            raise ValueError(
                f'Expected one or two map channels, got {detail_map.shape[1]}')

        combined_map = combined_map.detach().clamp(0, 1)
        return self.loss_weight * F.l1_loss(
            pred * combined_map,
            target * combined_map,
            reduction=self.reduction)
