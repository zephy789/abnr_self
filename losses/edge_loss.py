import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.registry import LOSS_REGISTRY
from losses.basic_loss import MSGBetaLoss

@LOSS_REGISTRY.register()
class EdgeAwareGradientLoss(nn.Module):
    """Edge-aware gradient loss with enhanced detail preservation.

    This loss focuses on preserving edges and fine details (like text, grids, patterns).
    It uses Sobel operators to detect edges and applies higher weights to edge regions.

    Args:
        loss_weight (float): Loss weight. Default: 1.0.
        edge_threshold (float): Threshold for edge detection. Default: 0.01.
        edge_weight (float): Weight multiplier for edge regions. Default: 3.0.
    """

    def __init__(self, loss_weight=1.0, edge_threshold=0.01, edge_weight=3.0):
        super(EdgeAwareGradientLoss, self).__init__()
        self.loss_weight = loss_weight
        self.edge_threshold = edge_threshold
        self.edge_weight = edge_weight

        # Sobel kernels for edge detection
        self.register_buffer('sobel_x', torch.tensor([
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1]
        ], dtype=torch.float32).unsqueeze(0).unsqueeze(0))

        self.register_buffer('sobel_y', torch.tensor([
            [-1, -2, -1],
            [0, 0, 0],
            [1, 2, 1]
        ], dtype=torch.float32).unsqueeze(0).unsqueeze(0))

    def _compute_gradient(self, x):
        """Compute gradient magnitude using Sobel operators."""
        # x: (B, C, H, W)
        B, C, H, W = x.shape

        # Apply Sobel filters for each channel separately
        grad_x_list = []
        grad_y_list = []
        for i in range(C):
            sobel_x = self.sobel_x.squeeze(0).squeeze(0)  # (3, 3)
            sobel_y = self.sobel_y.squeeze(0).squeeze(0)

            grad_x = F.conv2d(x[:, i:i+1], sobel_x.unsqueeze(0).unsqueeze(0), padding=1)
            grad_y = F.conv2d(x[:, i:i+1], sobel_y.unsqueeze(0).unsqueeze(0), padding=1)
            grad_x_list.append(grad_x)
            grad_y_list.append(grad_y)

        grad_x = torch.stack(grad_x_list, dim=1)  # (B, C, H, W)
        grad_y = torch.stack(grad_y_list, dim=1)

        # Gradient magnitude
        grad_mag = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-8)

        return grad_mag

    def forward(self, est_img, gt_img, **kwargs):
        """Compute edge-aware gradient loss.

        Args:
            est_img: Estimated image (B, C, H, W)
            gt_img: Ground truth image (B, C, H, W)

        Returns:
            Edge-aware gradient loss value
        """
        # Apply gamma correction for better perception
        est_img = (est_img * 10) ** (1 / 2.2)
        gt_img = (gt_img * 10) ** (1 / 2.2)

        # Compute gradients
        est_grad = self._compute_gradient(est_img)
        gt_grad = self._compute_gradient(gt_img)

        # Compute edge weight based on GT gradient magnitude
        # Higher weight for high-gradient regions (edges, text, grids)
        gt_grad_max = gt_grad.max(dim=1, keepdim=True)[0]  # Max across channels
        edge_weight_map = torch.where(
            gt_grad_max > self.edge_threshold,
            torch.full_like(gt_grad_max, self.edge_weight),
            torch.ones_like(gt_grad_max)
        )

        # Compute weighted L1 loss on gradients
        grad_diff = torch.abs(est_grad - gt_grad)
        weighted_grad_loss = grad_diff * edge_weight_map

        # Reduce loss
        loss = weighted_grad_loss.mean()

        return self.loss_weight * loss

@LOSS_REGISTRY.register()
class LaplacianEdgeLoss(nn.Module):
    """Laplacian-based edge loss for detail preservation.

    Uses Laplacian operator to detect edges and fine details,
    which is more sensitive to small variations than Sobel.

    Args:
        loss_weight (float): Loss weight. Default: 1.0.
        eps (float): Small constant for numerical stability. Default: 1e-8.
    """

    def __init__(self, loss_weight=1.0, eps=1e-8):
        super(LaplacianEdgeLoss, self).__init__()
        self.loss_weight = loss_weight
        self.eps = eps

        # Laplacian kernel (4-neighbor)
        self.register_buffer('laplacian', torch.tensor([
            [0, 1, 0],
            [1, -4, 1],
            [0, 1, 0]
        ], dtype=torch.float32).unsqueeze(0).unsqueeze(0))

    def _compute_laplacian(self, x):
        """Compute Laplacian response."""
        B, C, H, W = x.shape
        kernel = self.laplacian.squeeze(0).squeeze(0)  # (3, 3)

        # Apply Laplacian filter for each channel
        laplacian_list = []
        for i in range(C):
            lap = F.conv2d(x[:, i:i+1], kernel.unsqueeze(0).unsqueeze(0), padding=1)
            laplacian_list.append(lap)

        laplacian = torch.stack(laplacian_list, dim=1)  # (B, C, H, W)

        return torch.abs(laplacian)

    def forward(self, est_img, gt_img, **kwargs):
        """Compute Laplacian edge loss.

        Args:
            est_img: Estimated image (B, C, H, W)
            gt_img: Ground truth image (B, C, H, W)

        Returns:
            Laplacian edge loss value
        """
        # Apply gamma correction
        est_img = (est_img * 10) ** (1 / 2.2)
        gt_img = (gt_img * 10) ** (1 / 2.2)

        # Compute Laplacian responses
        est_lap = self._compute_laplacian(est_img)
        gt_lap = self._compute_laplacian(gt_img)

        # L1 loss on Laplacian responses
        loss = torch.abs(est_lap - gt_lap).mean()

        return self.loss_weight * loss

@LOSS_REGISTRY.register()
class HighFreqLoss(nn.Module):
    """High-frequency loss for detail preservation.

    This loss focuses on high-frequency components in the frequency domain,
    which corresponds to edges and fine details.

    Args:
        loss_weight (float): Loss weight. Default: 1.0.
        freq_ratio (float): Ratio of frequencies considered as high-frequency. Default: 0.5.
    """

    def __init__(self, loss_weight=1.0, freq_ratio=0.5):
        super(HighFreqLoss, self).__init__()
        self.loss_weight = loss_weight
        self.freq_ratio = freq_ratio

    def forward(self, pred, target, **kwargs):
        """Compute high-frequency loss.

        Args:
            pred: Predicted image (B, C, H, W)
            target: Ground truth image (B, C, H, W)

        Returns:
            High-frequency loss value
        """
        # Apply gamma correction
        pred = (pred * 10) ** (1 / 2.2)
        target = (target * 10) ** (1 / 2.2)

        B, C, H, W = pred.shape

        # Compute FFT
        pred_fft = torch.fft.rfft2(pred, dim=(-2, -1))
        target_fft = torch.fft.rfft2(target, dim=(-2, -1))

        # Get magnitude
        pred_mag = torch.abs(pred_fft)
        target_mag = torch.abs(target_fft)

        # Create high-frequency mask for FFT output shape
        w_fft = W // 2 + 1  # rfft reduces width
        h_freq = H // 2
        w_freq = w_fft // 2

        # Create coordinate grids for FFT output
        y = torch.arange(0, H, dtype=torch.float32, device=pred.device)
        x = torch.arange(0, w_fft, dtype=torch.float32, device=pred.device)
        y_grid, x_grid = torch.meshgrid(y, x, indexing='ij')

        # Distance from center
        dist = torch.sqrt((y_grid - h_freq) ** 2 + (x_grid - w_freq) ** 2 + 1e-8)
        max_dist = torch.sqrt(torch.tensor(h_freq ** 2 + w_freq ** 2, dtype=torch.float32, device=pred.device) + 1e-8)

        # Threshold for high frequencies
        threshold = max_dist * self.freq_ratio
        hf_mask = (dist > threshold).float()

        # Expand mask for batch and channel dimensions
        hf_mask = hf_mask.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)

        # Compute weighted loss (emphasize high frequencies)
        diff = torch.abs(pred_mag - target_mag)
        hf_loss = (diff * hf_mask).sum() / (hf_mask.sum() + 1e-8)

        return self.loss_weight * hf_loss

@LOSS_REGISTRY.register()
class EdgeDetailLoss(nn.Module):
    """Combined edge and detail loss.

    Combines multiple strategies for edge preservation:
    1. Gradient magnitude loss (MSG-like)
    2. Laplacian edge loss
    3. High-frequency FFT loss

    Args:
        loss_weight (float): Loss weight. Default: 1.0.
        grad_weight (float): Weight for gradient loss. Default: 0.5.
        laplacian_weight (float): Weight for Laplacian loss. Default: 0.3.
        hf_weight (float): Weight for high-frequency loss. Default: 0.2.
    """

    def __init__(self, loss_weight=1.0, grad_weight=0.5, laplacian_weight=0.3, hf_weight=0.2):
        super(EdgeDetailLoss, self).__init__()
        self.loss_weight = loss_weight

        # Create sub-losses
        self.grad_loss = MSGBetaLoss(loss_weight=grad_weight)
        self.laplacian_loss = LaplacianEdgeLoss(loss_weight=laplacian_weight)
        self.hf_loss = HighFreqLoss(loss_weight=hf_weight)

    def forward(self, est_img, gt_img, **kwargs):
        """Compute combined edge detail loss.

        Args:
            est_img: Estimated image (B, C, H, W)
            gt_img: Ground truth image (B, C, H, W)

        Returns:
            Combined edge detail loss value
        """
        grad_loss = self.grad_loss(est_img, gt_img)
        laplacian_loss = self.laplacian_loss(est_img, gt_img)
        hf_loss = self.hf_loss(est_img, gt_img)

        total_loss = grad_loss + laplacian_loss + hf_loss

        return self.loss_weight * total_loss
