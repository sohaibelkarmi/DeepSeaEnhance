"""
Metrics for underwater image enhancement and segmentation.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def dice_coefficient(
    logits: torch.Tensor,
    target: torch.Tensor,
    num_classes: Optional[int] = None,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """
    Computes soft Dice score for multi-class segmentation.
    Args:
        logits: shape (N, C, H, W)
        target: shape (N, H, W) with integer labels
    """
    if num_classes is None:
        num_classes = logits.shape[1]
    probs = torch.softmax(logits, dim=1)
    target_onehot = F.one_hot(target.long(), num_classes=num_classes).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    intersection = torch.sum(probs * target_onehot, dims)
    cardinality = torch.sum(probs + target_onehot, dims)
    dice = (2.0 * intersection + epsilon) / (cardinality + epsilon)
    return dice.mean()


def mean_iou(logits: torch.Tensor, target: torch.Tensor, num_classes: Optional[int] = None) -> torch.Tensor:
    if num_classes is None:
        num_classes = logits.shape[1]
    preds = torch.argmax(logits, dim=1)
    ious = []
    for cls in range(num_classes):
        pred_mask = preds == cls
        target_mask = target == cls
        intersection = (pred_mask & target_mask).float().sum()
        union = (pred_mask | target_mask).float().sum()
        if union == 0:
            continue
        ious.append(intersection / (union + 1e-6))
    if not ious:
        return torch.tensor(0.0, device=logits.device)
    return torch.stack(ious).mean()


def mse_loss(pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    if mask is None:
        return F.mse_loss(pred, target)
    masked = mask > 0.5
    if masked.sum() == 0:
        return torch.tensor(0.0, device=pred.device)
    return F.mse_loss(pred[masked], target[masked])


def l1_loss(pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    if mask is None:
        return F.l1_loss(pred, target)
    masked = mask > 0.5
    if masked.sum() == 0:
        return torch.tensor(0.0, device=pred.device)
    return F.l1_loss(pred[masked], target[masked])


def ssim(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11, channel: int = 3) -> torch.Tensor:
    """
    Simplified SSIM implementation for 2D images (batch, channel, height, width).
    Inputs must be scaled to [0, 1].
    """
    K1, K2 = 0.01, 0.03
    L = 1.0
    C1 = (K1 * L) ** 2
    C2 = (K2 * L) ** 2
    padding = window_size // 2
    mu_pred = F.avg_pool2d(pred, kernel_size=window_size, stride=1, padding=padding)
    mu_target = F.avg_pool2d(target, kernel_size=window_size, stride=1, padding=padding)

    sigma_pred = F.avg_pool2d(pred * pred, kernel_size=window_size, stride=1, padding=padding) - mu_pred * mu_pred
    sigma_target = F.avg_pool2d(target * target, kernel_size=window_size, stride=1, padding=padding) - mu_target * mu_target
    sigma_cross = F.avg_pool2d(pred * target, kernel_size=window_size, stride=1, padding=padding) - mu_pred * mu_target

    numerator = (2 * mu_pred * mu_target + C1) * (2 * sigma_cross + C2)
    denominator = (mu_pred.pow(2) + mu_target.pow(2) + C1) * (sigma_pred + sigma_target + C2)
    ssim_map = numerator / (denominator + 1e-6)
    return ssim_map.mean()


def psnr(pred: torch.Tensor, target: torch.Tensor, max_val: float = 1.0) -> torch.Tensor:
    mse = F.mse_loss(pred, target)
    if mse == 0:
        return torch.tensor(100.0, device=pred.device)
    return 20 * torch.log10(max_val / torch.sqrt(mse))


def _uicm(image: torch.Tensor) -> torch.Tensor:
    """
    UICM component of UIQM. Image expected shape (1, 3, H, W).
    """
    flat = image.view(3, -1)
    r, g, b = flat[0], flat[1], flat[2]
    rg = r - g
    yb = 0.5 * (r + g) - b
    return 0.299 * torch.sqrt(rg.var() + 1e-6) + 0.3 * torch.sqrt(yb.var() + 1e-6)


def _uism(image: torch.Tensor, sobel_kernel: torch.Tensor) -> torch.Tensor:
    grad = F.conv2d(image, sobel_kernel, padding=1, groups=3)
    return torch.log(grad.abs().mean() + 1e-6)


def _uiconm(image: torch.Tensor) -> torch.Tensor:
    mu = image.mean()
    sigma = image.std()
    return 0.28 * mu + 0.32 * sigma


def uiqm(pred: torch.Tensor) -> torch.Tensor:
    """
    Approximated Underwater Image Quality Measure (UIQM). Input must be in range [0, 1].
    """
    if pred.dim() == 3:
        pred = pred.unsqueeze(0)
    sobel_kernel = torch.tensor(
        [[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]],
        dtype=pred.dtype,
        device=pred.device,
    ).unsqueeze(1).repeat(3, 1, 1, 1)
    uicm_vals = []
    uism_vals = []
    uiconm_vals = []
    for batch_idx in range(pred.shape[0]):
        img = pred[batch_idx].unsqueeze(0)
        uicm_vals.append(_uicm(img))
        uism_vals.append(_uism(img, sobel_kernel))
        uiconm_vals.append(_uiconm(img))
    uicm_mean = torch.stack(uicm_vals).mean()
    uism_mean = torch.stack(uism_vals).mean()
    uiconm_mean = torch.stack(uiconm_vals).mean()
    return 0.0282 * uicm_mean + 0.2953 * uism_mean + 3.5753 * uiconm_mean
