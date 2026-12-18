"""Binary boundary emphasis using the baseline's normalized distance map."""
import torch
import torch.nn.functional as F


def dice_loss_binary(logits, target, smooth=1.0):
    probs = torch.sigmoid(logits).clamp(1e-7, 1 - 1e-7)
    dims = (0, 2, 3)
    inter = torch.sum(probs * target, dims)
    denom = torch.sum(probs + target, dims)
    dice = (2 * inter + smooth) / (denom + smooth)
    return 1. - dice.mean()


def boundary_weights(target, distance, strength=1.0, sigma=0.05):
    if strength < 0 or sigma <= 0:
        raise ValueError("strength must be nonnegative and sigma must be positive")
    weights = 1.0 + strength * torch.exp(-distance.float().clamp_min(0) / sigma)
    # Empty and full masks have no internal foreground/background boundary.
    has_boundary = (target > 0.5).flatten(1).any(1) & (target <= 0.5).flatten(1).any(1)
    return torch.where(has_boundary[:, None, None, None], weights, torch.ones_like(weights))


class CombinedLoss(torch.nn.Module):
    def __init__(self, bce_weight=0.4, dice_weight=0.4, boundary_weight=0.2,
                 strength=1.0, sigma=0.05):
        super().__init__()
        self.w_main, self.w_dice, self.w_bnd = bce_weight, dice_weight, boundary_weight
        if strength < 0 or sigma <= 0:
            raise ValueError("Invalid boundary weight parameters")
        self.strength, self.sigma = strength, sigma

    def forward(self, logits, target, boundary_dist):
        if logits.shape != target.shape or target.shape != boundary_dist.shape or logits.shape[1] != 1:
            raise ValueError("Expected matching [B,1,H,W] binary tensors")
        logits, target = logits.float(), target.float()
        main = F.binary_cross_entropy_with_logits(logits, target)
        dice = dice_loss_binary(logits, target)
        weights = boundary_weights(target, boundary_dist, self.strength, self.sigma)
        boundary = (weights * F.binary_cross_entropy_with_logits(logits, target, reduction="none")).mean()
        total = self.w_main * main + self.w_dice * dice + self.w_bnd * boundary
        return total, main, dice, boundary
