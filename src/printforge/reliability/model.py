"""Small optional-PyTorch reliability baseline, not a pretrained CVRN model."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as functional

from printforge.reliability.features import FEATURE_NAMES, ReprojectionFeatures


class ReliabilityMLP(nn.Module):
    """Per-pixel MLP over reprojection evidence, with unnormalized output logits."""

    def __init__(self, hidden_channels: int = 16) -> None:
        super().__init__()
        if isinstance(hidden_channels, bool) or not isinstance(hidden_channels, int):
            raise ValueError("hidden_channels must be a positive integer")
        if hidden_channels <= 0:
            raise ValueError("hidden_channels must be a positive integer")
        self.hidden_channels = hidden_channels
        self.layers = nn.Sequential(
            nn.Linear(len(FEATURE_NAMES), hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim < 2 or features.shape[-1] != len(FEATURE_NAMES):
            raise ValueError("features must have shape (..., 4) with a sample dimension")
        if not features.is_floating_point() or not torch.isfinite(features).all():
            raise ValueError("features must be finite floating-point values")
        return self.layers(features).squeeze(-1)

    def confidence(self, features: torch.Tensor) -> torch.Tensor:
        """Return probabilities; callers control eval/no_grad for their workflow."""
        return torch.sigmoid(self(features))


def predict_confidence(
    model: ReliabilityMLP,
    features: ReprojectionFeatures,
) -> tuple[tuple[float, ...], ...]:
    """Produce a fusion-ready confidence image, zeroed at invalid depth pixels.

    This adapter requires no labels and preserves the model's training mode.
    The returned Python tuples can be passed directly to depth integration.
    """
    parameter = next(model.parameters())
    values = torch.tensor(features.values, dtype=parameter.dtype, device=parameter.device)
    valid_mask = torch.tensor(features.valid_mask, dtype=torch.bool, device=parameter.device)
    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            confidence = model.confidence(values).masked_fill(~valid_mask, 0.0)
            return tuple(tuple(row) for row in confidence.cpu().tolist())
    finally:
        model.train(was_training)


def masked_bce(
    logits: torch.Tensor,
    labels: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Mean BCE on valid samples; an empty mask yields a differentiable zero.

    Masked-out labels/logits may contain NaNs and never enter the BCE operation.
    No implicit shape broadcasting or numeric-mask coercion is allowed.
    """
    if logits.shape != labels.shape or logits.shape != valid_mask.shape:
        raise ValueError("logits, labels, and valid_mask must have identical shapes")
    if valid_mask.dtype != torch.bool:
        raise ValueError("valid_mask must have boolean dtype")
    selected_logits, selected_labels = logits[valid_mask], labels[valid_mask]
    if not torch.isfinite(selected_logits).all() or not torch.isfinite(selected_labels).all():
        raise ValueError("valid logits and labels must be finite")
    if ((selected_labels < 0) | (selected_labels > 1)).any():
        raise ValueError("valid labels must be in [0, 1]")
    if selected_logits.numel() == 0:
        return selected_logits.sum()
    return functional.binary_cross_entropy_with_logits(selected_logits, selected_labels)
