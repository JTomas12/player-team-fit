"""Optional PyTorch adapter implementation extracted from the team trainer."""

import math
from typing import List

import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(
        self,
        base_layer: nn.Linear,
        r: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ):
        super().__init__()

        if not isinstance(base_layer, nn.Linear):
            raise TypeError("LoRALinear expects nn.Linear")

        self.base = base_layer
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r if r > 0 else 1.0
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        for p in self.base.parameters():
            p.requires_grad = False

        if r > 0:
            self.A = nn.Parameter(torch.zeros(r, self.in_features))
            self.B = nn.Parameter(torch.zeros(self.out_features, r))

            nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
            nn.init.zeros_(self.B)
        else:
            self.register_parameter("A", None)
            self.register_parameter("B", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)

        if self.r == 0:
            return out

        lora_out = (self.dropout(x) @ self.A.t()) @ self.B.t()
        return out + self.scaling * lora_out


def freeze_backbone(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad = False


def freeze_batchnorm(model: nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, nn.BatchNorm1d):
            m.eval()

            if m.weight is not None:
                m.weight.requires_grad = False

            if m.bias is not None:
                m.bias.requires_grad = False


def apply_lora_to_mlp_with_embeddings(
    model: nn.Module,
    target_layer_indices: List[int],
    r: int,
    alpha: float,
    dropout: float,
) -> nn.Module:
    for idx in target_layer_indices:
        if idx >= len(model.model):
            raise IndexError(f"Layer index {idx} out of range")

        if not isinstance(model.model[idx], nn.Linear):
            raise TypeError(
                f"model.model[{idx}] is {type(model.model[idx])}, expected nn.Linear"
            )

        model.model[idx] = LoRALinear(
            model.model[idx],
            r=r,
            alpha=alpha,
            dropout=dropout,
        )

    return model
