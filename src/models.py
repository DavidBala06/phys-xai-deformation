"""Model neural baseline (ColonDeformationPINN) pentru estimarea deplasărilor 3D."""

from __future__ import annotations

import torch
import torch.nn as nn


class ColonDeformationPINN(nn.Module):
    """MLP ușor ce mapează observații de suprafață -> deplasări 3D [B, N, 3]."""

    def __init__(self, in_features: int = 96, num_nodes: int = 1024, hidden_dim: int = 256):
        super().__init__()
        self.in_features = in_features
        self.num_nodes = num_nodes
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, num_nodes * 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).view(-1, self.num_nodes, 3)
