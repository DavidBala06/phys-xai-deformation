"""Funcție de cost elastică normalizată (strain relativ + încovoiere Laplaciană) și reziduuri per nod."""

from __future__ import annotations

import torch
import torch.nn as nn


class ColonElasticLoss(nn.Module):
    """
    Regularizator biomecanic pentru Faza F1:
    1. Strain relativ pe muchii: ((L - L_0) / L_0)^2 (invariant la lungimea muchiei).
    2. Termen de netezime / încovoiere Laplaciană pe deplasări u.
    3. Returnează și harta de reziduuri fizice per nod R_phys [B, N] pentru XAI intrinsec.
    """

    def __init__(
        self,
        rest_vertices: torch.Tensor,
        edges: torch.Tensor,
        bending_weight: float = 0.05,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.bending_weight = float(bending_weight)
        self.eps = float(eps)

        self.register_buffer("rest_vertices", rest_vertices.float())
        self.register_buffer("edges", edges.long())

        idx1, idx2 = self.edges[:, 0], self.edges[:, 1]
        v1, v2 = self.rest_vertices[idx1], self.rest_vertices[idx2]
        rest_lengths = torch.sqrt(torch.sum((v1 - v2) ** 2, dim=-1) + self.eps)
        self.register_buffer("rest_lengths", rest_lengths)

        num_nodes = self.rest_vertices.shape[0]
        degree = torch.zeros(num_nodes, dtype=torch.float32, device=rest_vertices.device)
        ones = torch.ones(idx1.shape[0], dtype=torch.float32, device=rest_vertices.device)
        degree.scatter_add_(0, idx1, ones)
        degree.scatter_add_(0, idx2, ones)
        self.register_buffer("degree", torch.clamp(degree, min=1.0))

    def compute_node_residuals(self, displacements: torch.Tensor) -> dict[str, torch.Tensor]:
        bsz, num_nodes, _ = displacements.shape
        deformed_v = self.rest_vertices.unsqueeze(0) + displacements
        idx1, idx2 = self.edges[:, 0], self.edges[:, 1]

        v1, v2 = deformed_v[:, idx1, :], deformed_v[:, idx2, :]
        current_lengths = torch.sqrt(torch.sum((v1 - v2) ** 2, dim=-1) + self.eps)
        rest_l = self.rest_lengths.unsqueeze(0)
        edge_strain = (current_lengths - rest_l) / (rest_l + self.eps)
        edge_strain_sq = edge_strain ** 2

        node_strain = torch.zeros(bsz, num_nodes, device=displacements.device, dtype=displacements.dtype)
        idx1_b = idx1.unsqueeze(0).expand(bsz, -1)
        idx2_b = idx2.unsqueeze(0).expand(bsz, -1)
        node_strain.scatter_add_(1, idx1_b, edge_strain_sq)
        node_strain.scatter_add_(1, idx2_b, edge_strain_sq)
        node_strain = node_strain / self.degree.unsqueeze(0)

        neighbor_sum = torch.zeros_like(displacements)
        idx1_3 = idx1.view(1, -1, 1).expand(bsz, -1, 3)
        idx2_3 = idx2.view(1, -1, 1).expand(bsz, -1, 3)
        neighbor_sum.scatter_add_(1, idx1_3, displacements[:, idx2, :])
        neighbor_sum.scatter_add_(1, idx2_3, displacements[:, idx1, :])
        neighbor_mean = neighbor_sum / self.degree.view(1, -1, 1)
        laplacian_u = displacements - neighbor_mean
        node_bending = torch.sum(laplacian_u ** 2, dim=-1)

        node_total = node_strain + self.bending_weight * node_bending
        return {
            "edge_strain": edge_strain,
            "node_strain_residual": node_strain,
            "node_bending_residual": node_bending,
            "node_total_residual": node_total,
        }

    def forward(self, displacements: torch.Tensor) -> torch.Tensor:
        return self.compute_node_residuals(displacements)["node_total_residual"].mean()
