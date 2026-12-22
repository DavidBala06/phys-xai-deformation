"""Dataset multi-deformare inspirat din C3VD-DEFCOL cu split Train / Validation / Test."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

DEFORMATION_TYPES = ("bending", "compression", "peristalsis", "torsion", "combined")


def _generate_single_deformation(
    rest_v: np.ndarray,
    def_type: str,
    rng: np.random.Generator,
    severity_scale: float = 1.0,
) -> np.ndarray:
    """Generează deformări fiziologice diverse (mm): îndoire, compresie, peristaltism, torsiune, combinate."""
    x, y, z = rest_v[:, 0], rest_v[:, 1], rest_v[:, 2]
    z_norm = z / (np.max(np.abs(z)) + 1e-6)
    r_xy = np.sqrt(x ** 2 + y ** 2) + 1e-6
    u = np.zeros_like(rest_v, dtype=np.float32)

    if def_type in ("bending", "combined"):
        amp_x = float(rng.uniform(-12.0, 12.0)) * severity_scale
        amp_y = float(rng.uniform(-12.0, 12.0)) * severity_scale
        u[:, 0] += amp_x * (0.6 * (z_norm ** 2) + 0.4 * np.sin(np.pi * z_norm))
        u[:, 1] += amp_y * (0.6 * (z_norm ** 2) + 0.4 * np.cos(0.5 * np.pi * z_norm))

    if def_type in ("compression", "combined"):
        center_z = float(rng.uniform(-0.7, 0.7))
        width = float(rng.uniform(0.25, 0.55))
        strength = float(rng.uniform(0.08, 0.25)) * severity_scale
        envelope = np.exp(-0.5 * ((z_norm - center_z) / width) ** 2)
        angle = float(rng.uniform(0.0, np.pi))
        dir_x, dir_y = np.cos(angle), np.sin(angle)
        proj = x * dir_x + y * dir_y
        u[:, 0] -= strength * envelope * proj * dir_x
        u[:, 1] -= strength * envelope * proj * dir_y

    if def_type in ("peristalsis", "combined"):
        amp = float(rng.uniform(2.0, 8.0)) * severity_scale
        freq = float(rng.uniform(1.5, 3.5))
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        wave = np.sin(freq * np.pi * z_norm + phase)
        u[:, 0] += amp * wave * (x / r_xy)
        u[:, 1] += amp * wave * (y / r_xy)

    if def_type == "torsion":
        max_angle = float(rng.uniform(-0.25, 0.25)) * severity_scale
        theta = max_angle * z_norm
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        u[:, 0] += (x * cos_t - y * sin_t) - x
        u[:, 1] += (x * sin_t + y * cos_t) - y

    return u.astype(np.float32)


class ColonDeformationDataset(Dataset):
    """Dataset cu observații parțiale de suprafață dependente de deformare (cu zgomot de senzor)."""

    def __init__(
        self,
        rest_vertices: torch.Tensor,
        num_samples: int = 240,
        num_anchor_nodes: int = 32,
        obs_noise_std_mm: float = 0.25,
        anchor_indices: np.ndarray | None = None,
        seed: int = 42,
    ):
        super().__init__()
        rng = np.random.default_rng(seed)
        rest_np = rest_vertices.detach().cpu().numpy().astype(np.float32)
        num_nodes = rest_np.shape[0]

        if anchor_indices is None:
            anchor_indices = np.linspace(0, num_nodes - 1, num_anchor_nodes, dtype=np.int64)
        self.anchor_indices = np.asarray(anchor_indices, dtype=np.int64)
        self.obs_dim = int(len(self.anchor_indices) * 3)

        severity_tiers = [("low", 0.5), ("medium", 1.0), ("high", 1.5)]
        observations, displacements, def_types, severities = [], [], [], []

        for i in range(num_samples):
            def_type = DEFORMATION_TYPES[i % len(DEFORMATION_TYPES)]
            sev_name, sev_scale = severity_tiers[i % len(severity_tiers)]

            u_gt = _generate_single_deformation(rest_np, def_type, rng, severity_scale=sev_scale)
            obs_u = u_gt[self.anchor_indices] + rng.normal(
                0.0, obs_noise_std_mm, size=(len(self.anchor_indices), 3)
            ).astype(np.float32)

            observations.append(obs_u.reshape(-1))
            displacements.append(u_gt)
            def_types.append(def_type)
            severities.append(sev_name)

        self.observations = torch.tensor(np.stack(observations), dtype=torch.float32)
        self.displacements = torch.tensor(np.stack(displacements), dtype=torch.float32)
        self.deformation_types = def_types
        self.severities = severities

    def __len__(self) -> int:
        return self.observations.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.observations[idx], self.displacements[idx]


def build_train_val_test_splits(
    rest_vertices: torch.Tensor,
    n_train: int = 240,
    n_val: int = 60,
    n_test: int = 60,
    num_anchor_nodes: int = 32,
    obs_noise_std_mm: float = 0.25,
    seed: int = 42,
) -> tuple[ColonDeformationDataset, ColonDeformationDataset, ColonDeformationDataset]:
    num_nodes = rest_vertices.shape[0]
    anchor_indices = np.linspace(0, num_nodes - 1, num_anchor_nodes, dtype=np.int64)

    train_ds = ColonDeformationDataset(
        rest_vertices, num_samples=n_train, anchor_indices=anchor_indices,
        obs_noise_std_mm=obs_noise_std_mm, seed=seed,
    )
    val_ds = ColonDeformationDataset(
        rest_vertices, num_samples=n_val, anchor_indices=anchor_indices,
        obs_noise_std_mm=obs_noise_std_mm, seed=seed + 1000,
    )
    test_ds = ColonDeformationDataset(
        rest_vertices, num_samples=n_test, anchor_indices=anchor_indices,
        obs_noise_std_mm=obs_noise_std_mm, seed=seed + 2000,
    )
    return train_ds, val_ds, test_ds
