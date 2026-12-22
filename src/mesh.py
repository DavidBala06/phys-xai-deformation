"""Încărcare mesh C3VD, eșantionare uniformă spațial (Voxel + FPS) și graf de vecini conștient de suprafață."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import trimesh


@dataclass
class ColonMeshGraph:
    """Mesh-ul colonului eșantionat și graful său elastic."""

    rest_vertices: torch.Tensor  # [N, 3] coordonate centrate (mm)
    vertex_normals: torch.Tensor  # [N, 3] normale unitare
    edges: torch.Tensor  # [E, 2] muchii neorientate
    sampling_method: str
    original_num_vertices: int


def create_synthetic_colon_mesh(
    num_rings: int = 64,
    points_per_ring: int = 32,
    length_mm: float = 300.0,
    radius_mm: float = 20.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generează un mesh tubular curbat (fallback dacă lipsește full_model.obj)."""
    t = np.linspace(0.0, 1.0, num_rings, dtype=np.float32)
    theta = np.linspace(0.0, 2.0 * np.pi, points_per_ring, endpoint=False, dtype=np.float32)

    vertices = []
    normals = []
    for ti in t:
        z = (ti - 0.5) * length_mm
        cx = 25.0 * np.sin(2.0 * np.pi * ti)
        cy = 15.0 * np.cos(np.pi * ti)
        r = radius_mm * (1.0 + 0.12 * np.sin(10.0 * np.pi * ti))
        for th in theta:
            nx, ny = np.cos(th), np.sin(th)
            vertices.append([cx + r * nx, cy + r * ny, z])
            normals.append([nx, ny, 0.0])

    verts = np.asarray(vertices, dtype=np.float32)
    norms = np.asarray(normals, dtype=np.float32)
    norms /= np.linalg.norm(norms, axis=-1, keepdims=True) + 1e-8
    return verts, norms


def _voxel_prefilter(
    vertices: np.ndarray,
    normals: np.ndarray,
    target_pool: int = 16000,
) -> tuple[np.ndarray, np.ndarray]:
    """Sub-eșantionare spațială rapidă pe voxel grid înainte de FPS."""
    n = vertices.shape[0]
    if n <= target_pool:
        return vertices, normals

    bbox_min = vertices.min(axis=0)
    bbox_extent = np.maximum(vertices.max(axis=0) - bbox_min, 1e-6)
    volume = float(np.prod(bbox_extent))
    approx_area = float(np.sum(np.sort(bbox_extent)[1:]) * np.max(bbox_extent))
    voxel_size = max(
        np.sqrt(max(approx_area, 1.0) / (target_pool * 2.5)),
        (volume / (target_pool * 20.0)) ** (1.0 / 3.0),
    )

    for _ in range(6):
        coords = np.floor((vertices - bbox_min) / voxel_size).astype(np.int64)
        _, unique_idx = np.unique(coords, axis=0, return_index=True)
        if unique_idx.shape[0] >= target_pool * 0.6:
            break
        voxel_size *= 0.7

    unique_idx = np.sort(unique_idx)
    if unique_idx.shape[0] > target_pool:
        rng = np.random.default_rng(42)
        unique_idx = np.sort(rng.choice(unique_idx, size=target_pool, replace=False))
    return vertices[unique_idx], normals[unique_idx]


def _farthest_point_sampling(vertices: np.ndarray, target_nodes: int, seed: int = 42) -> np.ndarray:
    """Farthest Point Sampling (FPS) pentru acoperire uniformă pe toată suprafața."""
    n = vertices.shape[0]
    if n <= target_nodes:
        return np.arange(n, dtype=np.int64)

    rng = np.random.default_rng(seed)
    selected = np.empty(target_nodes, dtype=np.int64)
    selected[0] = int(rng.integers(0, n))
    min_dist_sq = np.full(n, np.inf, dtype=np.float32)

    for i in range(1, target_nodes):
        last_pt = vertices[selected[i - 1]]
        diff = vertices - last_pt
        dist_sq = np.einsum("ij,ij->i", diff, diff)
        min_dist_sq = np.minimum(min_dist_sq, dist_sq)
        selected[i] = int(np.argmax(min_dist_sq))

    return selected


def build_surface_aware_graph(
    vertices: np.ndarray,
    normals: np.ndarray | None = None,
    k_neighbors: int = 6,
    normal_cos_threshold: float = 0.0,
    max_edge_multiplier: float = 2.5,
) -> np.ndarray:
    """
    Construiește graful elastic respingând muchiile false peste pliurile colonului:
    - elimină conexiuni între pereți cu normale opuse (cos < normal_cos_threshold);
    - elimină muchii anormal de lungi (> max_edge_multiplier * distanța mediană NN1).
    """
    num_nodes = vertices.shape[0]
    v_tensor = torch.from_numpy(vertices).float()
    dist_matrix = torch.cdist(v_tensor, v_tensor)
    dist_matrix.fill_diagonal_(float("inf"))

    nn1_dists, _ = torch.min(dist_matrix, dim=-1)
    median_spacing = float(torch.median(nn1_dists).item())
    max_edge_len = median_spacing * max_edge_multiplier

    candidate_k = min(num_nodes - 1, max(k_neighbors * 3, k_neighbors + 4))
    cand_dists, cand_indices = torch.topk(dist_matrix, k=candidate_k, largest=False)

    edges_set: set[tuple[int, int]] = set()
    for src in range(num_nodes):
        added = 0
        src_n = normals[src] if normals is not None else None
        for dist_val, dst in zip(cand_dists[src].tolist(), cand_indices[src].tolist()):
            if dist_val > max_edge_len:
                continue
            if src_n is not None and float(np.dot(src_n, normals[dst])) < normal_cos_threshold:
                continue
            edges_set.add((min(src, dst), max(src, dst)))
            added += 1
            if added >= k_neighbors:
                break

        if added == 0:
            nearest = int(cand_indices[src, 0].item())
            edges_set.add((min(src, nearest), max(src, nearest)))

    return np.asarray(sorted(edges_set), dtype=np.int64)


def load_colon_mesh(
    obj_path: str | Path | None = None,
    target_nodes: int = 1024,
    k_neighbors: int = 6,
    sampling: str = "fps",
    seed: int = 42,
) -> ColonMeshGraph:
    """Încarcă full_model.obj (sau mesh sintetic) și construiește graful elastic."""
    if obj_path == "synthetic":
        all_vertices, all_normals = create_synthetic_colon_mesh()
        original_n = all_vertices.shape[0]
    else:
        resolved = _resolve_obj_path(obj_path)
        mesh = trimesh.load(str(resolved), process=False)
        if isinstance(mesh, trimesh.Scene):
            mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
        all_vertices = np.asarray(mesh.vertices, dtype=np.float32)
        original_n = all_vertices.shape[0]

        if hasattr(mesh, "vertex_normals") and len(mesh.vertex_normals) == original_n:
            all_normals = np.asarray(mesh.vertex_normals, dtype=np.float32)
            norms = np.linalg.norm(all_normals, axis=-1, keepdims=True)
            valid = norms.squeeze(-1) > 1e-6
            all_normals[valid] /= norms[valid]
            all_normals[~valid] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        else:
            all_normals = np.zeros_like(all_vertices)

    if sampling == "stride":
        step = max(1, original_n // target_nodes)
        idx = np.arange(0, original_n, step)[:target_nodes]
        vertices = all_vertices[idx].copy()
        normals = all_normals[idx].copy()
        use_normals = None
        max_mult = 1e6
    elif sampling == "fps":
        pool_v, pool_n = _voxel_prefilter(all_vertices, all_normals, target_pool=max(target_nodes * 16, 12000))
        idx = _farthest_point_sampling(pool_v, target_nodes=target_nodes, seed=seed)
        vertices = pool_v[idx].copy()
        normals = pool_n[idx].copy()
        use_normals = normals if np.linalg.norm(normals, axis=-1).mean() > 0.5 else None
        max_mult = 2.5
    else:
        raise ValueError(f"Metodă de eșantionare necunoscută: {sampling!r}. Folosește 'fps' sau 'stride'.")

    vertices -= vertices.mean(axis=0, keepdims=True)
    edges = build_surface_aware_graph(
        vertices=vertices,
        normals=use_normals,
        k_neighbors=k_neighbors,
        normal_cos_threshold=0.0,
        max_edge_multiplier=max_mult,
    )

    return ColonMeshGraph(
        rest_vertices=torch.tensor(vertices, dtype=torch.float32),
        vertex_normals=torch.tensor(normals, dtype=torch.float32),
        edges=torch.tensor(edges, dtype=torch.long),
        sampling_method=sampling,
        original_num_vertices=original_n,
    )


def _resolve_obj_path(obj_path: str | Path | None) -> Path:
    if obj_path is not None:
        p = Path(obj_path)
        if p.exists():
            return p
        raise FileNotFoundError(
            f"Nu s-a găsit '{p}'. Pune 'full_model.obj' din C3VD (https://durrlab.github.io/C3VD/) "
            f"în rădăcina proiectului sau în data/, ori rulează cu --synthetic-mesh."
        )

    for candidate in (Path("full_model.obj"), Path("data/full_model.obj"), Path("../full_model.obj")):
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        "Nu s-a găsit 'full_model.obj' în rădăcină sau în 'data/'. "
        "Descarcă-l din C3VD (https://durrlab.github.io/C3VD/) sau folosește --synthetic-mesh."
    )
