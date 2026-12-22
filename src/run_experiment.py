"""
Script principal pentru experimentele Fazei F1:
- Încărcare mesh C3VD (sau fallback sintetic) cu eșantionare uniformă (Voxel + FPS) + graf filtrat cu normale
- Dataset multi-deformare (îndoire, compresie, peristaltism, torsiune, combinate) cu split Train / Val / Test
- Studiu de ablație pe lambda_phys in {0.0, 0.1, 1.0}
- Benchmark de latență (ms / FPS, țintă <= 33.3 ms)
- Primul test de explicabilitate (reziduuri fizice intrinseci vs. Gradient/IG + Adebayo Sanity Check)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.dataset import build_train_val_test_splits
from src.mesh import ColonMeshGraph, load_colon_mesh
from src.models import ColonDeformationPINN
from src.physics import ColonElasticLoss
from src.xai import (
    evaluate_error_localization,
    integrated_gradients_saliency,
    intrinsic_physics_explanation,
    run_adebayo_cascading_sanity_check,
    vanilla_gradient_saliency,
)


def set_seed(seed: int = 42) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


@torch.no_grad()
def evaluate_model(
    model: ColonDeformationPINN,
    elastic_loss_fn: ColonElasticLoss,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    total_mse = 0.0
    total_phys = 0.0
    all_node_tre = []
    n_samples = 0

    for x_b, u_b in loader:
        x_b, u_b = x_b.to(device), u_b.to(device)
        u_pred = model(x_b)
        bsz = x_b.shape[0]
        total_mse += F.mse_loss(u_pred, u_b, reduction="sum").item() / (u_b.shape[1] * 3)
        total_phys += elastic_loss_fn(u_pred).item() * bsz
        node_tre = torch.norm(u_pred - u_b, dim=-1)  # [B, N]
        all_node_tre.append(node_tre.cpu())
        n_samples += bsz

    tre_cat = torch.cat(all_node_tre, dim=0)
    return {
        "mse": total_mse / max(n_samples, 1),
        "phys_loss": total_phys / max(n_samples, 1),
        "mean_tre_mm": float(tre_cat.mean().item()),
        "max_tre_mm": float(tre_cat.max().item()),
        "pct_under_1mm": float((tre_cat < 1.0).float().mean().item() * 100.0),
        "pct_under_2mm": float((tre_cat < 2.0).float().mean().item() * 100.0),
    }


@torch.no_grad()
def benchmark_inference_latency(
    model: ColonDeformationPINN,
    elastic_loss_fn: ColonElasticLoss,
    obs_dim: int,
    device: torch.device,
    warmup: int = 10,
    runs: int = 100,
) -> dict[str, float]:
    model.eval()
    x_dummy = torch.randn(1, obs_dim, device=device)
    for _ in range(warmup):
        _ = model(x_dummy)

    t0 = time.perf_counter()
    for _ in range(runs):
        u_pred = model(x_dummy)
        _ = elastic_loss_fn.compute_node_residuals(u_pred)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / runs
    return {"latency_ms": elapsed_ms, "fps": 1000.0 / max(elapsed_ms, 1e-6)}


def train_single_lambda(
    mesh_graph: ColonMeshGraph,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    obs_dim: int,
    lambda_phys: float,
    epochs: int,
    lr: float,
    device: torch.device,
    seed: int = 42,
) -> dict:
    set_seed(seed)
    rest_v = mesh_graph.rest_vertices.to(device)
    edges = mesh_graph.edges.to(device)

    model = ColonDeformationPINN(in_features=obs_dim, num_nodes=rest_v.shape[0]).to(device)
    elastic_loss_fn = ColonElasticLoss(rest_v, edges).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {"epoch": [], "train_data": [], "train_phys": [], "val_tre_mm": [], "val_phys": []}
    best_val_tre = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        ep_data, ep_phys, n_batches = 0.0, 0.0, 0
        for x_b, u_b in train_loader:
            x_b, u_b = x_b.to(device), u_b.to(device)
            optimizer.zero_grad()
            u_pred = model(x_b)
            loss_data = F.mse_loss(u_pred, u_b)
            loss_phys = elastic_loss_fn(u_pred)
            loss = loss_data + lambda_phys * loss_phys
            loss.backward()
            optimizer.step()

            ep_data += loss_data.item()
            ep_phys += loss_phys.item()
            n_batches += 1

        val_metrics = evaluate_model(model, elastic_loss_fn, val_loader, device)
        history["epoch"].append(epoch)
        history["train_data"].append(ep_data / max(n_batches, 1))
        history["train_phys"].append(ep_phys / max(n_batches, 1))
        history["val_tre_mm"].append(val_metrics["mean_tre_mm"])
        history["val_phys"].append(val_metrics["phys_loss"])

        if val_metrics["mean_tre_mm"] < best_val_tre:
            best_val_tre = val_metrics["mean_tre_mm"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    test_metrics = evaluate_model(model, elastic_loss_fn, test_loader, device)
    latency = benchmark_inference_latency(model, elastic_loss_fn, obs_dim, device)

    return {
        "lambda_phys": lambda_phys,
        "model": model,
        "elastic_loss_fn": elastic_loss_fn,
        "history": history,
        "test_metrics": test_metrics,
        "latency": latency,
    }


def save_ablation_plots(
    runs: list[dict],
    mesh_graph: ColonMeshGraph,
    x_sample: torch.Tensor,
    u_sample: torch.Tensor,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Curbe de validare TRE & Elastic Loss pentru lambda in {0, 0.1, 1}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for run in runs:
        lbl = f"λ = {run['lambda_phys']}"
        h = run["history"]
        axes[0].plot(h["epoch"], h["val_tre_mm"], label=lbl)
        axes[1].plot(h["epoch"], h["val_phys"], label=lbl)

    axes[0].axhline(2.0, color="tab:green", linestyle="--", linewidth=1.2, label="Prag clinic (<2.0 mm)")
    axes[0].set_title("Validation Mean TRE (mm)")
    axes[0].set_xlabel("Epocă")
    axes[0].set_ylabel("TRE (mm)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_yscale("log")
    axes[1].set_title("Validation Elastic Residual (log)")
    axes[1].set_xlabel("Epocă")
    axes[1].set_ylabel("Elastic Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / "lambda_ablation.png", dpi=200)
    plt.close()

    # 2. Vizualizare XAI: Harta de reziduuri fizice vs. eroarea reală TRE pe un exemplu de test
    best_run = min(runs, key=lambda r: r["test_metrics"]["mean_tre_mm"])
    model = best_run["model"]
    elastic_fn = best_run["elastic_loss_fn"]
    model.eval()
    with torch.no_grad():
        u_pred = model(x_sample)
        node_tre = torch.norm(u_pred - u_sample, dim=-1).squeeze(0).cpu().numpy()
        node_res = elastic_fn.compute_node_residuals(u_pred)["node_total_residual"].squeeze(0).cpu().numpy()

    rest_v = mesh_graph.rest_vertices.cpu().numpy()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    sc0 = axes[0].scatter(rest_v[:, 2], rest_v[:, 1], c=node_tre, cmap="inferno", s=8)
    plt.colorbar(sc0, ax=axes[0], label="Eroare reală TRE (mm)")
    axes[0].set_title(f"Eroare reală per nod (λ={best_run['lambda_phys']})")
    axes[0].set_xlabel("Z (mm)")
    axes[0].set_ylabel("Y (mm)")

    sc1 = axes[1].scatter(rest_v[:, 2], rest_v[:, 1], c=node_res, cmap="viridis", s=8)
    plt.colorbar(sc1, ax=axes[1], label="Reziduu fizic intrinsec R_phys")
    axes[1].set_title("Hartă XAI intrinsecă (Reziduu Elastic)")
    axes[1].set_xlabel("Z (mm)")
    axes[1].set_ylabel("Y (mm)")

    plt.tight_layout()
    plt.savefig(out_dir / "xai_residual_vs_error.png", dpi=200)
    plt.close()


def run_phase1_pipeline(
    obj_path: str | None = None,
    use_synthetic: bool = False,
    target_nodes: int = 1024,
    k_neighbors: int = 6,
    sampling: str = "fps",
    epochs: int = 60,
    batch_size: int = 16,
    lr: float = 2e-3,
    lambdas: tuple[float, ...] = (0.0, 0.1, 1.0),
    out_dir: str | Path = "results",
    seed: int = 42,
) -> dict:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    mesh_arg = "synthetic" if use_synthetic else obj_path
    mesh_graph = load_colon_mesh(
        obj_path=mesh_arg, target_nodes=target_nodes, k_neighbors=k_neighbors, sampling=sampling, seed=seed
    )
    print(
        f"[Mesh] {mesh_graph.original_num_vertices:,} -> {mesh_graph.rest_vertices.shape[0]} noduri "
        f"| {mesh_graph.edges.shape[0]} muchii | metodă={mesh_graph.sampling_method} | device={device}"
    )

    train_ds, val_ds, test_ds = build_train_val_test_splits(mesh_graph.rest_vertices, seed=seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    runs = []
    summary_rows = []
    for lam in lambdas:
        res = train_single_lambda(
            mesh_graph=mesh_graph,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            obs_dim=train_ds.obs_dim,
            lambda_phys=lam,
            epochs=epochs,
            lr=lr,
            device=device,
            seed=seed,
        )
        runs.append(res)
        tm = res["test_metrics"]
        lat = res["latency"]
        summary_rows.append({"lambda_phys": lam, **tm, **lat})
        print(
            f"[Test λ={lam:<3}] Mean TRE={tm['mean_tre_mm']:.4f} mm | Max TRE={tm['max_tre_mm']:.4f} mm | "
            f"<1mm={tm['pct_under_1mm']:.1f}% | Phys={tm['phys_loss']:.6f} | "
            f"Latență={lat['latency_ms']:.2f} ms ({lat['fps']:.1f} FPS)"
        )

    # XAI Sanity Check + Error Localization pe modelul cu λ=0.1 (sau cel mai bun)
    xai_run = next((r for r in runs if abs(r["lambda_phys"] - 0.1) < 1e-6), runs[0])
    x_test_all = test_ds.observations.to(device)
    u_test_all = test_ds.displacements.to(device)
    x_one = x_test_all[:1]
    u_one = u_test_all[:1]

    sanity = run_adebayo_cascading_sanity_check(xai_run["model"], xai_run["elastic_loss_fn"], x_one)
    err_loc = evaluate_error_localization(xai_run["model"], xai_run["elastic_loss_fn"], x_test_all, u_test_all)
    _, t_phys = intrinsic_physics_explanation(xai_run["model"], xai_run["elastic_loss_fn"], x_one)
    _, t_grad = vanilla_gradient_saliency(xai_run["model"], x_one)
    _, t_ig = integrated_gradients_saliency(xai_run["model"], x_one, steps=20)

    print(
        f"[XAI λ={xai_run['lambda_phys']}] Spearman(R_phys, TRE)={err_loc['mean_spearman_res_vs_tre']:.3f} | "
        f"High-Error AUROC={err_loc['high_error_auroc']:.3f} | "
        f"Latență XAI: R_phys={t_phys:.2f} ms vs Grad={t_grad:.2f} ms vs IG(20)={t_ig:.2f} ms"
    )
    print(f"[Adebayo Cascading] R_phys={sanity['intrinsic_physics_residual']}")
    print(f"[Adebayo Cascading] Grad  ={sanity['vanilla_gradient_saliency']}")

    save_ablation_plots(runs, mesh_graph, x_one, u_one, out_path)

    report = {
        "device": str(device),
        "sampling": sampling,
        "num_nodes": int(mesh_graph.rest_vertices.shape[0]),
        "num_edges": int(mesh_graph.edges.shape[0]),
        "ablation": summary_rows,
        "xai": {
            "lambda_phys": xai_run["lambda_phys"],
            "error_localization": err_loc,
            "adebayo_cascading": sanity,
            "latency_ms": {"intrinsic_physics": t_phys, "vanilla_grad": t_grad, "integrated_gradients_20": t_ig},
        },
    }
    (out_path / "phase1_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Rezultate și grafice salvate în {out_path.resolve()}")
    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Experiment Faza F1: PINN elastic + ablație lambda + XAI")
    p.add_argument("--obj-path", type=str, default=None, help="Calea către full_model.obj (C3VD)")
    p.add_argument("--synthetic-mesh", action="store_true", help="Folosește un mesh tubular sintetic (fără .obj)")
    p.add_argument("--sampling", choices=("fps", "stride"), default="fps", help="Metodă eșantionare mesh")
    p.add_argument("--epochs", type=int, default=60, help="Număr epoci antrenare")
    p.add_argument("--out-dir", type=str, default="results", help="Director salvare rezultate și grafice")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_phase1_pipeline(
        obj_path=args.obj_path,
        use_synthetic=args.synthetic_mesh,
        sampling=args.sampling,
        epochs=args.epochs,
        out_dir=args.out_dir,
    )
