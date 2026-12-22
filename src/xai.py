"""Explicabilitate intrinsecă (reziduuri fizice), baseline post-hoc și Adebayo Sanity Checks."""

from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn as nn

from src.physics import ColonElasticLoss


def spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    a_flat = np.asarray(a, dtype=np.float64).ravel()
    b_flat = np.asarray(b, dtype=np.float64).ravel()
    if a_flat.size < 2 or np.std(a_flat) < 1e-12 or np.std(b_flat) < 1e-12:
        return 0.0
    rank_a = np.argsort(np.argsort(a_flat)).astype(np.float64)
    rank_b = np.argsort(np.argsort(b_flat)).astype(np.float64)
    rank_a -= rank_a.mean()
    rank_b -= rank_b.mean()
    denom = np.sqrt(np.sum(rank_a ** 2) * np.sum(rank_b ** 2)) + 1e-12
    return float(np.sum(rank_a * rank_b) / denom)


def binary_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    scores = np.asarray(scores, dtype=np.float64).ravel()
    labels = np.asarray(labels, dtype=np.int64).ravel()
    n_pos = int(np.sum(labels == 1))
    n_neg = int(np.sum(labels == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    pos_rank_sum = float(np.sum(ranks[labels == 1]))
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


@torch.no_grad()
def intrinsic_physics_explanation(
    model: nn.Module,
    elastic_loss_fn: ColonElasticLoss,
    x: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    model.eval()
    t0 = time.perf_counter()
    u_pred = model(x)
    res = elastic_loss_fn.compute_node_residuals(u_pred)["node_total_residual"]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return res, elapsed_ms


def vanilla_gradient_saliency(model: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, float]:
    model.eval()
    t0 = time.perf_counter()
    x_req = x.detach().clone().requires_grad_(True)
    u_pred = model(x_req)
    grad = torch.autograd.grad(torch.sum(u_pred ** 2), x_req)[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return grad.abs().detach(), elapsed_ms


def integrated_gradients_saliency(
    model: nn.Module,
    x: torch.Tensor,
    steps: int = 20,
) -> tuple[torch.Tensor, float]:
    model.eval()
    t0 = time.perf_counter()
    baseline = torch.zeros_like(x)
    total_grad = torch.zeros_like(x)
    for alpha in torch.linspace(0.0, 1.0, steps, device=x.device):
        x_step = (baseline + alpha * (x - baseline)).detach().requires_grad_(True)
        u_pred = model(x_step)
        grad = torch.autograd.grad(torch.sum(u_pred ** 2), x_step)[0]
        total_grad += grad.detach()
    ig = ((x - baseline) * (total_grad / steps)).abs().detach()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return ig, elapsed_ms


def run_adebayo_cascading_sanity_check(
    model: nn.Module,
    elastic_loss_fn: ColonElasticLoss,
    x_sample: torch.Tensor,
) -> dict[str, list[tuple[str, float]]]:
    """Adebayo et al. (NeurIPS 2018) Cascading Model Parameter Randomization Test."""
    trained_phys, _ = intrinsic_physics_explanation(model, elastic_loss_fn, x_sample)
    trained_grad, _ = vanilla_gradient_saliency(model, x_sample)
    trained_phys_np = trained_phys.cpu().numpy()
    trained_grad_np = trained_grad.cpu().numpy()

    randomized_model = copy.deepcopy(model)
    linear_layers = [
        (name, module)
        for name, module in randomized_model.named_modules()
        if isinstance(module, nn.Linear)
    ]

    phys_scores: list[tuple[str, float]] = [("trained", 1.0)]
    grad_scores: list[tuple[str, float]] = [("trained", 1.0)]

    for name, layer in reversed(linear_layers):
        layer.reset_parameters()
        cur_phys, _ = intrinsic_physics_explanation(randomized_model, elastic_loss_fn, x_sample)
        cur_grad, _ = vanilla_gradient_saliency(randomized_model, x_sample)
        phys_scores.append((f"rand:{name}", spearman_corr(trained_phys_np, cur_phys.cpu().numpy())))
        grad_scores.append((f"rand:{name}", spearman_corr(trained_grad_np, cur_grad.cpu().numpy())))

    return {"intrinsic_physics_residual": phys_scores, "vanilla_gradient_saliency": grad_scores}


@torch.no_grad()
def evaluate_error_localization(
    model: nn.Module,
    elastic_loss_fn: ColonElasticLoss,
    x_test: torch.Tensor,
    u_test: torch.Tensor,
    error_threshold_mm: float = 1.0,
) -> dict[str, float]:
    """Corelația dintre reziduul fizic per nod și eroarea reală TRE + AUROC detecție noduri cu eroare mare."""
    model.eval()
    u_pred = model(x_test)
    node_tre = torch.norm(u_pred - u_test, dim=-1).cpu().numpy()
    node_res = elastic_loss_fn.compute_node_residuals(u_pred)["node_total_residual"].cpu().numpy()

    corrs = [spearman_corr(node_res[i], node_tre[i]) for i in range(node_tre.shape[0])]
    high_err_labels = (node_tre > error_threshold_mm).astype(np.int64)
    auroc = binary_auroc(node_res, high_err_labels)

    return {
        "mean_spearman_res_vs_tre": float(np.mean(corrs)),
        "high_error_auroc": float(auroc),
        "error_threshold_mm": float(error_threshold_mm),
    }
