"""Smoke test rapid pentru verificarea pipeline-ului (fără cod duplicat)."""

from src.dataset import build_train_val_test_splits
from src.mesh import load_colon_mesh
from src.models import ColonDeformationPINN
from src.physics import ColonElasticLoss
from src.xai import run_adebayo_cascading_sanity_check


def main() -> None:
    mesh = load_colon_mesh(obj_path="synthetic", target_nodes=256, k_neighbors=6, sampling="fps")
    train_ds, val_ds, test_ds = build_train_val_test_splits(
        mesh.rest_vertices, n_train=20, n_val=5, n_test=5, num_anchor_nodes=16
    )
    model = ColonDeformationPINN(in_features=train_ds.obs_dim, num_nodes=mesh.rest_vertices.shape[0])
    loss_fn = ColonElasticLoss(mesh.rest_vertices, mesh.edges)

    x_b, u_b = next(iter([(test_ds.observations[:2], test_ds.displacements[:2])]))
    u_pred = model(x_b)
    assert u_pred.shape == u_b.shape, f"Shape mismatch: {u_pred.shape} vs {u_b.shape}"

    phys_loss = loss_fn(u_pred)
    assert phys_loss.ndim == 0 and phys_loss.item() >= 0.0

    sanity = run_adebayo_cascading_sanity_check(model, loss_fn, x_b[:1])
    assert len(sanity["intrinsic_physics_residual"]) >= 2
    print("OK: Smoke test trecut cu succes (mesh, dataset, PINN, elastic loss, XAI sanity check).")


if __name__ == "__main__":
    main()
