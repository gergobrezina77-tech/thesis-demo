import math

import torch

from thesis_demo.losses import Loss3D, chamfer, chamfer_metrics, mean_log_scale, nearest_neighbors


def test_nearest_neighbors_matches_brute_force():
    query, ref = torch.randn(50, 3), torch.randn(70, 3)
    expected = torch.cdist(query, ref).argmin(dim=-1)
    assert torch.equal(nearest_neighbors(query, ref, chunk=7), expected)


def test_chamfer():
    gt = torch.arange(10, dtype=torch.float32)[:, None] * torch.tensor([[10.0, 0.0, 0.0]])
    loss, idx = chamfer(gt.clone(), gt)
    assert loss.item() == 0.0
    assert torch.equal(idx, torch.arange(10))
    loss, _ = chamfer(gt + torch.tensor([0.0, 0.5, 0.0]), gt)
    assert math.isclose(loss.item(), 2 * 0.25, rel_tol=1e-6)


def test_chamfer_metrics():
    gt = torch.arange(10, dtype=torch.float32)[:, None] * torch.tensor([[10.0, 0.0, 0.0]])

    # One far outlier with zero opacity: it inflates the mean, not the median or the weighted mean.
    pred = torch.cat([gt + torch.tensor([0.0, 0.5, 0.0]), torch.tensor([[0.0, 100.0, 0.0]])])
    m = chamfer_metrics(pred, torch.cat([torch.ones(10), torch.zeros(1)]), gt, torch.ones(10), chunk=3)
    assert m["chamfer"] > 900
    assert math.isclose(m["chamfer_weighted"], 0.5, rel_tol=1e-6)
    assert math.isclose(m["chamfer_median"], 0.5, rel_tol=1e-6)


def test_mean_log_scale():
    cov = torch.diag(torch.tensor([1.0, 4.0, 9.0]))[None]
    assert math.isclose(mean_log_scale(cov).item(), math.log(6.0) / 3, rel_tol=1e-6)


def test_loss3d_terms_and_isotropic_gradient():
    gt_means = torch.randn(20, 3) * 10
    loss = Loss3D(gt_means, torch.full((20, 3), 0.5), torch.full((20,), 0.8), chunk=8)

    # Isotropic predicted covariances must still give finite gradients.
    cov = (torch.eye(3) * 0.25).expand(20, 3, 3).clone().requires_grad_()
    terms = loss(gt_means.clone(), cov, torch.full((20,), 0.3))
    assert terms["chamfer"].item() == 0.0
    assert math.isclose(terms["opacity"].item(), 0.5, rel_tol=1e-5)
    assert math.isclose(terms["scale"].item(), 0.0, abs_tol=1e-6)
    (terms["total"] + mean_log_scale(cov).sum()).backward()
    assert torch.isfinite(cov.grad).all()
