import torch
from jaxtyping import Float, Int64
from torch import Tensor, nn


@torch.no_grad()
def nearest_neighbors(
    query: Float[Tensor, "n 3"],
    ref: Float[Tensor, "m 3"],
    chunk: int = 1024,
) -> Int64[Tensor, " n"]:
    # Brute-force NN in chunks: memory is chunk x m distances, no gradient is kept.
    return torch.cat([torch.cdist(q, ref).argmin(dim=-1) for q in query.split(chunk)])


def chamfer(
    pred: Float[Tensor, "n 3"],
    gt: Float[Tensor, "m 3"],
    chunk: int = 1024,
) -> tuple[Float[Tensor, ""], Int64[Tensor, " n"]]:
    # Symmetric Chamfer (mean squared distance in both directions); NN indices are found
    # without gradient and the distances of the matched pairs are recomputed with it.
    pred_to_gt = nearest_neighbors(pred, gt, chunk)
    gt_to_pred = nearest_neighbors(gt, pred, chunk)
    loss = ((pred - gt[pred_to_gt]) ** 2).sum(-1).mean() + ((gt - pred[gt_to_pred]) ** 2).sum(-1).mean()
    return loss, pred_to_gt


@torch.no_grad()
def chamfer_metrics(
    pred: Float[Tensor, "n 3"],
    pred_opacities: Float[Tensor, " n"],
    gt: Float[Tensor, "m 3"],
    gt_opacities: Float[Tensor, " m"],
    chunk: int = 1024,
) -> dict[str, float]:
    # Validation variants of the symmetric Chamfer (squared distances, summed over both directions):
    # plain mean, opacity-weighted mean (each point weighted by its own opacity), and median.
    d_pred = ((pred - gt[nearest_neighbors(pred, gt, chunk)]) ** 2).sum(-1)
    d_gt = ((gt - pred[nearest_neighbors(gt, pred, chunk)]) ** 2).sum(-1)
    weighted = lambda d, w: ((d * w).sum() / w.sum().clamp(min=1e-8)).item()
    return {
        "chamfer": (d_pred.mean() + d_gt.mean()).item(),
        "chamfer_weighted": weighted(d_pred, pred_opacities) + weighted(d_gt, gt_opacities),
        "chamfer_median": (d_pred.median() + d_gt.median()).item(),
    }


def mean_log_scale(covariances: Float[Tensor, "*batch 3 3"]) -> Float[Tensor, " *batch"]:
    # Log of the geometric-mean axis length, log(det(cov)) / 6; avoids eigen-decomposition,
    # whose gradient is unstable for the near-isotropic Gaussians DepthSplat predicts.
    logdet = torch.linalg.slogdet(covariances.double()).logabsdet
    return (logdet.clamp(min=-200.0) / 6.0).to(covariances.dtype)


class Loss3D(nn.Module):
    # Direct 3D loss against a fixed GT Gaussian set (one overfit scene).
    def __init__(
        self,
        gt_means: Float[Tensor, "m 3"],
        gt_scales: Float[Tensor, "m 3"],
        gt_opacities: Float[Tensor, " m"],
        chunk: int = 1024,
    ) -> None:
        super().__init__()
        self.register_buffer("gt_means", gt_means.float())
        self.register_buffer("gt_log_scales", gt_scales.float().log().mean(dim=-1))
        self.register_buffer("gt_opacities", gt_opacities.float())
        self.chunk = chunk

    def forward(
        self,
        means: Float[Tensor, "n 3"],
        covariances: Float[Tensor, "n 3 3"],
        opacities: Float[Tensor, " n"],
    ) -> dict[str, Float[Tensor, ""]]:
        means, covariances, opacities = means.float(), covariances.float(), opacities.float()
        loss_chamfer, idx = chamfer(means, self.gt_means, self.chunk)
        loss_opacity = (opacities - self.gt_opacities[idx]).abs().mean()
        loss_scale = (mean_log_scale(covariances) - self.gt_log_scales[idx]).abs().mean()
        return {
            "chamfer": loss_chamfer,
            "opacity": loss_opacity,
            "scale": loss_scale,
            "total": loss_chamfer + loss_opacity + loss_scale,
        }
