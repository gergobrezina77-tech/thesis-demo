from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from jaxtyping import Bool, Float
from plyfile import PlyData
from torch import Tensor

from . import UPSTREAM_ROOT  # noqa: F401  (puts upstream `src` on sys.path)
from src.model.encoder.common.gaussians import build_covariance
from .sh import standard_to_e3nn_sh


@dataclass
class GTGaussians:
    means: Float[Tensor, "gaussian 3"]
    scales: Float[Tensor, "gaussian 3"]  # activated, world units
    rotations_xyzw: Float[Tensor, "gaussian 4"]  # normalized, scipy order as upstream
    opacities: Float[Tensor, " gaussian"]  # activated, in [0, 1]
    harmonics: Float[Tensor, "gaussian 3 d_sh"]  # standard 3DGS basis

    def subset(self, mask: Tensor) -> "GTGaussians":
        return GTGaussians(
            self.means[mask], self.scales[mask], self.rotations_xyzw[mask],
            self.opacities[mask], self.harmonics[mask],
        )

    def to(self, device: torch.device | str) -> "GTGaussians":
        return GTGaussians(
            self.means.to(device), self.scales.to(device), self.rotations_xyzw.to(device),
            self.opacities.to(device), self.harmonics.to(device),
        )


def load_ply(path: Path) -> GTGaussians:
    # Standard 3DGS .ply: log scales, logit opacity, wxyz quaternion, channel-major f_rest.
    v = PlyData.read(str(path))["vertex"]
    names = v.data.dtype.names

    def column(name: str) -> np.ndarray:
        return np.asarray(v[name], dtype=np.float32)

    means = np.stack([column("x"), column("y"), column("z")], axis=-1)
    dc = np.stack([column(f"f_dc_{c}") for c in range(3)], axis=-1)[..., None]
    n_rest = sum(1 for n in names if n.startswith("f_rest_"))
    if n_rest % 3 != 0:
        raise ValueError(f"{path}: f_rest count {n_rest} is not divisible by 3")
    rest = np.stack([column(f"f_rest_{i}") for i in range(n_rest)], axis=-1)
    rest = rest.reshape(-1, 3, n_rest // 3)
    harmonics = np.concatenate([dc, rest], axis=-1)
    scales = np.exp(np.stack([column(f"scale_{i}") for i in range(3)], axis=-1))
    wxyz = np.stack([column(f"rot_{i}") for i in range(4)], axis=-1)
    xyzw = np.concatenate([wxyz[:, 1:], wxyz[:, :1]], axis=-1)
    xyzw = xyzw / np.linalg.norm(xyzw, axis=-1, keepdims=True)
    opacities = 1.0 / (1.0 + np.exp(-column("opacity")))
    return GTGaussians(
        torch.from_numpy(means), torch.from_numpy(scales), torch.from_numpy(xyzw),
        torch.from_numpy(opacities), torch.from_numpy(harmonics),
    )


def covariances(gt: GTGaussians) -> Float[Tensor, "gaussian 3 3"]:
    return build_covariance(gt.scales, gt.rotations_xyzw)


def render_harmonics(gt: GTGaussians, sh_degree: int = 2) -> Float[Tensor, "gaussian 3 d_sh"]:
    # The stock rasterizer takes e3nn-basis SH up to degree 2, so higher degrees are dropped.
    d_sh = (sh_degree + 1) ** 2
    if gt.harmonics.shape[-1] < d_sh:
        raise ValueError(f"GT has fewer SH coefficients than degree {sh_degree} needs")
    return standard_to_e3nn_sh(gt.harmonics[..., :d_sh])


def visible_mask(
    means: Float[Tensor, "gaussian 3"],
    extrinsics: Float[Tensor, "view 4 4"],
    intrinsics: Float[Tensor, "view 3 3"],
    depths: Float[Tensor, "view height width"],
    rel_tol: float = 0.05,
) -> Bool[Tensor, " gaussian"]:
    # A GT Gaussian counts as observed if a view sees it in front of its rendered GT depth.
    h, w = depths.shape[-2:]
    mask = torch.zeros(means.shape[0], dtype=torch.bool, device=means.device)
    for c2w, k, depth in zip(extrinsics, intrinsics, depths):
        w2c = c2w.inverse()
        cam = means @ w2c[:3, :3].T + w2c[:3, 3]
        z = cam[:, 2]
        uv = (cam @ k.T)[:, :2] / z.clamp(min=1e-8)[:, None]
        inside = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < 1) & (uv[:, 1] >= 0) & (uv[:, 1] < 1)
        col = (uv[:, 0] * w).long().clamp(0, w - 1)
        row = (uv[:, 1] * h).long().clamp(0, h - 1)
        mask |= inside & (z <= depth[row, col] * (1.0 + rel_tol))
    return mask
