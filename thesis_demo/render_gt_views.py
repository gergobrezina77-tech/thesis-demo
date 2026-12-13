"""Render the context, target, and held-out views of one GT 3DGS scene.

Cameras come from the scene's SceneSplat `cameras.json` (the GT 3DGS frame); the DepthSplat-format
DL3DV chunk only supplies the real frames for the fidelity check, as its poses live in another
world frame. Usage (keys of `configs/overfit/render.yaml`, overridable as `key=value`):

    python -m thesis_demo.render_gt_views gt_ply=... chunk=... scene_key=... out=...
"""
import json
from io import BytesIO
from pathlib import Path

import torch
import torchvision.transforms.functional as TF
from einops import repeat
from jaxtyping import Float
from omegaconf import OmegaConf
from PIL import Image
from torch import Tensor

from . import REPO_ROOT
from .gt_gaussians import GTGaussians, covariances, load_ply, render_harmonics
from src.dataset.shims.crop_shim import rescale_and_crop
from src.evaluation.metrics import compute_psnr
from src.model.decoder.cuda_splatting import render_cuda


def load_cameras(path: Path, frames: list[int]) -> tuple[Tensor, Tensor]:
    # 3DGS `cameras.json`: OpenCV camera-to-world (`rotation`, `position`) and pixel focal lengths
    # with a centered principal point; frame i is `frame_{i+1:05d}.png`, as in the chunk.
    cams = {c["img_name"]: c for c in json.loads(path.read_text())}
    extrinsics = repeat(torch.eye(4), "i j -> v i j", v=len(frames)).clone()
    intrinsics = repeat(torch.eye(3), "i j -> v i j", v=len(frames)).clone()
    for n, i in enumerate(frames):
        c = cams[f"frame_{i + 1:05d}.png"]
        extrinsics[n, :3, :3] = torch.tensor(c["rotation"])
        extrinsics[n, :3, 3] = torch.tensor(c["position"])
        intrinsics[n, 0, 0] = c["fx"] / c["width"]
        intrinsics[n, 1, 1] = c["fy"] / c["height"]
        intrinsics[n, :2, 2] = 0.5
    return extrinsics, intrinsics


@torch.no_grad()
def render_view(
    gt: GTGaussians,
    extrinsics: Float[Tensor, "4 4"],
    intrinsics: Float[Tensor, "3 3"],
    near: float,
    far: float,
    shape: tuple[int, int],
    sh_degree: int,
) -> tuple[Float[Tensor, "3 h w"], Float[Tensor, "h w"]]:
    # RGB plus alpha-normalized depth (0 where the GT covers less than half a pixel).
    device = gt.means.device
    means = gt.means[None]
    cov = covariances(gt)[None]
    opacities = gt.opacities[None]
    ext, k = extrinsics[None].to(device), intrinsics[None].to(device)
    nr = torch.tensor([near], device=device)
    fr = torch.tensor([far], device=device)
    black = torch.zeros(1, 3, device=device)
    rgb = render_cuda(ext, k, nr, fr, shape, black, means, cov, render_harmonics(gt, sh_degree)[None], opacities)
    cam = (means - ext[:, None, :3, 3]) @ ext[0, :3, :3]
    z = repeat(cam[..., 2], "b g -> b g c ()", c=3)
    ones = torch.ones_like(z)
    depth = render_cuda(ext, k, nr, fr, shape, black, means, cov, z, opacities, use_sh=False).mean(dim=1)
    alpha = render_cuda(ext, k, nr, fr, shape, black, means, cov, ones, opacities, use_sh=False).mean(dim=1)
    depth = torch.where(alpha > 0.5, depth / alpha.clamp(min=1e-6), torch.zeros_like(depth))
    return rgb[0].clamp(0, 1), depth[0]


def main() -> None:
    cfg = OmegaConf.merge(
        OmegaConf.load(REPO_ROOT / "configs" / "overfit" / "render.yaml"), OmegaConf.from_cli(),
    )
    shape = tuple(cfg.image_shape)
    chunk = torch.load(cfg.chunk)
    matches = [x for x in chunk if x["key"] == cfg.scene_key]
    if len(matches) != 1:
        raise ValueError(f"scene {cfg.scene_key} not found once in {cfg.chunk}")
    example = matches[0]
    split = {name: list(cfg[name]) for name in ("context", "target", "heldout")}
    frames = split["context"] + split["target"] + split["heldout"]
    if len(set(frames)) != len(frames):
        raise ValueError("context, target, and held-out frames must be disjoint")

    extrinsics, intrinsics = load_cameras(Path(cfg.gt_ply).parents[2] / "cameras.json", frames)
    real = torch.stack([TF.to_tensor(Image.open(BytesIO(example["images"][i].numpy().tobytes()))) for i in frames])
    real, intrinsics = rescale_and_crop(real, intrinsics, shape, None)

    gt = load_ply(Path(cfg.gt_ply)).to("cuda")
    images, depths = [], []
    for ext, k in zip(extrinsics, intrinsics):
        rgb, depth = render_view(gt, ext, k, cfg.near, cfg.far, shape, cfg.sh_degree)
        images.append(rgb.cpu())
        depths.append(depth.cpu())
    images, depths = torch.stack(images), torch.stack(depths)
    real_psnr = compute_psnr(real, images)

    n_ctx, n_tgt = len(split["context"]), len(split["target"])
    positions = {
        "context": list(range(n_ctx)),
        "target": list(range(n_ctx, n_ctx + n_tgt)),
        "heldout": list(range(n_ctx + n_tgt, len(frames))),
    }
    out = Path(cfg.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "scene": cfg.scene_key,
        "gt_ply": str(cfg.gt_ply),
        "images": images,
        "depths": depths,
        "extrinsics": extrinsics,
        "intrinsics": intrinsics,
        "index": torch.tensor(frames),
        "near": float(cfg.near),
        "far": float(cfg.far),
        "split": positions,
        "real_psnr": real_psnr,
    }, out)
    for name, pos in positions.items():
        print(f"{name:8s} frames {[frames[p] for p in pos]}  PSNR(GT render vs real) "
              f"{[round(real_psnr[p].item(), 2) for p in pos]}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
