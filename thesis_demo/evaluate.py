"""Score a run (or the zero-shot model) on the training and the validation scene.

    python -m thesis_demo.evaluate run=photo|photo3d eval.ckpt=outputs/<run>/checkpoints/last.ckpt
    python -m thesis_demo.evaluate output_dir=outputs/zeroshot   (eval.ckpt=null: pretrained model)
"""
import json
from pathlib import Path

import numpy as np
import torch
from jaxtyping import Float
from lightning_fabric.utilities.apply_func import move_data_to_device
from plyfile import PlyData, PlyElement
from scipy.spatial.transform import Rotation
from torch import Tensor
from torch.utils.data import default_collate

from . import REPO_ROOT
from .data import RenderedScene
from .gt_gaussians import load_ply
from .losses import chamfer
from .model_wrapper import build_model, evaluate_batch, load_cfg, load_head
from .sh import e3nn_to_standard_sh
from src.model.ply_export import construct_list_of_attributes
from src.model.types import Gaussians


def export_ply(g: Gaussians, path: Path) -> None:
    # World-space export from the covariances, as the upstream exporter assumes a single
    # camera frame; SH goes back from the rasterizer's e3nn basis to the standard one.
    means = g.means[0].float()
    eigvals, eigvecs = torch.linalg.eigh(g.covariances[0].double())
    eigvecs[torch.det(eigvecs) < 0, :, 0] *= -1
    xyzw = Rotation.from_matrix(eigvecs.cpu().numpy()).as_quat()
    wxyz = np.concatenate([xyzw[:, 3:], xyzw[:, :3]], axis=-1)
    log_scales = eigvals.clamp(min=1e-20).sqrt().log().float()
    sh = e3nn_to_standard_sh(g.harmonics[0].float())
    rest = sh[..., 1:].reshape(sh.shape[0], -1)
    opacity_logit = torch.logit(g.opacities[0].float().clamp(1e-6, 1 - 1e-6))[:, None]
    columns = (means, torch.zeros_like(means), sh[..., 0], rest, opacity_logit, log_scales)
    columns = np.concatenate([c.detach().cpu().numpy() for c in columns] + [wxyz], axis=1).astype(np.float32)
    elements = np.empty(columns.shape[0], dtype=[(a, "f4") for a in construct_list_of_attributes(rest.shape[1])])
    elements[:] = list(map(tuple, columns))
    path.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(elements, "vertex")]).write(str(path))


@torch.no_grad()
def chamfer_to_gt(g: Gaussians, gt_means: Float[Tensor, "m 3"]) -> float:
    loss, _ = chamfer(g.means[0].float(), gt_means.to(g.means.device))
    return loss.item()


def main() -> None:
    cfg = load_cfg()
    name = cfg.run if cfg.eval.ckpt is not None else "zeroshot"
    output_dir = REPO_ROOT / (cfg.output_dir or f"outputs/{name}")
    wrapper = build_model(cfg)
    if cfg.eval.ckpt is not None:
        load_head(wrapper, REPO_ROOT / cfg.eval.ckpt)
    wrapper.cuda().eval()

    results = {"model": name, "ckpt": cfg.eval.ckpt, "scenes": {}}
    for role in ("train", "val"):
        scene_cfg = cfg.scene[role]
        scene = RenderedScene(REPO_ROOT / scene_cfg.rendered)
        gt = scene.observed_gt(load_ply(REPO_ROOT / scene_cfg.gt_ply), cfg.loss3d.visibility_tol, cfg.eval.num_gt_samples)
        per_split = {}
        for split in ("target", "heldout"):
            batch = move_data_to_device(default_collate([scene.example(split)]), "cuda")
            per_split[split], g, _, _ = evaluate_batch(wrapper, batch)

        # The Gaussians depend on the context views only, so both splits share them.
        results["scenes"][role] = {
            "scene": scene.name,
            "num_gaussians": int(g.means.shape[1]),
            "num_gt_gaussians_observed": int(gt.means.shape[0]),
            "chamfer": chamfer_to_gt(g, gt.means),
            **per_split,
        }
        export_ply(g, output_dir / ("gaussians.ply" if role == "train" else "gaussians_val.ply"))

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
