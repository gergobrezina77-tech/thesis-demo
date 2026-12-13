"""Overfit DepthSplat's `gaussian_head` on one rendered SceneSplat scene.

    python -m thesis_demo.overfit run=photo|photo3d wandb.entity=<entity> [key=value ...]
"""
from pathlib import Path

import torch
from lightning_fabric.utilities.apply_func import move_data_to_device
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.plugins import MixedPrecision
from torch.utils.data import default_collate

from . import REPO_ROOT
from .data import OverfitDataModule, RenderedScene
from .gt_gaussians import load_ply
from .losses import Loss3D
from .model_wrapper import OverfitWrapper, build_model, final_gaussians, load_cfg, photometric_loss


def build_loss3d(cfg: DictConfig, scene: RenderedScene, role: str = "train") -> Loss3D:
    gt = scene.observed_gt(load_ply(REPO_ROOT / cfg.scene[role].gt_ply), cfg.loss3d.visibility_tol, cfg.loss3d.num_gt_samples)
    print(f"loss_3d: {gt.means.shape[0]} observed GT Gaussians")
    return Loss3D(gt.means, gt.scales, gt.opacities, cfg.loss3d.chunk)


@torch.no_grad()
def calibrate_lambda_3d(wrapper: OverfitWrapper, example: dict) -> float:
    # lambda_3d such that lambda_3d * loss_3d equals the photometric loss at step 0.
    wrapper.cuda().eval()
    batch = wrapper.data_shim(move_data_to_device(default_collate([example]), "cuda"))
    _, _, _, h, w = batch["target"]["image"].shape
    g = final_gaussians(wrapper.encoder(batch["context"], 0, deterministic=False))
    t = batch["target"]
    out = wrapper.decoder.forward(g, t["extrinsics"], t["intrinsics"], t["near"], t["far"], (h, w))
    photo = sum(photometric_loss(wrapper, out, batch, g, 0).values()).item()
    loss_3d = wrapper.loss3d(g.means[-1], g.covariances[-1], g.opacities[-1])["total"].item()
    return photo / loss_3d


def build_logger(cfg: DictConfig, output_dir: Path) -> WandbLogger | bool:
    if cfg.wandb.mode == "disabled":
        return False
    if cfg.wandb.entity in (None, "FelixGreg"):
        raise ValueError("set wandb.entity to the thesis W&B entity (not FelixGreg)")
    return WandbLogger(
        entity=cfg.wandb.entity, project=cfg.wandb.project, name=output_dir.name, save_dir=output_dir,
        mode=cfg.wandb.mode, log_model=False, config=OmegaConf.to_container(cfg, resolve=True),
    )


def main() -> None:
    cfg = load_cfg()
    output_dir = REPO_ROOT / (cfg.output_dir or f"outputs/{cfg.run}")
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)

    data = OverfitDataModule(REPO_ROOT / cfg.scene.train.rendered, REPO_ROOT / cfg.scene.val.rendered, cfg.max_steps)
    loss3d = build_loss3d(cfg, data.train_scene) if cfg.run == "photo3d" else None
    wrapper = build_model(cfg, loss3d)
    if loss3d is not None:
        auto = cfg.loss3d.lambda_3d == "auto"
        wrapper.lambda_3d = calibrate_lambda_3d(wrapper, data.train_scene.example("target")) if auto else float(cfg.loss3d.lambda_3d)
        cfg.loss3d.lambda_3d = wrapper.lambda_3d
        print(f"lambda_3d = {wrapper.lambda_3d:.6g}")

        # Validation 3D loss: the training GT for held-out views (same context), the val scene's own GT.
        wrapper.val_loss3d["heldout"] = loss3d
        wrapper.val_loss3d["valscene"] = build_loss3d(cfg, data.val_scene, "val")

    # Validation tracks the Chamfer variants to the observed GT of the scene each loader shows.
    for tag, role, scene in (("heldout", "train", data.train_scene), ("valscene", "val", data.val_scene)):
        gt = load_ply(REPO_ROOT / cfg.scene[role].gt_ply)
        wrapper.val_gt[tag] = scene.observed_gt(gt, cfg.loss3d.visibility_tol, cfg.eval.num_gt_samples)

    # 16-mixed as in Approach 2: a small initial loss scale, the default 65536 overflows covariance grads.
    plugins = [] if str(cfg.precision) == "32" else [
        MixedPrecision("16-mixed", "cuda", torch.amp.GradScaler("cuda", init_scale=2**10)),
    ]
    trainer = Trainer(
        accelerator="gpu", devices=1, max_steps=cfg.max_steps, logger=build_logger(cfg, output_dir),
        val_check_interval=cfg.val_every_n_steps, check_val_every_n_epoch=None, num_sanity_val_steps=0,
        gradient_clip_val=0.5, log_every_n_steps=10, enable_progress_bar=False, plugins=plugins,
        callbacks=[ModelCheckpoint(
            output_dir / "checkpoints", filename="step_{step}", every_n_train_steps=cfg.ckpt_every_n_steps,
            save_top_k=-1, auto_insert_metric_name=False,
        )],
    )

    # Step-0 validation gives the zero-shot point of every validation curve.
    trainer.validate(wrapper, datamodule=data)
    trainer.fit(wrapper, datamodule=data)
    trainer.save_checkpoint(output_dir / "checkpoints" / "last.ckpt")
    print(f"saved {output_dir / 'checkpoints' / 'last.ckpt'}")
    print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
