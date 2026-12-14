from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from jaxtyping import Float
from omegaconf import DictConfig, OmegaConf
from torch import Tensor, nn

from . import REPO_ROOT, UPSTREAM_ROOT
from .data import VAL_TAGS
from .free_positions import OffsetHead, apply_offsets
from .gt_gaussians import GTGaussians
from .losses import Loss3D, chamfer_metrics
from src.config import RootCfg, load_typed_root_config
from src.evaluation.metrics import compute_lpips, compute_psnr, compute_ssim
from src.global_cfg import set_cfg
from src.loss import get_losses
from src.misc.image_io import prep_image
from src.model.decoder import get_decoder
from src.model.decoder.decoder import DecoderOutput
from src.model.encoder import get_encoder
from src.model.model_wrapper import ModelWrapper
from src.model.types import Gaussians
from src.visualization.color_map import apply_color_map_to_image
from src.visualization.layout import add_border, hcat, vcat

TRAINABLE = ("encoder.gaussian_head.", "encoder.offset_head.")


def load_cfg(cli: list[str] | None = None) -> DictConfig:
    # configs/overfit/default.yaml + scene.yaml (under `scene`) + `key=value` overrides.
    root = REPO_ROOT / "configs" / "overfit"
    cfg = OmegaConf.merge(
        OmegaConf.load(root / "default.yaml"),
        {"scene": OmegaConf.load(root / "scene.yaml")},
        OmegaConf.from_cli(cli) if cli is not None else OmegaConf.from_cli(),
    )
    if cfg.run not in ("photo", "photo3d"):
        raise ValueError(f"run must be photo or photo3d, got {cfg.run}")
    return cfg


def compose_upstream_cfg(cfg: DictConfig) -> tuple[DictConfig, RootCfg]:
    overrides = ["+experiment=dl3dv", *cfg.upstream_overrides, f"optimizer.lr={cfg.lr}", f"seed={cfg.seed}"]
    with initialize_config_dir(config_dir=str(UPSTREAM_ROOT / "config"), version_base=None):
        cfg_dict = compose(config_name="main", overrides=overrides)
    set_cfg(cfg_dict)
    return cfg_dict, load_typed_root_config(cfg_dict)


def final_gaussians(output: Gaussians | dict) -> Gaussians:
    return output["gaussians"] if isinstance(output, dict) else output


def _fp32(value):
    if isinstance(value, Gaussians):
        return Gaussians(value.means.float(), value.covariances.float(), value.harmonics.float(), value.opacities.float())
    if isinstance(value, Tensor) and value.is_floating_point():
        return value.float()
    return value


def fp32_call(fn, *args, **kwargs):
    # Runs `fn` outside autocast with FP32 inputs (Gaussian adapter, CUDA rasterizer).
    with torch.autocast("cuda", enabled=False):
        return fn(*[_fp32(a) for a in args], **{k: _fp32(v) for k, v in kwargs.items()})


class Fp32Decoder(nn.Module):
    # The CUDA rasterizer only takes FP32.
    def __init__(self, decoder: nn.Module) -> None:
        super().__init__()
        self.decoder = decoder

    def forward(self, *args, **kwargs):
        return fp32_call(self.decoder.forward, *args, **kwargs)

    def render_depth(self, *args, **kwargs):
        return fp32_call(self.decoder.render_depth, *args, **kwargs)


class OverfitWrapper(ModelWrapper):
    # Upstream training step on a frozen DepthSplat with a trainable `gaussian_head`, plus an
    # optional `lambda_3d * loss_3d` on the Gaussians the encoder produced in that step.
    def __init__(self, *args, loss3d: Loss3D | None = None, lambda_3d: float = 0.0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.decoder = Fp32Decoder(self.decoder)

        # An FP16 adapter loses covariance precision (Approach 2); the encoder calls
        # `.forward(...)` explicitly, so an instance attribute takes effect.
        adapter_forward = self.encoder.gaussian_adapter.forward
        self.encoder.gaussian_adapter.forward = lambda *a, **kw: self._adapter(adapter_forward, *a, **kw)
        self._offsets = None

        # The FP16 depth predictor overflows to NaN on some DL3DV scenes (ff592398: 17.4 -> 4.6 dB);
        # it is frozen and not backpropagated, so FP32 there costs speed, hardly memory.
        depth_forward = self.encoder.depth_predictor.forward
        self.encoder.depth_predictor.forward = lambda *a, **kw: fp32_call(depth_forward, *a, **kw)
        self.loss3d = loss3d
        self.lambda_3d = lambda_3d
        for name, param in self.named_parameters():
            param.requires_grad = name.startswith(TRAINABLE)
        self._last_output = None
        self.encoder.register_forward_hook(self._capture)
        self.val_gt: dict[str, GTGaussians] = {}
        self.val_loss3d = nn.ModuleDict()
        self._zeroshot: dict[str, tuple[dict[str, float], Tensor]] = {}

    def _capture(self, module, inputs, output) -> None:
        self._last_output = output

    def enable_free_positions(self) -> None:
        # Adds a trainable OffsetHead next to gaussian_head (same input); call after loading the
        # pretrained weights, so its first layer starts as a copy of gaussian_head's.
        self.encoder.offset_head = OffsetHead(self.encoder.gaussian_head)
        self.encoder.offset_head.requires_grad_(True)
        self.encoder.gaussian_head.register_forward_pre_hook(self._predict_offsets)

    def _predict_offsets(self, module, inputs) -> None:
        self._offsets = self.encoder.offset_head(inputs[0])

    def _adapter(self, forward, *args, **kwargs):
        # Adapter positional args: extrinsics, intrinsics, coordinates, depths, ...
        gaussians = fp32_call(forward, *args, **kwargs)
        if self._offsets is None:
            return gaussians
        return apply_offsets(gaussians, self._offsets, args[0].float(), args[3].float())

    def train(self, mode: bool = True):
        # Lightning flips every module to train(); keep the frozen parts in eval mode.
        super().train(mode)
        self.encoder.eval()
        self.losses.eval()
        self.encoder.gaussian_head.train(mode)
        if hasattr(self.encoder, "offset_head"):
            self.encoder.offset_head.train(mode)
        return self

    def log(self, name: str, value, *args, **kwargs) -> None:
        # Upstream `training_step` logs `loss/<name>` and `loss/total`; file them as `train/loss/<name>`
        # and `train/loss/photo`, so train and validation share one loss naming.
        if name.startswith("loss/"):
            name = "train/loss/" + ("photo" if name == "loss/total" else name.removeprefix("loss/"))
        super().log(name, value, *args, **kwargs)

    def log_loss3d(self, prefix: str, terms: dict[str, Tensor], **kwargs) -> Tensor:
        # Unweighted 3D terms plus the weighted part `lambda_3d * loss_3d` that enters the total.
        for name in ("chamfer", "opacity", "scale"):
            self.log(f"{prefix}/loss/3d_{name}", terms[name], **kwargs)
        weighted = self.lambda_3d * terms["total"]
        self.log(f"{prefix}/loss/3d", weighted, **kwargs)
        return weighted

    def training_step(self, batch, batch_idx):
        total = super().training_step(batch, batch_idx)
        if self.loss3d is not None:
            g = final_gaussians(self._last_output)
            total = total + self.log_loss3d("train", self.loss3d(g.means[-1], g.covariances[-1], g.opacities[-1]))
        self.log("train/loss/total", total)
        return total

    def validation_step(self, batch, batch_idx, dataloader_idx: int = 0):
        tag = VAL_TAGS[dataloader_idx]
        metrics, g, rgb, depth = evaluate_batch(self, batch)
        if tag in self.val_gt:
            gt = self.val_gt[tag].to(g.means.device)
            metrics.update(chamfer_metrics(g.means[0].float(), g.opacities[0].float(), gt.means, gt.opacities))

        # The first validation (step 0, before any update) is the zero-shot reference.
        if tag not in self._zeroshot:
            self._zeroshot[tag] = (metrics, rgb)
        zeroshot_metrics, zeroshot_rgb = self._zeroshot[tag]
        metrics["psnr_gain"] = metrics["psnr"] - zeroshot_metrics["psnr"]

        for name, value in metrics.items():
            self.log(f"val/{tag}/{name}", value, add_dataloader_idx=False)

        # The training loss terms, on views never trained on; the 3D terms against this scene's GT.
        photo = photometric_loss(self, DecoderOutput(rgb[None], None), batch, g, self.global_step)
        for name, value in photo.items():
            self.log(f"val/{tag}/loss/{name}", value, add_dataloader_idx=False)
        total = sum(photo.values())
        self.log(f"val/{tag}/loss/photo", total, add_dataloader_idx=False)
        if tag in self.val_loss3d:
            terms = self.val_loss3d[tag](g.means[0], g.covariances[0], g.opacities[0])
            total = total + self.log_loss3d(f"val/{tag}", terms, add_dataloader_idx=False)
        self.log(f"val/{tag}/loss/total", total, add_dataloader_idx=False)
        if self.logger is not None and hasattr(self.logger, "log_image"):
            grid = comparison_grid(batch["target"]["image"][0], zeroshot_rgb, rgb, batch["target"]["depth"][0], depth)
            caption = f"step {self.global_step}: GT | step 0 | step {self.global_step} | error x4 | GT depth | depth"
            self.logger.log_image(f"val/{tag}/comparison", [grid], step=self.global_step, caption=[caption])

    def configure_optimizers(self):
        params = [p for p in self.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=self.optimizer_cfg.lr, weight_decay=self.optimizer_cfg.weight_decay)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, self.optimizer_cfg.lr, self.trainer.max_steps + 10,
            pct_start=0.01, cycle_momentum=False, anneal_strategy="cos",
        )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step", "frequency": 1}}

    def on_save_checkpoint(self, checkpoint) -> None:
        # Only the trained head is stored; DepthSplat comes from the pretrained checkpoint.
        checkpoint["state_dict"] = {k: v for k, v in checkpoint["state_dict"].items() if k.startswith(TRAINABLE)}


def photometric_loss(wrapper: OverfitWrapper, output: DecoderOutput, batch: dict, g: Gaussians, step: int) -> dict[str, Tensor]:
    # The upstream training losses (MSE, LPIPS) with the arguments `ModelWrapper.training_step` passes.
    terms = {}
    for loss_fn in wrapper.losses:
        kwargs = {"valid_depth_mask": None}
        if loss_fn.name == "mse":
            kwargs.update(l1_loss=wrapper.train_cfg.l1_loss, clamp_large_error=wrapper.train_cfg.train_ignore_large_loss)
        terms[loss_fn.name] = loss_fn.forward(output, batch, g, step, **kwargs)
    return terms


@torch.no_grad()
def comparison_grid(
    gt: Float[Tensor, "view 3 h w"],
    zeroshot: Float[Tensor, "view 3 h w"],
    pred: Float[Tensor, "view 3 h w"],
    gt_depth: Float[Tensor, "view h w"],
    depth: Float[Tensor, "view h w"],
    max_views: int = 2,
) -> np.ndarray:
    # One row per target view: GT | step 0 | current | |error| x4 | GT depth | depth (inverse depth,
    # both scaled by the 95th percentile of the GT, so the two depth maps are comparable).
    rows = []
    for v in range(min(max_views, gt.shape[0])):
        valid = gt_depth[v] > 0
        disp_gt = torch.where(valid, 1 / gt_depth[v].clamp(min=1e-6), torch.zeros_like(gt_depth[v]))
        vmax = disp_gt[valid].quantile(0.95) if valid.any() else disp_gt.new_tensor(1.0)
        disp = 1 / depth[v].clamp(min=1e-6)
        error = ((pred[v] - gt[v]).abs().mean(0) * 4).clamp(0, 1)
        rows.append(hcat(
            gt[v], zeroshot[v].to(gt), pred[v],
            apply_color_map_to_image(error), apply_color_map_to_image((disp_gt / vmax).clamp(0, 1)),
            apply_color_map_to_image((disp / vmax).clamp(0, 1)),
        ))
    return prep_image(add_border(vcat(*rows)))


@torch.no_grad()
def evaluate_batch(wrapper: OverfitWrapper, batch: dict) -> tuple[dict[str, float], Gaussians, Tensor, Tensor]:
    # Photometric metrics and depth L1 to the GT depth on the target views of one batch.
    batch = wrapper.data_shim(batch)
    _, _, _, h, w = batch["target"]["image"].shape
    g = final_gaussians(wrapper.encoder(batch["context"], wrapper.global_step, deterministic=False))
    t = batch["target"]
    out = wrapper.decoder.forward(g, t["extrinsics"], t["intrinsics"], t["near"], t["far"], (h, w), depth_mode="depth")
    rgb, rgb_gt = out.color[0], t["image"][0]
    valid = t["depth"][0] > 0
    metrics = {
        "psnr": compute_psnr(rgb_gt, rgb).mean().item(),
        "ssim": compute_ssim(rgb_gt, rgb).mean().item(),
        "lpips": compute_lpips(rgb_gt, rgb).mean().item(),
        "depth_l1": (out.depth[0] - t["depth"][0]).abs()[valid].mean().item(),
    }
    return metrics, g, rgb, out.depth[0]


def build_model(cfg: DictConfig, loss3d: Loss3D | None = None) -> OverfitWrapper:
    # `free_positions=true` adds the OffsetHead (thesis_demo/free_positions.py).
    _, root = compose_upstream_cfg(cfg)
    encoder, encoder_visualizer = get_encoder(root.model.encoder)
    wrapper = OverfitWrapper(
        root.optimizer, root.test, root.train, encoder, encoder_visualizer,
        get_decoder(root.model.decoder, root.dataset), get_losses(root.loss), None,
        loss3d=loss3d,
    )
    state = torch.load(REPO_ROOT / cfg.pretrained, map_location="cpu")
    state = state.get("state_dict", state)
    missing, unexpected = wrapper.load_state_dict(state, strict=False)
    bad = [k for k in missing if k.startswith("encoder.")] + list(unexpected)
    if bad:
        raise RuntimeError(f"pretrained checkpoint does not match the model: {bad[:10]}")
    if cfg.free_positions:
        wrapper.enable_free_positions()
    return wrapper


def load_head(wrapper: OverfitWrapper, ckpt: Path) -> None:
    state = torch.load(ckpt, map_location="cpu")["state_dict"]
    if not state or any(not k.startswith(TRAINABLE) for k in state):
        raise RuntimeError(f"{ckpt} is not a gaussian_head checkpoint")
    missing, unexpected = wrapper.load_state_dict(state, strict=False)
    if any(k.startswith(TRAINABLE) for k in missing) or unexpected:
        raise RuntimeError(f"{ckpt} does not match the trainable heads (free_positions setting?)")
