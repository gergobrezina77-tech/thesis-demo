from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf
from torch import Tensor, nn

from . import REPO_ROOT, UPSTREAM_ROOT
from .data import VAL_TAGS
from .losses import Loss3D
from src.config import RootCfg, load_typed_root_config
from src.evaluation.metrics import compute_lpips, compute_psnr, compute_ssim
from src.global_cfg import set_cfg
from src.loss import get_losses
from src.model.decoder import get_decoder
from src.model.encoder import get_encoder
from src.model.model_wrapper import ModelWrapper
from src.model.types import Gaussians

TRAINABLE = "encoder.gaussian_head."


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
        self.encoder.gaussian_adapter.forward = lambda *a, **kw: fp32_call(adapter_forward, *a, **kw)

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

    def _capture(self, module, inputs, output) -> None:
        self._last_output = output

    def train(self, mode: bool = True):
        # Lightning flips every module to train(); keep the frozen parts in eval mode.
        super().train(mode)
        self.encoder.eval()
        self.losses.eval()
        self.encoder.gaussian_head.train(mode)
        return self

    def training_step(self, batch, batch_idx):
        total = super().training_step(batch, batch_idx)
        if self.loss3d is None:
            return total
        g = final_gaussians(self._last_output)
        terms = self.loss3d(g.means[-1], g.covariances[-1], g.opacities[-1])
        for name, value in terms.items():
            self.log(f"loss/3d_{name}", value)
        total = total + self.lambda_3d * terms["total"]
        self.log("loss/total_with_3d", total)
        return total

    def validation_step(self, batch, batch_idx, dataloader_idx: int = 0):
        tag = VAL_TAGS[dataloader_idx]
        metrics, _, rgb = evaluate_batch(self, batch)
        for name, value in metrics.items():
            self.log(f"val/{tag}/{name}", value, add_dataloader_idx=False)
        if self.logger is not None and hasattr(self.logger, "log_image"):
            gt = torch.cat(list(batch["target"]["image"][0]), dim=-1)
            pred = torch.cat(list(rgb), dim=-1)
            self.logger.log_image(f"val/{tag}/gt_vs_pred", [torch.cat([gt, pred], dim=-2)], step=self.global_step)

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


@torch.no_grad()
def evaluate_batch(wrapper: OverfitWrapper, batch: dict) -> tuple[dict[str, float], Gaussians, Tensor]:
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
    return metrics, g, rgb


def build_model(cfg: DictConfig, loss3d: Loss3D | None = None) -> OverfitWrapper:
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
    return wrapper


def load_head(wrapper: OverfitWrapper, ckpt: Path) -> None:
    state = torch.load(ckpt, map_location="cpu")["state_dict"]
    if not state or any(not k.startswith(TRAINABLE) for k in state):
        raise RuntimeError(f"{ckpt} is not a gaussian_head checkpoint")
    missing, _ = wrapper.load_state_dict(state, strict=False)
    if any(k.startswith(TRAINABLE) for k in missing):
        raise RuntimeError(f"{ckpt} misses gaussian_head weights")
