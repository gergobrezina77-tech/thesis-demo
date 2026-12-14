import copy
from dataclasses import replace

from einops import rearrange
from jaxtyping import Float
from torch import Tensor, nn


class OffsetHead(nn.Module):
    # gaussian_head's first conv + GELU (pretrained weights copied) and a zero-initialized 3-channel conv:
    # a camera-frame 3D offset of every per-pixel Gaussian, so training starts from DepthSplat's centers.
    def __init__(self, gaussian_head: nn.Sequential) -> None:
        super().__init__()
        first = copy.deepcopy(gaussian_head[0])
        last = nn.Conv2d(first.out_channels, 3, 3, 1, 1, padding_mode="replicate")
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.net = nn.Sequential(first, copy.deepcopy(gaussian_head[1]), last)

    def forward(self, x: Float[Tensor, "bv c h w"]) -> Float[Tensor, "bv 3 h w"]:
        return self.net(x)


def offset_means(
    means: Float[Tensor, "b v r srf spp 3"],
    offsets: Float[Tensor, "b v r srf spp 3"],
    depths: Float[Tensor, "b v r srf spp"],
    extrinsics: Float[Tensor, "b v #r #srf #spp 4 4"],
) -> Float[Tensor, "b v r srf spp 3"]:
    # The offset is in camera axes and in units of the pixel's depth (z: relative depth change,
    # x/y: sideways), rotated to world space; unbounded, unlike DepthSplat's +-0.5 px ray shift.
    world = (extrinsics[..., :3, :3] @ offsets[..., None])[..., 0]
    return means + depths[..., None] * world


def apply_offsets(gaussians, offsets: Float[Tensor, "bv 3 h w"], extrinsics: Tensor, depths: Tensor):
    # Shifts the adapter output (per-pixel Gaussians, one surface, one sample) by the OffsetHead output.
    b, v = extrinsics.shape[:2]
    offsets = rearrange(offsets.float(), "(b v) c h w -> b v (h w) () () c", b=b, v=v)
    return replace(gaussians, means=offset_means(gaussians.means, offsets, depths, extrinsics))
