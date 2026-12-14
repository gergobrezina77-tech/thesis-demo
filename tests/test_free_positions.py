import math

import torch
from torch import nn

from thesis_demo.free_positions import OffsetHead, apply_offsets, offset_means
from src.model.encoder.common.gaussian_adapter import Gaussians


def gaussian_head(c_in: int = 8, c_out: int = 37) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, 1, 1, padding_mode="replicate"), nn.GELU(),
                         nn.Conv2d(c_out, c_out, 3, 1, 1, padding_mode="replicate"))


def test_offset_head_starts_at_zero_and_copies_the_first_layer():
    head = gaussian_head()
    offset_head = OffsetHead(head)
    assert torch.equal(offset_head(torch.randn(2, 8, 5, 7)), torch.zeros(2, 3, 5, 7))
    assert torch.equal(offset_head.net[0].weight, head[0].weight)
    assert offset_head.net[0].weight is not head[0].weight


def test_offset_means_scales_by_depth_and_rotates_to_world():
    # Camera rotated 90 deg about world z: camera x is world y.
    c, s = math.cos(math.pi / 2), math.sin(math.pi / 2)
    extrinsics = torch.eye(4)
    extrinsics[:2, :2] = torch.tensor([[c, -s], [s, c]])
    means = torch.zeros(1, 1, 2, 1, 1, 3)
    offsets = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.5]]).view(1, 1, 2, 1, 1, 3)
    depths = torch.tensor([2.0, 4.0]).view(1, 1, 2, 1, 1)
    moved = offset_means(means, offsets, depths, extrinsics.view(1, 1, 1, 1, 1, 4, 4))
    torch.testing.assert_close(moved[0, 0, :, 0, 0], torch.tensor([[0.0, 2.0, 0.0], [0.0, 0.0, 2.0]]), atol=1e-6, rtol=0)


def test_apply_offsets_keeps_everything_but_the_means():
    b, v, h, w = 1, 2, 3, 4
    g = Gaussians(means=torch.randn(b, v, h * w, 1, 1, 3), covariances=torch.randn(b, v, h * w, 1, 1, 3, 3),
                  scales=torch.rand(b, v, h * w, 1, 1, 3), rotations=torch.randn(b, v, h * w, 1, 1, 4),
                  harmonics=torch.randn(b, v, h * w, 1, 1, 3, 9), opacities=torch.rand(b, v, h * w, 1, 1))
    extrinsics = torch.eye(4).expand(b, v, 1, 1, 1, 4, 4)
    depths = torch.ones(b, v, h * w, 1, 1)
    same = apply_offsets(g, torch.zeros(b * v, 3, h, w), extrinsics, depths)
    assert torch.equal(same.means, g.means) and same.covariances is g.covariances
    offsets = torch.zeros(b * v, 3, h, w)
    offsets[1, 2, 0, 1] = 0.25  # view 1, pixel (row 0, col 1): along the optical axis
    moved = apply_offsets(g, offsets, extrinsics, depths)
    delta = moved.means - g.means
    expected = torch.zeros_like(delta)
    expected[0, 1, 1, 0, 0, 2] = 0.25
    torch.testing.assert_close(delta, expected, atol=1e-6, rtol=0)
