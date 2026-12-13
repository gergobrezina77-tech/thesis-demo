import math

import numpy as np
import torch
from plyfile import PlyData, PlyElement

from thesis_demo.gt_gaussians import covariances, load_ply, render_harmonics, visible_mask


def write_ply(path, rot_wxyz):
    n = len(rot_wxyz)
    names = ["x", "y", "z"] + [f"f_dc_{i}" for i in range(3)] + [f"f_rest_{i}" for i in range(45)]
    names += ["opacity"] + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)]
    data = np.zeros(n, dtype=[(name, "f4") for name in names])
    for i, q in enumerate(rot_wxyz):
        data["x"][i], data["y"][i], data["z"][i] = i, 0.0, 1.0
        for c in range(3):
            data[f"f_dc_{c}"][i] = 100 + c
        for j in range(45):
            data[f"f_rest_{j}"][i] = j
        data["opacity"][i] = 0.0
        for k, s in enumerate((1.0, 2.0, 3.0)):
            data[f"scale_{k}"][i] = math.log(s)
        for k in range(4):
            data[f"rot_{k}"][i] = q[k]
    PlyData([PlyElement.describe(data, "vertex")]).write(str(path))


def test_load_ply(tmp_path):
    c = math.cos(math.pi / 4)
    write_ply(tmp_path / "gt.ply", [(1, 0, 0, 0), (c, 0, 0, c)])
    gt = load_ply(tmp_path / "gt.ply")
    assert gt.harmonics.shape == (2, 3, 16)
    assert torch.allclose(gt.harmonics[0, :, 0], torch.tensor([100.0, 101.0, 102.0]))

    # f_rest is channel-major: channel c holds f_rest_{15c} .. f_rest_{15c+14}.
    assert torch.allclose(gt.harmonics[0, 2, 1:], torch.arange(30, 45, dtype=torch.float32))
    assert torch.allclose(gt.opacities, torch.full((2,), 0.5))
    cov = covariances(gt)
    assert torch.allclose(cov[0], torch.diag(torch.tensor([1.0, 4.0, 9.0])), atol=1e-5)

    # 90 degrees about z swaps the x and y axis lengths.
    assert torch.allclose(cov[1], torch.diag(torch.tensor([4.0, 1.0, 9.0])), atol=1e-5)
    assert render_harmonics(gt).shape == (2, 3, 9)


def test_visible_mask():
    means = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 3.0], [0.0, 0.0, -1.0], [5.0, 0.0, 1.0]])
    k = torch.tensor([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
    depth = torch.full((1, 8, 8), 2.0)
    mask = visible_mask(means, torch.eye(4)[None], k[None], depth)
    assert mask.tolist() == [True, False, False, False]
