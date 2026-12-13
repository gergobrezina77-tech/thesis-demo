import torch
from jaxtyping import Float
from torch import Tensor

# Real SH normalization constants of degree 2 (same values as the 3DGS rasterizer).
SH_C2_2 = 0.31539156525252005
SH_C2_4 = 0.5462742152960396


def _e3nn_to_standard_matrix(d_sh: int) -> Float[Tensor, "d_sh d_sh"]:
    # The stock DepthSplat rasterizer evaluates SH in e3nn's axis convention, the
    # original 3DGS (and every 3DGS .ply) uses the standard one. Degrees 0 to 2 only.
    if d_sh not in (1, 4, 9):
        raise ValueError("Only SH degrees 0, 1 and 2 are supported.")
    r = SH_C2_4 / SH_C2_2
    m = torch.zeros(d_sh, d_sh, dtype=torch.float64)
    m[0, 0] = 1.0
    if d_sh >= 4:
        m[1, 2] = -1.0
        m[2, 3] = -1.0
        m[3, 1] = 1.0
    if d_sh == 9:
        m[4, 5] = -1.0
        m[5, 7] = 1.0
        m[6, 6] = -0.5
        m[6, 8] = 0.5 * r
        m[7, 4] = -1.0
        m[8, 6] = -1.5 / r
        m[8, 8] = -0.5
    return m


def e3nn_to_standard_sh(sh: Float[Tensor, "*batch 3 d_sh"]) -> Float[Tensor, "*batch 3 d_sh"]:
    m = _e3nn_to_standard_matrix(sh.shape[-1]).to(sh)
    return sh @ m.T


def standard_to_e3nn_sh(sh: Float[Tensor, "*batch 3 d_sh"]) -> Float[Tensor, "*batch 3 d_sh"]:
    m = torch.linalg.inv(_e3nn_to_standard_matrix(sh.shape[-1])).to(sh)
    return sh @ m.T
