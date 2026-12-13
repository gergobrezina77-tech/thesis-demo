import pytest
import torch

from thesis_demo.sh import e3nn_to_standard_sh, standard_to_e3nn_sh


@pytest.mark.parametrize("d_sh", [1, 4, 9])
def test_round_trip(d_sh):
    sh = torch.randn(5, 3, d_sh, dtype=torch.float64)
    assert torch.allclose(e3nn_to_standard_sh(standard_to_e3nn_sh(sh)), sh, atol=1e-12)
    assert torch.allclose(standard_to_e3nn_sh(e3nn_to_standard_sh(sh)), sh, atol=1e-12)


def test_degree_one_permutation():
    # e3nn coefficient 1 is the standard coefficient 3 (A2 mask_render mapping).
    e3nn = torch.zeros(1, 3, 4)
    e3nn[..., 1] = 1.0
    expected = torch.zeros(1, 3, 4)
    expected[..., 3] = 1.0
    assert torch.equal(e3nn_to_standard_sh(e3nn), expected)


def test_degree_three_rejected():
    with pytest.raises(ValueError):
        standard_to_e3nn_sh(torch.zeros(1, 3, 16))
