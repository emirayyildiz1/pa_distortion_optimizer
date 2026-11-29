"""PA modeli testleri."""
import torch

from src.config import PAConfig
from src.modulation import constellation_points
from src.pa_models import apply_pa, memoryless_poly, pa_constellation, pa_output_scale


def _rand_complex(shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.complex(torch.randn(shape, generator=g), torch.randn(shape, generator=g))


def test_identity_when_c3_c5_zero():
    x = _rand_complex((8, 64))
    pa = PAConfig(coeffs={"c1": [1.0, 0.0], "c3": [0.0, 0.0], "c5": [0.0, 0.0]})
    assert torch.allclose(apply_pa(x, pa), x)


def test_disabled_is_identity(cfg):
    x = _rand_complex((3, 64))
    assert apply_pa(x, cfg.pa, enabled=False) is x


def test_output_shape_and_dtype(cfg):
    x = _rand_complex((5, 64)).to(torch.complex64)
    y = apply_pa(x, cfg.pa)
    assert y.shape == x.shape and y.dtype == torch.complex64


def test_matches_original_formula(cfg):
    """Orijinal projedeki apply_pa_distortion ile birebir aynı sonuç."""
    x = _rand_complex((4, 64)).to(torch.complex64)
    c1, c3, c5 = 1.0 + 0.0j, -0.05 + 0.05j, -0.01 + 0.02j
    ref = (c1 * x) + (c3 * torch.abs(x) ** 2 * x) + (c5 * torch.abs(x) ** 4 * x)
    assert torch.allclose(apply_pa(x, cfg.pa), ref, atol=1e-6)


def test_memoryless_is_pointwise():
    """Hafızasız: her sembolün çıkışı yalnızca kendisine bağlı (permütasyona eşdeğişken)."""
    x = _rand_complex((1, 64))
    perm = torch.randperm(64)
    y = memoryless_poly(x, 1.0, -0.05 + 0.05j, -0.01 + 0.02j)
    y_perm = memoryless_poly(x[:, perm], 1.0, -0.05 + 0.05j, -0.01 + 0.02j)
    assert torch.allclose(y[:, perm], y_perm)


def test_output_power_about_085(cfg):
    """İnceleme belgesi: PA çıkış gücü ~0.85 (normalize edilmezse)."""
    p = pa_output_scale(cfg.pa, 4) ** 2
    assert abs(p - 0.85) < 0.01


def test_normalized_output_unit_power(cfg):
    pa = PAConfig(coeffs=cfg.pa.coeffs, normalize_output_power=True)
    pts = pa_constellation(pa, 4)
    assert abs((pts.abs() ** 2).mean().item() - 1.0) < 1e-5


def test_pa_constellation_order(cfg):
    pts = constellation_points(4)
    assert torch.allclose(pa_constellation(cfg.pa, 4), apply_pa(pts, cfg.pa))
