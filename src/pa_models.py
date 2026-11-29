"""Güç yükselticisi (PA) modelleri.

Şimdilik yalnızca projenin orijinal modeli var:
    memoryless_poly:  x_pa = c1*x + c3*|x|^2*x + c5*|x|^4*x
Bu, baseband'de AM/AM ve AM/PM bozulması üreten tek dereceli (3. ve 5. derece)
intermodülasyon terimlerinden oluşan HAFIZASIZ bir polinomdur. Sembol hızında
uygulandığında yalnızca 16 takımyıldız noktasını sabit 16 başka noktaya taşır.

memory_polynomial ve rapp modelleri Adım 6'da (araştırma uzantısı) eklenecek.
"""
from __future__ import annotations

import torch

from .config import PAConfig
from .modulation import constellation_points


def memoryless_poly(x: torch.Tensor, c1: complex = 1.0, c3: complex = 0.0, c5: complex = 0.0) -> torch.Tensor:
    """Hafızasız tek dereceli polinom PA. x: karmaşık tensör (herhangi bir şekil)."""
    p = x.real**2 + x.imag**2  # |x|^2
    return c1 * x + c3 * p * x + c5 * p * p * x


_PA_REGISTRY = {
    "memoryless_poly": memoryless_poly,
}


def _raw_pa(x: torch.Tensor, pa_cfg: PAConfig) -> torch.Tensor:
    if pa_cfg.model not in _PA_REGISTRY:
        raise ValueError(f"Bilinmeyen PA modeli: {pa_cfg.model}. Seçenekler: {list(_PA_REGISTRY)}")
    return _PA_REGISTRY[pa_cfg.model](x, **pa_cfg.complex_coeffs())


def pa_output_scale(pa_cfg: PAConfig, num_bits_per_symbol: int, device=None) -> float:
    """Eşit olasılıklı QAM takımyıldızında PA çıkışının RMS genliği: sqrt(E|pa(x)|^2)."""
    pts = constellation_points(num_bits_per_symbol, device=device)
    out = _raw_pa(pts, pa_cfg)
    return float(torch.sqrt((out.abs() ** 2).mean()).item())


def apply_pa(x: torch.Tensor, pa_cfg: PAConfig, num_bits_per_symbol: int = 4, enabled: bool = True) -> torch.Tensor:
    """Yapılandırmaya göre PA uygular.

    enabled=False ise x olduğu gibi döner ("PA yok" referansı için).
    normalize_output_power=True ise çıkış, PA'nın takımyıldız üzerindeki ortalama
    çıkış gücüyle ölçeklenip birim güce getirilir (veriye değil modele bağlı sabit ölçek).
    """
    if not enabled:
        return x
    out = _raw_pa(x, pa_cfg)
    if pa_cfg.normalize_output_power:
        out = out / pa_output_scale(pa_cfg, num_bits_per_symbol, device=x.device)
    return out


def pa_constellation(pa_cfg: PAConfig, num_bits_per_symbol: int, device=None) -> torch.Tensor:
    """PA'dan geçirilmiş takımyıldız noktaları (M,), Sionna nokta (= bit etiketi) sırasıyla."""
    pts = constellation_points(num_bits_per_symbol, device=device)
    return apply_pa(pts, pa_cfg, num_bits_per_symbol)
