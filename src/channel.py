"""Kanal modelleri: blok Rayleigh sönümlemesi ve AWGN.

Pilot tabanlı kanal kestirimi (mükemmel CSI yerine) Adım 6'da eklenecek.
"""
from __future__ import annotations

import math

import torch


def complex_normal(shape, variance: torch.Tensor | float = 1.0, generator: torch.Generator | None = None,
                   device=None) -> torch.Tensor:
    """CN(0, variance) örnekleri. variance, shape'e yayınlanabilir (broadcast) bir tensör olabilir."""
    re = torch.randn(shape, generator=generator, device=device)
    im = torch.randn(shape, generator=generator, device=device)
    std = torch.sqrt(torch.as_tensor(variance, dtype=re.dtype, device=re.device) / 2.0)
    return torch.complex(re * std, im * std)


def rayleigh_block(batch_size: int, generator: torch.Generator | None = None, device=None) -> torch.Tensor:
    """Paket başına tek kanal katsayısı h ~ CN(0,1), şekil (B, 1)."""
    return complex_normal((batch_size, 1), 1.0, generator=generator, device=device)


def awgn(x: torch.Tensor, no: torch.Tensor | float, generator: torch.Generator | None = None) -> torch.Tensor:
    """y = x + n, n ~ CN(0, no). no skaler ya da x'e yayınlanabilir (örn. (B,1))."""
    return x + complex_normal(x.shape, no, generator=generator, device=x.device)


def ebnodb_to_no(ebno_db: torch.Tensor | float, num_bits_per_symbol: int, coderate: float = 1.0,
                 device=None) -> torch.Tensor:
    """Sionna `ebnodb2no` ile aynı formül (birim sembol enerjisine göre): No = 1 / (Eb/N0 * r * k).

    Sionna'nın fonksiyonu varsayılan cihazını kendi global config'inden aldığı için burada
    cihaz kontrolü bizde olsun diye aynı ifade açıkça yazıldı; tests/test_data.py iki sonucun
    eşit olduğunu doğrular.
    """
    ebno_db = torch.as_tensor(ebno_db, dtype=torch.float32, device=device)
    return 1.0 / (10.0 ** (ebno_db / 10.0) * coderate * num_bits_per_symbol)


def no_to_ebnodb(no: float, num_bits_per_symbol: int, coderate: float = 1.0) -> float:
    return 10.0 * math.log10(1.0 / (no * coderate * num_bits_per_symbol))
