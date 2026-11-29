"""Sionna mapping katmanı etrafında ince sarmalayıcılar.

Sionna 2.x (PyTorch backend) `sionna.phy.mapping` kaynağından doğrulananlar:
  * Constellation("qam", k).points -> (2**k,) birim ortalama enerjili karmaşık noktalar.
  * Nokta indeksinin ikili gösterimi (MSB önce) o noktanın bit etiketidir.
    Mapper bunu bitwise_left_shift(bits, [k-1, ..., 0]) ile uygular.
  * Demapper LLR'ı logit tanımıyla verir: LLR = ln P(b=1|y) / P(b=0|y)  ->  LLR>0 => bit 1.
  * Demapper("app", constellation=Constellation("custom", k, points=...)) özel takımyıldızı destekler.
"""
from __future__ import annotations

from functools import lru_cache

import torch
from sionna.phy.mapping import Constellation, Demapper, Mapper


def _dev(device) -> str:
    return str(torch.device(device)) if device is not None else "cpu"


@lru_cache(maxsize=None)
def _qam_constellation(num_bits_per_symbol: int, device: str) -> Constellation:
    return Constellation("qam", num_bits_per_symbol, device=device)


@lru_cache(maxsize=None)
def get_mapper(num_bits_per_symbol: int, device: str = "cpu") -> Mapper:
    return Mapper(constellation=_qam_constellation(num_bits_per_symbol, _dev(device)), device=_dev(device))


@lru_cache(maxsize=None)
def get_qam_demapper(num_bits_per_symbol: int, device: str = "cpu", method: str = "app") -> Demapper:
    return Demapper(method, constellation=_qam_constellation(num_bits_per_symbol, _dev(device)), device=_dev(device))


def custom_demapper(points: torch.Tensor, num_bits_per_symbol: int, method: str = "app") -> Demapper:
    """Verilen (M,) noktalarla (ör. PA'dan geçmiş takımyıldız) Sionna Demapper'ı.

    normalize/center kapalı: noktalar olduğu gibi kullanılır.
    """
    device = _dev(points.device)
    const = Constellation("custom", num_bits_per_symbol, points=points, normalize=False, center=False, device=device)
    return Demapper(method, constellation=const, device=device)


def constellation_points(num_bits_per_symbol: int, device=None) -> torch.Tensor:
    """Sionna'nın 16-QAM (genel olarak 2**k-QAM) noktaları, (M,) complex64."""
    return _qam_constellation(num_bits_per_symbol, _dev(device))().detach().clone()


def bit_labels(num_bits_per_symbol: int, device=None) -> torch.Tensor:
    """(M, k) {0,1} float tablo: satır m = m'nin k bitlik ikili gösterimi (MSB önce)."""
    k = num_bits_per_symbol
    m = torch.arange(2**k, device=device).unsqueeze(-1)
    shifts = torch.arange(k - 1, -1, -1, device=device)
    return ((m >> shifts) & 1).to(torch.float32)


def map_bits(bits: torch.Tensor, num_bits_per_symbol: int) -> torch.Tensor:
    """(B, N*k) bit -> (B, N) karmaşık sembol (Sionna Mapper)."""
    return get_mapper(num_bits_per_symbol, _dev(bits.device))(bits)
