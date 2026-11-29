"""Hata oranı metrikleri. Toplamalar sayım (int) olarak tutulur ki parça parça değerlendirme kesin olsun."""
from __future__ import annotations

import math

import torch


def bit_errors(bits_hat: torch.Tensor, bits: torch.Tensor) -> int:
    """Hatalı bit sayısı."""
    return int((bits_hat.to(bits.dtype) != bits).sum().item())


def ber(bits_hat: torch.Tensor, bits: torch.Tensor) -> float:
    """Bit hata oranı."""
    return bit_errors(bits_hat, bits) / bits.numel()


def block_errors(bits_hat: torch.Tensor, bits: torch.Tensor) -> int:
    """En az bir bit hatası içeren paket (satır) sayısı."""
    wrong = (bits_hat.to(bits.dtype) != bits).reshape(bits.shape[0], -1)
    return int(wrong.any(dim=1).sum().item())


def bler(bits_hat: torch.Tensor, bits: torch.Tensor) -> float:
    """Blok (paket) hata oranı."""
    return block_errors(bits_hat, bits) / bits.shape[0]


class ErrorCounter:
    """Parçalar üzerinde bit/blok hatalarını biriktirir.

    Blok sönümlemede aynı paketteki hatalar ilişkilidir (aynı h). Bu yüzden BER'in standart hatası
    bit sayısından değil, paket başına hata oranlarının örnek varyansından hesaplanır.
    """

    def __init__(self) -> None:
        self.bit_err = 0
        self.bits = 0
        self.blk_err = 0
        self.blocks = 0
        self._sum_sq = 0.0  # paket başına hata sayılarının kareleri toplamı
        self._bits_per_block = None

    def update(self, bits_hat: torch.Tensor, bits: torch.Tensor) -> None:
        wrong = (bits_hat.to(bits.dtype) != bits).reshape(bits.shape[0], -1)
        per_block = wrong.sum(dim=1).to(torch.float64)
        self.bit_err += int(per_block.sum().item())
        self.bits += bits.numel()
        self.blk_err += int((per_block > 0).sum().item())
        self.blocks += bits.shape[0]
        self._sum_sq += float((per_block**2).sum().item())
        self._bits_per_block = wrong.shape[1]

    @property
    def ber_std_error(self) -> float:
        """BER tahmininin standart hatası (paketler bağımsız varsayılarak)."""
        if self.blocks < 2 or not self._bits_per_block:
            return float("nan")
        n = self._bits_per_block
        mean = self.bit_err / self.blocks
        var = (self._sum_sq - self.blocks * mean**2) / (self.blocks - 1)
        return math.sqrt(max(var, 0.0) / self.blocks) / n

    @property
    def ber(self) -> float:
        return self.bit_err / max(self.bits, 1)

    @property
    def bler(self) -> float:
        return self.blk_err / max(self.blocks, 1)


def _rayleigh_avg_q(gamma_bar):
    """E[Q(sqrt(2*gamma))], gamma ~ Exp(ortalama gamma_bar)."""
    return 0.5 * (1.0 - math.sqrt(gamma_bar / (1.0 + gamma_bar)))


def ber_16qam_rayleigh_theory(ebno_db: float, coderate: float = 1.0) -> float:
    """Gray 16-QAM, Rayleigh (E|h|^2=1), mükemmel CSI, PA YOK için kesin (sembol bazlı ML) BER.

    AWGN'de koşullu BER: (3Q(a) + 2Q(3a) - Q(5a)) / 4,  a = sqrt(|h|^2 / (5 N0)), N0 = 1/(4 r Eb/N0).
    Her terim |h|^2 ~ Exp(1) üzerinde kapalı formda ortalanır.
    """
    no = 1.0 / (10.0 ** (ebno_db / 10.0) * 4 * coderate)
    terms = {k: _rayleigh_avg_q(k * k / (10.0 * no)) for k in (1, 3, 5)}
    return (3 * terms[1] + 2 * terms[3] - terms[5]) / 4.0
