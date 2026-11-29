"""Hata oranı metrikleri. Toplamalar sayım (int) olarak tutulur ki parça parça değerlendirme kesin olsun."""
from __future__ import annotations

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
    """Parçalar üzerinde bit/blok hatalarını biriktirir."""

    def __init__(self) -> None:
        self.bit_err = 0
        self.bits = 0
        self.blk_err = 0
        self.blocks = 0

    def update(self, bits_hat: torch.Tensor, bits: torch.Tensor) -> None:
        self.bit_err += bit_errors(bits_hat, bits)
        self.bits += bits.numel()
        self.blk_err += block_errors(bits_hat, bits)
        self.blocks += bits.shape[0]

    @property
    def ber(self) -> float:
        return self.bit_err / max(self.bits, 1)

    @property
    def bler(self) -> float:
        return self.blk_err / max(self.blocks, 1)
