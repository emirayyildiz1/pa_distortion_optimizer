"""Klasik (parametresiz) alıcılar.

- zf_standard        : ZF + ideal 16-QAM ızgarasına göre Sionna APP demapper (orijinal projedeki "Klasik ZF").
- zf_pa_aware_ml     : ZF + PA'dan geçirilmiş 16 noktaya en yakın komşu (ML, sert karar). 16 sayılık lookup.
- zf_pa_aware_app    : ZF + PA'lı 16 noktayla Sionna custom-constellation APP demapper (soft LLR).

Hepsi mükemmel CSI varsayar (h alıcıda biliniyor).
"""
from __future__ import annotations

import torch

from ..config import Config
from ..data import Batch
from ..modulation import bit_labels, constellation_points, custom_demapper, get_qam_demapper
from ..pa_models import pa_constellation


def zf_equalize(y: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """Zero-forcing: x_hat = y / h (h: (B,1) paket başına)."""
    return y / h


def effective_noise(no: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """ZF sonrası etkin gürültü varyansı: no / |h|^2, şekil (B,1)."""
    return no / (h.real**2 + h.imag**2)


def zf_standard(y: torch.Tensor, h: torch.Tensor, no: torch.Tensor, num_bits_per_symbol: int) -> torch.Tensor:
    """Orijinal 'Klasik ZF' alıcı: ideal QAM ızgarasına göre APP LLR'ları, (B, N*k)."""
    x_hat = zf_equalize(y, h)
    demapper = get_qam_demapper(num_bits_per_symbol, str(y.device), "app")
    return demapper(x_hat, effective_noise(no, h))


def zf_pa_aware_ml(y: torch.Tensor, h: torch.Tensor, ref_points: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """ZF + PA'lı takımyıldıza en yakın komşu kararı.

    y, h: (B,N) / (B,1) complex; ref_points: (M,) complex = pa(constellation); labels: (M,k) {0,1}.
    Dönüş: (B, N*k) float sert bitler.
    """
    x_hat = zf_equalize(y, h)
    d = (x_hat.unsqueeze(-1) - ref_points.view(1, 1, -1)).abs()  # (B,N,M)
    idx = d.argmin(dim=-1)                                      # (B,N)
    return labels[idx].reshape(y.shape[0], -1).float()          # (B, N*k)


def zf_pa_aware_app(y: torch.Tensor, h: torch.Tensor, no: torch.Tensor, demapper) -> torch.Tensor:
    """ZF + PA'lı takımyıldız için APP LLR'ları (Sionna custom constellation), (B, N*k)."""
    return demapper(zf_equalize(y, h), effective_noise(no, h))


# ---------------------------------------------------------------------------
# Ortak alıcı arayüzü: receiver(batch) -> (bits_hat, llr | None)
# ---------------------------------------------------------------------------
class Receiver:
    name: str = "receiver"
    num_parameters: int = 0

    def __call__(self, batch: Batch) -> tuple[torch.Tensor, torch.Tensor | None]:
        raise NotImplementedError


class ZFStandard(Receiver):
    """signal='y_nopa' verilirse aynı gerçekleşmelerde 'PA yok' referansı olarak çalışır."""

    def __init__(self, cfg: Config, signal: str = "y", name: str | None = None):
        self.k = cfg.system.num_bits_per_symbol
        self.signal = signal
        self.name = name or ("no_pa_zf" if signal == "y_nopa" else "zf_standard")

    def __call__(self, batch: Batch):
        y = getattr(batch, self.signal)
        if y is None:
            raise ValueError(f"Batch içinde '{self.signal}' yok (generate_batch(..., with_nopa=True) gerekli).")
        llr = zf_standard(y, batch.h, batch.no, self.k)
        return (llr > 0).float(), llr


class ZFPAAwareML(Receiver):
    name = "zf_pa_aware_ml"

    def __init__(self, cfg: Config, device="cpu"):
        k = cfg.system.num_bits_per_symbol
        self.ref_points = pa_constellation(cfg.pa, k, device=device)
        self.labels = bit_labels(k, device=device)

    def __call__(self, batch: Batch):
        return zf_pa_aware_ml(batch.y, batch.h, self.ref_points, self.labels), None


class NoPAML(Receiver):
    """Tanı amaçlı: PA'sız alım (y_nopa) + ideal ızgaraya en yakın komşu (sembol bazlı ML).

    Kesin analitik teori (metrics.ber_16qam_rayleigh_theory) sembol bazlı ML kararı içindir; Sionna APP
    demapper ise bit bazlı MAP karar verir ve düşük SNR'da biraz daha düşük BER verir. Simülasyon zincirini
    teoriyle birebir karşılaştırmak için bu alıcı kullanılır.
    """

    name = "no_pa_ml"

    def __init__(self, cfg: Config, device="cpu"):
        k = cfg.system.num_bits_per_symbol
        self.points = constellation_points(k, device=device)
        self.labels = bit_labels(k, device=device)

    def __call__(self, batch: Batch):
        if batch.y_nopa is None:
            raise ValueError("Batch içinde 'y_nopa' yok (generate_batch(..., with_nopa=True) gerekli).")
        return zf_pa_aware_ml(batch.y_nopa, batch.h, self.points, self.labels), None


class ZFPAAwareAPP(Receiver):
    name = "zf_pa_aware_app"

    def __init__(self, cfg: Config, device="cpu"):
        k = cfg.system.num_bits_per_symbol
        self.demapper = custom_demapper(pa_constellation(cfg.pa, k, device=device), k, "app")

    def __call__(self, batch: Batch):
        llr = zf_pa_aware_app(batch.y, batch.h, batch.no, self.demapper)
        return (llr > 0).float(), llr


def build_classical_receivers(cfg: Config, names: list[str], device="cpu") -> list[Receiver]:
    table = {
        "no_pa_zf": lambda: ZFStandard(cfg, signal="y_nopa"),
        "no_pa_ml": lambda: NoPAML(cfg, device),
        "zf_standard": lambda: ZFStandard(cfg),
        "zf_pa_aware_ml": lambda: ZFPAAwareML(cfg, device),
        "zf_pa_aware_app": lambda: ZFPAAwareAPP(cfg, device),
    }
    unknown = [n for n in names if n not in table]
    if unknown:
        raise ValueError(f"Bilinmeyen klasik alıcı(lar): {unknown}. Seçenekler: {list(table)}")
    return [table[n]() for n in names]


CLASSICAL_NAMES = ["no_pa_zf", "no_pa_ml", "zf_standard", "zf_pa_aware_ml", "zf_pa_aware_app"]
