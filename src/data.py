"""Veri üretimi — PA + kanal + gürültü zincirinin TEK kaynağı.

Zincir (orijinal proje ile aynı):
    bits (B, N*k) -> Sionna Mapper (16-QAM, Gray, birim enerji) -> x (B, N)
    x_pa = PA(x)                                  # hafızasız, sembol hızında
    y    = h * x_pa + n,  h ~ CN(0,1) paket başına, n ~ CN(0, no)
    no   = 1 / (Eb/N0 * k * r)                    # birim sembol enerjisine göre

Model girdileri burada değil, model tarafında (src/receivers/neural.py: build_features) seçilir.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Sequence

import torch

from .channel import awgn, ebnodb_to_no, rayleigh_block
from .config import Config
from .modulation import map_bits
from .pa_models import apply_pa

EbNoSpec = float | int | Sequence[float] | torch.Tensor


@dataclass
class Batch:
    bits: torch.Tensor          # (B, N*k) float {0,1}
    x: torch.Tensor             # (B, N) complex — ideal semboller
    x_pa: torch.Tensor          # (B, N) complex — PA çıkışı
    h: torch.Tensor             # (B, 1) complex — kanal
    no: torch.Tensor            # (B, 1) float — gürültü varyansı
    ebno_db: torch.Tensor       # (B, 1) float
    y: torch.Tensor             # (B, N) complex — alınan sinyal
    y_nopa: torch.Tensor | None = None  # (B, N) aynı bit/h/gürültü ile PA'sız alım (referans)

    def to(self, device) -> "Batch":
        kw = {f.name: (getattr(self, f.name).to(device) if getattr(self, f.name) is not None else None)
              for f in fields(self)}
        return Batch(**kw)

    def __getitem__(self, idx) -> "Batch":
        """Paket ekseninde dilimleme (ör. batch[i:j])."""
        kw = {f.name: (getattr(self, f.name)[idx] if getattr(self, f.name) is not None else None)
              for f in fields(self)}
        return Batch(**kw)

    @property
    def batch_size(self) -> int:
        return self.bits.shape[0]


def _ebno_tensor(ebno_db: EbNoSpec, batch_size: int, generator, device) -> torch.Tensor:
    """Eb/N0'ı (B,1) tensöre çevirir.

    - skaler: tüm paketler aynı SNR
    - (lo, hi) ikilisi: her paket için U[lo, hi] dB örneklenir
    - (B,) veya (B,1) tensör: olduğu gibi
    """
    if isinstance(ebno_db, torch.Tensor):
        t = ebno_db.to(device=device, dtype=torch.float32)
        if t.dim() == 0:
            return t.expand(batch_size, 1).clone()
        return t.reshape(batch_size, 1)
    if isinstance(ebno_db, (int, float)):
        return torch.full((batch_size, 1), float(ebno_db), device=device)
    lo, hi = (float(v) for v in ebno_db)
    u = torch.rand((batch_size, 1), generator=generator, device=device)
    return lo + (hi - lo) * u


def generate_batch(cfg: Config, batch_size: int, ebno_db: EbNoSpec, generator: torch.Generator | None = None,
                   device=None, pa_enabled: bool = True, with_nopa: bool = False) -> Batch:
    """Bir paket yığını üretir.

    generator verilirse tüm rastgelelik (bit, SNR, h, gürültü) ondan çekilir -> deterministik.
    Rastgele sayı çekme sırası sabittir: bitler, SNR, h, gürültü.
    with_nopa=True ise aynı bit/h/gürültü ile PA'sız alınan sinyal de döner (eşleştirilmiş referans).
    """
    if generator is not None:
        device = generator.device
    device = torch.device(device) if device is not None else torch.device("cpu")
    k = cfg.system.num_bits_per_symbol
    n_bits = cfg.system.num_bits

    bits = torch.randint(0, 2, (batch_size, n_bits), generator=generator, device=device).to(torch.float32)
    ebno = _ebno_tensor(ebno_db, batch_size, generator, device)
    h = rayleigh_block(batch_size, generator=generator, device=device)

    x = map_bits(bits, k)
    x_pa = apply_pa(x, cfg.pa, k, enabled=pa_enabled)
    no = ebnodb_to_no(ebno, k, cfg.system.coderate, device=device)

    noise_free = h * x_pa
    y = awgn(noise_free, no, generator=generator)
    y_nopa = None
    if with_nopa:
        n = y - noise_free  # aynı gürültü gerçekleşmesi
        y_nopa = h * x + n
    return Batch(bits=bits, x=x, x_pa=x_pa, h=h, no=no, ebno_db=ebno, y=y, y_nopa=y_nopa)


def snr_seed(base_seed: int, ebno_db: float) -> int:
    """Her SNR noktası için bağımsız ama tekrarlanabilir test seed'i.

    SNR listesi değişse bile belirli bir (base_seed, ebno_db) çifti hep aynı test setini verir.
    """
    return int(base_seed) * 10007 + int(round(float(ebno_db) * 100))


def iterate_test_chunks(cfg: Config, ebno_db: float, num_packets: int, chunk_packets: int, base_seed: int,
                        device=None, with_nopa: bool = True):
    """Bir SNR noktasının sabit test setini parça parça üretir (tüm alıcılar aynı parçaları görür).

    Veri her zaman CPU generator'ı ile üretilip sonra `device`'a taşınır: CPU ve CUDA RNG akışları
    farklı olduğundan, böylece test seti çalışılan cihazdan bağımsız olarak birebir aynı kalır.
    """
    device = torch.device(device) if device is not None else torch.device("cpu")
    from .utils import make_generator

    g = make_generator(snr_seed(base_seed, ebno_db), "cpu")
    done = 0
    while done < num_packets:
        b = min(chunk_packets, num_packets - done)
        yield generate_batch(cfg, b, float(ebno_db), generator=g, with_nopa=with_nopa).to(device)
        done += b
