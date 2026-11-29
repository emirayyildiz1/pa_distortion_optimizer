"""Alıcı testleri: gürültüsüz ve PA yokken tüm alıcılar BER=0."""
import torch

from src.config import PAConfig
from src.data import generate_batch
from src.metrics import ErrorCounter, ber, ber_16qam_rayleigh_theory
from src.modulation import bit_labels, constellation_points
from src.pa_models import pa_constellation
from src.receivers.classical import CLASSICAL_NAMES, build_classical_receivers, zf_pa_aware_ml
from src.utils import make_generator

NOISELESS_DB = 200.0  # pratikte gürültüsüz


def _no_pa(cfg):
    return cfg.replace(pa={"coeffs": {"c1": [1.0, 0.0], "c3": [0.0, 0.0], "c5": [0.0, 0.0]}})


def test_all_classical_zero_ber_noiseless_no_pa(cfg):
    cfg0 = _no_pa(cfg)
    batch = generate_batch(cfg0, 256, NOISELESS_DB, generator=make_generator(0), with_nopa=True)
    for rx in build_classical_receivers(cfg0, CLASSICAL_NAMES):
        bits_hat, _ = rx(batch)
        assert ber(bits_hat, batch.bits) == 0.0, rx.name


def test_pa_aware_zero_ber_noiseless_with_pa(cfg):
    batch = generate_batch(cfg, 256, NOISELESS_DB, generator=make_generator(1), with_nopa=True)
    for rx in build_classical_receivers(cfg, ["no_pa_zf", "zf_pa_aware_ml", "zf_pa_aware_app"]):
        bits_hat, _ = rx(batch)
        assert ber(bits_hat, batch.bits) == 0.0, rx.name


def test_ml_on_reference_points_returns_labels(cfg):
    """PA'lı noktaların kendisi verilirse ML kararı tam olarak etiket tablosunu vermeli."""
    ref = pa_constellation(cfg.pa, 4)
    labels = bit_labels(4)
    y = ref.view(1, -1)
    h = torch.ones(1, 1, dtype=torch.complex64)
    assert torch.equal(zf_pa_aware_ml(y, h, ref, labels), labels.reshape(1, -1))


def test_llr_sign_convention(cfg):
    """Sionna: LLR > 0  =>  bit 1. Gürültüsüzde LLR işaretleri bitlerle uyumlu olmalı."""
    batch = generate_batch(_no_pa(cfg), 64, 30.0, generator=make_generator(2))
    rx = build_classical_receivers(_no_pa(cfg), ["zf_standard"])[0]
    _, llr = rx(batch)
    agree = ((llr > 0).float() == batch.bits).float().mean().item()
    assert agree > 0.99


import pytest  # noqa: E402


@pytest.mark.parametrize("ebno", [0.0, 15.0])
def test_no_pa_ml_matches_theory(cfg, ebno):
    """PA yok + ZF + sembol ML: Monte-Carlo BER kesin teoriye 4 standart hata içinde uymalı."""
    rx = build_classical_receivers(cfg, ["no_pa_ml"])[0]
    c = ErrorCounter()
    g = make_generator(3)
    for _ in range(4):
        b = generate_batch(cfg, 8192, ebno, generator=g, with_nopa=True)
        c.update(rx(b)[0], b.bits)
    th = ber_16qam_rayleigh_theory(ebno)
    assert abs(c.ber - th) < 4 * c.ber_std_error


def test_app_not_worse_than_ml_at_low_snr(cfg):
    """Bit bazlı MAP (Sionna APP) BER'i, aynı veride sembol bazlı ML'den kötü olmamalı (0 dB)."""
    b = generate_batch(cfg, 8192, 0.0, generator=make_generator(5), with_nopa=True)
    app, ml = build_classical_receivers(cfg, ["no_pa_zf", "no_pa_ml"])
    assert ber(app(b)[0], b.bits) <= ber(ml(b)[0], b.bits)


def test_pa_aware_beats_standard_with_pa(cfg):
    g = make_generator(4)
    b = generate_batch(cfg, 8192, 25.0, generator=g)
    std, ml = build_classical_receivers(cfg, ["zf_standard", "zf_pa_aware_ml"])
    assert ber(ml(b)[0], b.bits) < ber(std(b)[0], b.bits)


def test_theory_known_values():
    # Elle hesaplanmış kesin değerler (Gray 16-QAM, Rayleigh)
    assert abs(ber_16qam_rayleigh_theory(30.0) - 4.962e-4) < 2e-6
    assert abs(ber_16qam_rayleigh_theory(20.0) - 4.885e-3) < 2e-6
