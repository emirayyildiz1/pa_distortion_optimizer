"""Veri üretimi testleri: şekiller, güç, seed ile deterministiklik."""
import torch
from sionna.phy.mapping import Constellation, Mapper
from sionna.phy.utils import ebnodb2no

from src.channel import ebnodb_to_no
from src.data import generate_batch
from src.modulation import bit_labels, constellation_points, map_bits
from src.utils import make_generator


def test_shapes(cfg):
    b = generate_batch(cfg, 7, 10.0, generator=make_generator(0), with_nopa=True)
    N, nb = cfg.system.num_symbols, cfg.system.num_bits
    assert b.bits.shape == (7, nb)
    for t in (b.x, b.x_pa, b.y, b.y_nopa):
        assert t.shape == (7, N) and t.is_complex()
    for t in (b.h, b.no, b.ebno_db):
        assert t.shape == (7, 1)
    assert set(b.bits.unique().tolist()) <= {0.0, 1.0}


def test_determinism_with_seed(cfg):
    b1 = generate_batch(cfg, 16, (0.0, 30.0), generator=make_generator(123))
    b2 = generate_batch(cfg, 16, (0.0, 30.0), generator=make_generator(123))
    b3 = generate_batch(cfg, 16, (0.0, 30.0), generator=make_generator(124))
    assert torch.equal(b1.bits, b2.bits) and torch.equal(b1.y, b2.y) and torch.equal(b1.ebno_db, b2.ebno_db)
    assert not torch.equal(b1.y, b3.y)


def test_symbol_and_channel_power(cfg):
    b = generate_batch(cfg, 20000, 10.0, generator=make_generator(1))
    assert abs((b.x.abs() ** 2).mean().item() - 1.0) < 0.01          # birim sembol enerjisi
    assert abs((b.x_pa.abs() ** 2).mean().item() - 0.8506) < 0.01    # normalize edilmemiş PA çıkışı
    assert abs((b.h.abs() ** 2).mean().item() - 1.0) < 0.03          # E|h|^2 = 1


def test_noise_variance(cfg):
    b = generate_batch(cfg, 5000, 5.0, generator=make_generator(2), with_nopa=True)
    n = b.y - b.h * b.x_pa
    measured = (n.abs() ** 2).mean().item()
    assert abs(measured / b.no[0, 0].item() - 1.0) < 0.02
    # PA'sız referans aynı gürültüyü kullanır
    assert torch.allclose(b.y_nopa - b.h * b.x, n, atol=1e-5)


def test_ebno_range_sampling(cfg):
    b = generate_batch(cfg, 4000, (0.0, 30.0), generator=make_generator(3))
    e = b.ebno_db.squeeze()
    assert e.min() >= 0.0 and e.max() <= 30.0
    assert abs(e.mean().item() - 15.0) < 0.6


def test_no_matches_sionna(cfg):
    for e in (0.0, 7.5, 15.0, 30.0):
        assert abs(ebnodb_to_no(e, 4).item() - ebnodb2no(e, 4, 1.0).item()) < 1e-9


def test_labels_match_sionna_mapper():
    """Nokta k'nın bitleri = k'nın 4 bitlik ikili gösterimi (MSB önce)."""
    pts = constellation_points(4)
    labels = bit_labels(4)
    assert torch.allclose(Constellation("qam", 4, device="cpu").points, pts)
    mapped = Mapper("qam", 4, device="cpu")(labels.reshape(1, -1)).squeeze(0)
    assert torch.allclose(mapped, pts)
    assert torch.allclose(map_bits(labels.reshape(1, -1), 4).squeeze(0), pts)
