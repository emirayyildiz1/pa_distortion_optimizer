"""Nöral alıcı testleri: şekiller, parametre sayıları, eski mimariyle birebir uyum, checkpoint."""
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from src.data import generate_batch
from src.receivers.neural import (CNN1D, CNN_BiLSTM, NeuralReceiver, SymbolMLP, build_features, build_model,
                                  load_checkpoint, num_feature_channels, save_checkpoint)
from src.utils import count_parameters, make_generator

ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT / "legacy" / "weights"


def test_param_counts_match_original():
    assert count_parameters(CNN1D()) == 73_316       # rapordaki Hibrit TCN
    assert count_parameters(CNN_BiLSTM()) == 78_244  # eski TCN-BiLSTM
    assert 1_000 <= count_parameters(SymbolMLP()) <= 5_000


@pytest.mark.parametrize("name,feat", [("cnn_bilstm", "y_h"), ("cnn1d", "zf"), ("symbol_mlp", "zf"),
                                       ("symbol_mlp", "zf+esnr"), ("cnn1d", "zf+h2+logno")])
def test_output_shapes(cfg, name, feat):
    b = generate_batch(cfg, 5, 10.0, generator=make_generator(0))
    x = build_features(b, feat)
    assert x.shape == (5, num_feature_channels(feat), cfg.system.num_symbols)
    model, _ = build_model(name, feat)
    model.eval()
    assert model(x).shape == (5, cfg.system.num_bits)


def test_symbol_mlp_is_per_symbol():
    """Bir sembolün girdisini değiştirmek yalnızca o sembolün 4 çıkışını etkilemeli."""
    torch.manual_seed(0)
    m = SymbolMLP().eval()
    x = torch.randn(1, 2, 64)
    x2 = x.clone()
    x2[0, :, 10] += 1.0
    d = (m(x) - m(x2)).abs().reshape(64, 4).sum(dim=1)
    assert d[10] > 0 and torch.all(d[torch.arange(64) != 10] == 0)


@pytest.mark.skipif(not (LEGACY / "hybrid_tcn_best.pth").exists(), reason="eski ağırlıklar yok")
def test_legacy_weights_load_into_new_classes():
    """Eski state_dict'ler yeni sınıflara birebir yüklenebiliyor -> mimari aynı (yalnızca doğrulama amaçlı)."""
    CNN1D().load_state_dict(torch.load(LEGACY / "hybrid_tcn_best.pth", map_location="cpu", weights_only=True))
    CNN_BiLSTM().load_state_dict(torch.load(LEGACY / "crnn_pa_dynamic_best.pth", map_location="cpu",
                                            weights_only=True))


def test_checkpoint_roundtrip(cfg, tmp_path):
    model, feat = build_model("symbol_mlp", "zf+esnr")
    p = tmp_path / "m.pth"
    save_checkpoint(p, model, "symbol_mlp", feat, cfg, best_val_loss=0.1)
    loaded, ckpt = load_checkpoint(p)
    assert ckpt["features"] == "zf+esnr"
    b = generate_batch(cfg, 3, 20.0, generator=make_generator(1))
    model.eval()
    x = build_features(b, feat)
    assert torch.allclose(model(x), loaded(x))
    rx = NeuralReceiver.from_checkpoint(p, cfg)
    bits_hat, llr = rx(b)
    assert bits_hat.shape == b.bits.shape and torch.equal(bits_hat, (llr > 0).float())


def test_train_script_smoke(tmp_path):
    """train.py uçtan uca çalışıyor mu (1 epoch × 2 adım, eğitim DEĞİL, yalnızca kod testi)."""
    out = tmp_path / "smoke.pth"
    cmd = [sys.executable, str(ROOT / "scripts" / "train.py"), "--model", "symbol_mlp", "--epochs", "1",
           "--steps-per-epoch", "2", "--batch-size", "16", "--val-packets", "32", "--device", "cpu",
           "--out", str(out), "--log-dir", str(tmp_path)]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
    assert r.returncode == 0, r.stderr
    _, ckpt = load_checkpoint(out)
    assert ckpt["model_name"] == "symbol_mlp" and len(ckpt["history"]) == 1
