"""Nöral alıcılar ve girdi özellikleri.

Modeller (hepsi sembol başına 4 bit için LOGIT döndürür, şekil (B, N*k)):
  * CNN_BiLSTM : eski "TCN-BiLSTM" ile birebir aynı katmanlar (Conv1d×2 k=5 → BiLSTM → Linear).
  * CNN1D      : eski "Hibrit TCN" ile birebir aynı katmanlar (Conv1d×3 k=7 → Linear), 73.316 parametre.
                 Dilation/causal padding/residual içermediği için "TCN" değil, düz 1D CNN'dir.
  * SymbolMLP  : sembol başına MLP (Conv1d kernel_size=1), ~4.6K parametre. Semboller bağımsız ve PA
                 hafızasız olduğundan komşu sembol bilgisi gereksizdir; bu model o hipotezi test eder.

Eski kodda son katman Sigmoid'di. Burada Sigmoid modelden çıkarılıp kayıp olarak BCEWithLogitsLoss
kullanılıyor: matematiksel olarak aynı model, sayısal olarak daha kararlı. Ayrıca logit, Sionna'nın LLR
tanımıyla (ln P(b=1)/P(b=0)) aynı olduğundan çıktı doğrudan LLR olarak kullanılabilir.
Katman adları (tcn, bilstm, fc) eski state_dict anahtarlarıyla uyumludur.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import torch
import torch.nn as nn

from ..config import Config
from ..data import Batch
from .classical import Receiver, effective_noise, zf_equalize

# ---------------------------------------------------------------------------
# Girdi özellikleri
# ---------------------------------------------------------------------------
# Biçim: "<taban>[+ek1][+ek2]..."
#   taban: "zf"  -> [x_hat.re, x_hat.im]           (x_hat = y/h)
#          "y_h" -> [y.re, y.im, h.re, h.im]       (eski TCN-BiLSTM girdisi)
#   ekler: "h2"    -> |h|^2
#          "logno" -> log10(no)
#          "esnr"  -> 10*log10(|h|^2/no) / 10   (ZF sonrası etkin SNR, dB/10)
BASES = {"zf": 2, "y_h": 4}
EXTRAS = {"h2": 1, "logno": 1, "esnr": 1}


def parse_features(spec: str) -> tuple[str, list[str]]:
    parts = spec.split("+")
    base, extras = parts[0], parts[1:]
    if base not in BASES:
        raise ValueError(f"Bilinmeyen taban özellik '{base}'. Seçenekler: {list(BASES)}")
    for e in extras:
        if e not in EXTRAS:
            raise ValueError(f"Bilinmeyen ek özellik '{e}'. Seçenekler: {list(EXTRAS)}")
    return base, extras


def num_feature_channels(spec: str) -> int:
    base, extras = parse_features(spec)
    return BASES[base] + sum(EXTRAS[e] for e in extras)


def build_features(batch: Batch, spec: str) -> torch.Tensor:
    """Batch'ten (B, C, N) gerçel girdi tensörü üretir."""
    base, extras = parse_features(spec)
    y, h, no = batch.y, batch.h, batch.no
    n = y.shape[-1]
    if base == "zf":
        x_hat = zf_equalize(y, h)
        chans = [x_hat.real, x_hat.imag]
    else:  # y_h
        he = h.expand(-1, n)
        chans = [y.real, y.imag, he.real, he.imag]
    for e in extras:
        if e == "h2":
            v = h.real**2 + h.imag**2
        elif e == "logno":
            v = torch.log10(no)
        else:  # esnr
            v = 10.0 * torch.log10(1.0 / effective_noise(no, h)) / 10.0
        chans.append(v.expand(-1, n))
    return torch.stack(chans, dim=1).to(torch.float32)


# ---------------------------------------------------------------------------
# Modeller
# ---------------------------------------------------------------------------
class CNN_BiLSTM(nn.Module):
    """Eski TCN-BiLSTM: Conv1d(4→32,k5)-BN-ReLU → Conv1d(32→64,k5)-BN-ReLU → BiLSTM(64) → Linear(128→4)."""

    def __init__(self, in_channels: int = 4, bits_per_symbol: int = 4):
        super().__init__()
        self.tcn = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=5, padding=2), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
        )
        self.bilstm = nn.LSTM(input_size=64, hidden_size=64, num_layers=1, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(128, bits_per_symbol)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.tcn(x).permute(0, 2, 1)       # (B, N, 64)
        z, _ = self.bilstm(z)                  # (B, N, 128)
        return self.fc(z).reshape(x.shape[0], -1)  # (B, N*k) logit


class CNN1D(nn.Module):
    """Eski Hibrit TCN: Conv1d(2→32→64→128, k7)-BN-ReLU ×3 → Linear(128→4)."""

    def __init__(self, in_channels: int = 2, bits_per_symbol: int = 4):
        super().__init__()
        self.tcn = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, padding=3), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=7, padding=3), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=7, padding=3), nn.BatchNorm1d(128), nn.ReLU(),
        )
        self.fc = nn.Linear(128, bits_per_symbol)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.tcn(x).permute(0, 2, 1)
        return self.fc(z).reshape(x.shape[0], -1)


class SymbolMLP(nn.Module):
    """Sembol başına MLP: Conv1d(kernel_size=1) katmanları, semboller arası bilgi paylaşımı YOK."""

    def __init__(self, in_channels: int = 2, bits_per_symbol: int = 4, hidden: int = 64, num_hidden_layers: int = 2):
        super().__init__()
        layers: list[nn.Module] = []
        c = in_channels
        for _ in range(num_hidden_layers):
            layers += [nn.Conv1d(c, hidden, kernel_size=1), nn.ReLU()]
            c = hidden
        self.body = nn.Sequential(*layers)
        self.fc = nn.Conv1d(c, bits_per_symbol, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.fc(self.body(x))              # (B, k, N)
        return z.permute(0, 2, 1).reshape(x.shape[0], -1)


# ad -> (sınıf, varsayılan özellik)
MODELS: dict[str, tuple[type[nn.Module], str]] = {
    "cnn_bilstm": (CNN_BiLSTM, "y_h"),
    "cnn1d": (CNN1D, "zf"),
    "symbol_mlp": (SymbolMLP, "zf"),
}


def build_model(name: str, features: str | None = None, bits_per_symbol: int = 4, **kwargs) -> tuple[nn.Module, str]:
    if name not in MODELS:
        raise ValueError(f"Bilinmeyen model '{name}'. Seçenekler: {list(MODELS)}")
    cls, default_feat = MODELS[name]
    features = features or default_feat
    model = cls(in_channels=num_feature_channels(features), bits_per_symbol=bits_per_symbol, **kwargs)
    return model, features


# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------
def save_checkpoint(path: str | Path, model: nn.Module, model_name: str, features: str, cfg: Config,
                    model_kwargs: dict | None = None, **extra) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format_version": 1,
        "model_name": model_name,
        "features": features,
        "model_kwargs": model_kwargs or {},
        "state_dict": model.state_dict(),
        "config": cfg.to_dict(),
        **extra,
    }, path)


def load_checkpoint(path: str | Path, device="cpu") -> tuple[nn.Module, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    bps = ckpt["config"]["system"]["num_bits_per_symbol"]
    model, _ = build_model(ckpt["model_name"], ckpt["features"], bits_per_symbol=bps, **ckpt.get("model_kwargs", {}))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt


class NeuralReceiver(Receiver):
    def __init__(self, model: nn.Module, features: str, name: str, chunk_packets: int = 8192):
        self.model = model.eval()
        self.features = features
        self.name = name
        self.chunk = chunk_packets
        self.num_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)

    @torch.no_grad()
    def logits(self, batch: Batch) -> torch.Tensor:
        x = build_features(batch, self.features)
        outs = [self.model(x[i:i + self.chunk]) for i in range(0, x.shape[0], self.chunk)]
        return torch.cat(outs, dim=0)

    def __call__(self, batch: Batch):
        llr = self.logits(batch)
        return (llr > 0).float(), llr

    @classmethod
    def from_checkpoint(cls, path: str | Path, cfg: Config | None = None, device="cpu") -> "NeuralReceiver":
        model, ckpt = load_checkpoint(path, device)
        if cfg is not None:
            trained = ckpt["config"]
            now = cfg.to_dict()
            for section in ("system", "pa", "channel"):
                if trained.get(section) != now.get(section):
                    warnings.warn(f"{Path(path).name}: '{section}' yapılandırması değerlendirme ayarından farklı "
                                  f"(eğitim: {trained.get(section)}, şimdi: {now.get(section)}).")
        return cls(model, ckpt["features"], ckpt["model_name"])
