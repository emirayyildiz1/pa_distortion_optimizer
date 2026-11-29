"""YAML yapılandırmasını okuyup dataclass'lara dönüştürür."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


@dataclass
class SystemConfig:
    num_bits_per_symbol: int = 4
    num_symbols: int = 64
    coderate: float = 1.0

    @property
    def num_bits(self) -> int:
        return self.num_symbols * self.num_bits_per_symbol


@dataclass
class PAConfig:
    model: str = "memoryless_poly"
    coeffs: dict[str, list[float]] = field(
        default_factory=lambda: {"c1": [1.0, 0.0], "c3": [-0.05, 0.05], "c5": [-0.01, 0.02]}
    )
    normalize_output_power: bool = False

    def complex_coeffs(self) -> dict[str, complex]:
        """[gerçel, sanal] listelerini Python complex sayılarına çevirir."""
        return {k: complex(v[0], v[1]) for k, v in self.coeffs.items()}


@dataclass
class ChannelConfig:
    type: str = "rayleigh_block"
    perfect_csi: bool = True


@dataclass
class EvalConfig:
    ebno_db: list[float] = field(default_factory=lambda: [0, 5, 10, 15, 20, 25, 30])
    num_symbols_per_snr: int = 2_000_000
    chunk_packets: int = 8192
    test_seed: int = 20251


@dataclass
class TrainConfig:
    ebno_range: list[float] = field(default_factory=lambda: [0.0, 30.0])
    batch_size: int = 1024
    epochs: int = 60
    steps_per_epoch: int = 200
    lr: float = 1e-3
    weight_decay: float = 0.0
    scheduler: str = "cosine"
    val_packets: int = 20000
    val_seed: int = 777


@dataclass
class LatencyConfig:
    warmup: int = 20
    repeats: int = 200
    batch_sizes: list[int] = field(default_factory=lambda: [1, 5000])


@dataclass
class Config:
    seed: int = 42
    system: SystemConfig = field(default_factory=SystemConfig)
    pa: PAConfig = field(default_factory=PAConfig)
    channel: ChannelConfig = field(default_factory=ChannelConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    latency: LatencyConfig = field(default_factory=LatencyConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def replace(self, **sections: Any) -> "Config":
        """Bölüm bazında güncellenmiş bir kopya döndürür, örn. cfg.replace(pa={'normalize_output_power': True})."""
        new = copy.deepcopy(self)
        for name, updates in sections.items():
            if not isinstance(updates, dict):
                setattr(new, name, updates)
                continue
            section = getattr(new, name)
            for k, v in updates.items():
                if not hasattr(section, k):
                    raise KeyError(f"Bilinmeyen yapılandırma alanı: {name}.{k}")
                setattr(section, k, v)
        return new


_SECTIONS = {
    "system": SystemConfig,
    "pa": PAConfig,
    "channel": ChannelConfig,
    "eval": EvalConfig,
    "train": TrainConfig,
    "latency": LatencyConfig,
}


def _build_section(cls, data: dict[str, Any] | None):
    data = data or {}
    known = set(cls.__dataclass_fields__)
    unknown = set(data) - known
    if unknown:
        raise KeyError(f"{cls.__name__} içinde bilinmeyen alan(lar): {sorted(unknown)}")
    return cls(**data)


def config_from_dict(data: dict[str, Any]) -> Config:
    unknown = set(data) - set(_SECTIONS) - {"seed"}
    if unknown:
        raise KeyError(f"Yapılandırmada bilinmeyen bölüm(ler): {sorted(unknown)}")
    kwargs: dict[str, Any] = {name: _build_section(cls, data.get(name)) for name, cls in _SECTIONS.items()}
    if "seed" in data:
        kwargs["seed"] = int(data["seed"])
    return Config(**kwargs)


def load_config(path: str | Path | None = None) -> Config:
    """YAML dosyasını okur; yol verilmezse configs/default.yaml kullanılır."""
    path = Path(path) if path is not None else DEFAULT_CONFIG
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return config_from_dict(data)
