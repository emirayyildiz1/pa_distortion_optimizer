"""Seed, cihaz seçimi ve tekrarlı zaman ölçümü yardımcıları."""
from __future__ import annotations

import os
import random
import statistics
import time
from typing import Callable

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Python, NumPy ve PyTorch RNG'lerini sabitler."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device(name: str | None = None) -> torch.device:
    """'auto'/None -> varsa CUDA, yoksa CPU."""
    if name in (None, "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def make_generator(seed: int, device: torch.device | str = "cpu") -> torch.Generator:
    """Belirli bir cihazda seed'lenmiş torch.Generator."""
    g = torch.Generator(device=torch.device(device))
    g.manual_seed(int(seed))
    return g


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def time_fn(fn: Callable[[], object], device: torch.device, warmup: int = 10, repeats: int = 100) -> dict[str, float]:
    """fn'i warmup kez ısındırıp repeats kez ölçer; milisaniye cinsinden istatistik döndürür.

    CUDA'da CUDA event'leri ve synchronize kullanılır, CPU'da perf_counter.
    """
    use_cuda = device.type == "cuda"
    for _ in range(warmup):
        fn()
    if use_cuda:
        torch.cuda.synchronize(device)

    times_ms: list[float] = []
    for _ in range(repeats):
        if use_cuda:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize(device)
            times_ms.append(start.elapsed_time(end))
        else:
            t0 = time.perf_counter()
            fn()
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "mean_ms": statistics.fmean(times_ms),
        "std_ms": statistics.stdev(times_ms) if len(times_ms) > 1 else 0.0,
        "median_ms": statistics.median(times_ms),
        "min_ms": min(times_ms),
        "max_ms": max(times_ms),
        "repeats": float(repeats),
    }
