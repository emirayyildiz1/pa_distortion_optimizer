"""Grafikler — her zaman CSV'den çizilir (sonuçlar önce CSV'ye yazılır)."""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Alıcı adı -> (etiket, stil). Bilinmeyen adlar varsayılan stille çizilir.
RECEIVER_STYLES = {
    "no_pa_zf":         ("PA yok (ZF, referans)",            dict(color="black", ls=":", marker="")),
    "no_pa_ml":         ("PA yok (ZF, sembol ML)",            dict(color="dimgray", ls=":", marker="")),
    "zf_standard":      ("ZF + ideal 16-QAM (klasik)",        dict(color="gray", ls="-", marker="o")),
    "zf_pa_aware_ml":   ("ZF + PA'lı 16 nokta (ML, sert)",    dict(color="tab:green", ls="-", marker="D")),
    "zf_pa_aware_app":  ("ZF + PA'lı 16 nokta (APP)",         dict(color="tab:olive", ls="--", marker="d")),
    "cnn_bilstm":       ("CNN-BiLSTM (eski TCN-BiLSTM)",      dict(color="tab:orange", ls="--", marker="^")),
    "cnn1d":            ("1D CNN (eski Hibrit TCN)",          dict(color="tab:blue", ls="-", marker="s")),
    "symbol_mlp":       ("Sembol başına MLP",                 dict(color="tab:red", ls="-.", marker="x")),
}


def read_results_csv(path: str | Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _style_for(name: str):
    for key, (label, style) in RECEIVER_STYLES.items():
        if name == key or name.startswith(key + "_") or name.startswith(key + "@"):
            suffix = name[len(key):]
            return label + (f" {suffix}" if suffix else ""), style
    return name, dict(marker=".")


def plot_ber_from_csv(csv_path: str | Path, png_path: str | Path, metric: str = "ber", title: str | None = None) -> Path:
    rows = read_results_csv(csv_path)
    series: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for r in rows:
        series[r["receiver"]].append((float(r["ebno_db"]), float(r[metric])))

    fig, ax = plt.subplots(figsize=(8, 6))
    for name, pts in series.items():
        pts.sort()
        x = [p[0] for p in pts]
        y = [max(p[1], 1e-7) for p in pts]
        label, style = _style_for(name)
        ax.semilogy(x, y, label=label, linewidth=1.8, markersize=5, **style)

    ax.set_xlabel(r"$E_b/N_0$ [dB]")
    ax.set_ylabel("BER" if metric == "ber" else metric.upper())
    ax.grid(True, which="both", ls="--", alpha=0.5)
    ax.legend(fontsize=9)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    png_path = Path(png_path)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    return png_path
