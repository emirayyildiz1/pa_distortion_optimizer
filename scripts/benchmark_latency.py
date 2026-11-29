"""Alıcı gecikme (latency) ve verim (throughput) ölçümü.

- warmup (>=10) + N tekrar (>=100); mean ± std, medyan, min, max.
- CUDA'da torch.cuda.synchronize() + CUDA event'leri; CPU'da perf_counter.
- batch=1 -> gerçek gecikme; batch=5000 -> verim. Ayrı ayrı raporlanır.
- Ölçülen iş: (y, h, no) alındıktan sonra bit kararına kadar UÇTAN UCA alıcı işlemi
  (nöral modellerde özellik üretimi + ileri geçiş + eşikleme; klasikte ZF + demapping).
- Zamanlama ağırlıklardan bağımsızdır; checkpoint verilmezse rastgele başlatılmış modeller kullanılır.

Örnek:
    python scripts/benchmark_latency.py                       # CPU (+ varsa CUDA)
    python scripts/benchmark_latency.py --devices cpu --repeats 100
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import csv
import glob
import platform
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from src.config import PROJECT_ROOT, load_config  # noqa: E402
from src.data import generate_batch  # noqa: E402
from src.receivers.classical import build_classical_receivers  # noqa: E402
from src.receivers.neural import MODELS, NeuralReceiver, build_model  # noqa: E402
from src.utils import make_generator, set_seed, time_fn  # noqa: E402

FIELDS = ["device", "device_name", "threads", "batch", "receiver", "num_parameters", "weights", "mean_ms", "std_ms",
          "median_ms", "min_ms", "max_ms", "repeats", "us_per_packet", "packets_per_s"]


def parse_args():
    p = argparse.ArgumentParser(description="Latency / throughput ölçümü")
    p.add_argument("--config", default=None)
    p.add_argument("--devices", nargs="+", default=None, help="Varsayılan: cpu (+ cuda varsa)")
    p.add_argument("--batch-sizes", type=int, nargs="+", default=None)
    p.add_argument("--warmup", type=int, default=None)
    p.add_argument("--repeats", type=int, default=None)
    p.add_argument("--threads", type=int, default=None, help="CPU iş parçacığı sayısı (torch.set_num_threads)")
    p.add_argument("--classical", nargs="*", default=["zf_standard", "zf_pa_aware_ml", "zf_pa_aware_app"])
    p.add_argument("--models", nargs="*", default=list(MODELS), help="Rastgele ağırlıklı modeller")
    p.add_argument("--checkpoints", nargs="*", default=[], help="Verilirse --models yerine bunlar kullanılır")
    p.add_argument("--out-dir", default=str(PROJECT_ROOT / "results"))
    p.add_argument("--tag", default="latency")
    return p.parse_args()


def build_receivers(cfg, args, device):
    rx = [(r, "-") for r in build_classical_receivers(cfg, args.classical, device=device)]
    ckpts = sorted({p for pat in args.checkpoints for p in glob.glob(pat)})
    if ckpts:
        for p in ckpts:
            rx.append((NeuralReceiver.from_checkpoint(p, cfg, device=device), "trained"))
    else:
        for name in args.models:
            model, feat = build_model(name, None, cfg.system.num_bits_per_symbol)
            rx.append((NeuralReceiver(model.to(device), feat, name), "random"))
    return rx


def main():
    args = parse_args()
    cfg = load_config(args.config)
    lc = cfg.latency
    warmup = args.warmup if args.warmup is not None else lc.warmup
    repeats = args.repeats if args.repeats is not None else lc.repeats
    batch_sizes = args.batch_sizes or lc.batch_sizes
    devices = args.devices or (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    if args.threads:
        torch.set_num_threads(args.threads)
    set_seed(cfg.seed)

    rows = []
    for dev_name in devices:
        device = torch.device(dev_name)
        if device.type == "cuda" and not torch.cuda.is_available():
            print("CUDA yok, atlanıyor.")
            continue
        dname = torch.cuda.get_device_name(device) if device.type == "cuda" else (platform.processor() or "CPU")
        receivers = build_receivers(cfg, args, device)
        for bs in batch_sizes:
            batch = generate_batch(cfg, bs, 20.0, generator=make_generator(0, "cpu"), with_nopa=False).to(device)
            for rx, weights in receivers:
                with torch.no_grad():
                    stats = time_fn(lambda: rx(batch), device, warmup=warmup, repeats=repeats)
                row = dict(device=device.type, device_name=dname, threads=torch.get_num_threads(), batch=bs,
                           receiver=rx.name, num_parameters=rx.num_parameters, weights=weights,
                           mean_ms=f"{stats['mean_ms']:.4f}", std_ms=f"{stats['std_ms']:.4f}",
                           median_ms=f"{stats['median_ms']:.4f}", min_ms=f"{stats['min_ms']:.4f}",
                           max_ms=f"{stats['max_ms']:.4f}", repeats=repeats,
                           us_per_packet=f"{stats['mean_ms'] * 1000 / bs:.3f}",
                           packets_per_s=f"{bs / (stats['mean_ms'] / 1000):.1f}")
                rows.append(row)
                print(f"[{device.type} | batch={bs:>5}] {rx.name:<16} {stats['mean_ms']:9.3f} ± "
                      f"{stats['std_ms']:.3f} ms  (medyan {stats['median_ms']:.3f})", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{args.tag}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"\nCSV yazıldı: {csv_path}")
    png = plot_latency_from_csv(csv_path, out_dir / f"{args.tag}.png")
    print(f"Grafik yazıldı: {png}")


def plot_latency_from_csv(csv_path, png_path):
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    groups = sorted({(r["device"], int(r["batch"])) for r in rows})
    fig, axes = plt.subplots(1, len(groups), figsize=(5 * len(groups), 4.5), squeeze=False)
    for ax, (dev, bs) in zip(axes[0], groups):
        sub = [r for r in rows if r["device"] == dev and int(r["batch"]) == bs]
        names = [r["receiver"] for r in sub]
        means = [float(r["mean_ms"]) for r in sub]
        stds = [float(r["std_ms"]) for r in sub]
        ax.bar(range(len(sub)), means, yerr=stds, capsize=4, color="tab:blue", alpha=0.8)
        ax.set_xticks(range(len(sub)))
        ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("süre [ms] (ortalama ± std)")
        ax.set_title(f"{dev.upper()} — batch={bs}" + (" (gecikme)" if bs == 1 else " (verim)"))
        ax.grid(axis="y", ls="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    return png_path


if __name__ == "__main__":
    main()
