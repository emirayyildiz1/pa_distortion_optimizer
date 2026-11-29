"""Tüm alıcıları AYNI test seti üzerinde karşılaştırır; sonuçları CSV'ye, grafiği CSV'den PNG'ye yazar.

Örnekler:
    python scripts/evaluate.py                                   # yalnızca klasik alıcılar
    python scripts/evaluate.py --checkpoints checkpoints/*.pth   # + nöral modeller
    python scripts/evaluate.py --num-symbols 8000000 --tag big
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import csv
import glob
import math
import time
from pathlib import Path

import torch

from src.config import PROJECT_ROOT, load_config
from src.data import iterate_test_chunks
from src.metrics import ErrorCounter
from src.plotting import plot_ber_from_csv
from src.receivers.classical import CLASSICAL_NAMES, build_classical_receivers
from src.utils import get_device, set_seed

CSV_FIELDS = ["ebno_db", "receiver", "num_parameters", "bit_errors", "bits", "ber", "ber_se", "block_errors", "blocks", "bler"]


def parse_args():
    p = argparse.ArgumentParser(description="BER/BLER karşılaştırması (aynı test seti)")
    p.add_argument("--config", default=None, help="YAML yolu (varsayılan configs/default.yaml)")
    p.add_argument("--seed", type=int, default=None, help="Test seti seed'i (varsayılan: eval.test_seed)")
    p.add_argument("--ebno", type=float, nargs="+", default=None, help="Eb/N0 noktaları [dB]")
    p.add_argument("--num-symbols", type=int, default=None, help="SNR başına sembol sayısı")
    p.add_argument("--chunk-packets", type=int, default=None)
    p.add_argument("--receivers", nargs="+", default=CLASSICAL_NAMES, help=f"Klasik alıcılar: {CLASSICAL_NAMES}")
    p.add_argument("--checkpoints", nargs="*", default=[], help="Nöral model checkpoint'leri (glob desteklenir)")
    p.add_argument("--device", default="auto")
    p.add_argument("--out-dir", default=str(PROJECT_ROOT / "results"))
    p.add_argument("--tag", default="eval", help="Çıktı dosya adı etiketi")
    p.add_argument("--no-plot", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    device = get_device(args.device)
    test_seed = args.seed if args.seed is not None else cfg.eval.test_seed
    set_seed(test_seed)
    ebnos = args.ebno if args.ebno is not None else cfg.eval.ebno_db
    num_symbols = args.num_symbols or cfg.eval.num_symbols_per_snr
    chunk = args.chunk_packets or cfg.eval.chunk_packets
    num_packets = math.ceil(num_symbols / cfg.system.num_symbols)

    receivers = build_classical_receivers(cfg, args.receivers, device=device)
    ckpts = sorted({p for pattern in args.checkpoints for p in glob.glob(pattern)})
    if args.checkpoints and not ckpts:
        raise FileNotFoundError(f"Checkpoint bulunamadı: {args.checkpoints}")
    if ckpts:
        from src.receivers.neural import NeuralReceiver

        names = set()
        for path in ckpts:
            r = NeuralReceiver.from_checkpoint(path, cfg, device=device)
            if r.name in names:  # aynı model türünden birden fazla checkpoint
                r.name = f"{r.name}@{Path(path).stem}"
            names.add(r.name)
            receivers.append(r)

    print(f"Cihaz: {device} | test seed: {test_seed} | SNR başına {num_packets} paket "
          f"({num_packets * cfg.system.num_symbols:,} sembol)")
    print("Alıcılar: " + ", ".join(f"{r.name} ({r.num_parameters:,} param)" for r in receivers))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"ber_{args.tag}.csv"
    rows = []
    t_start = time.time()
    with torch.no_grad():
        for ebno in ebnos:
            counters = {r.name: ErrorCounter() for r in receivers}
            for batch in iterate_test_chunks(cfg, ebno, num_packets, chunk, test_seed, device=device):
                for r in receivers:
                    bits_hat, _ = r(batch)
                    counters[r.name].update(bits_hat, batch.bits)
            line = f"Eb/N0 = {ebno:5.1f} dB | " + " | ".join(f"{n}: {c.ber:.5f}" for n, c in counters.items())
            print(line, flush=True)
            for r in receivers:
                c = counters[r.name]
                rows.append(dict(ebno_db=ebno, receiver=r.name, num_parameters=r.num_parameters,
                                 bit_errors=c.bit_err, bits=c.bits, ber=f"{c.ber:.8g}", ber_se=f"{c.ber_std_error:.4g}",
                                 block_errors=c.blk_err, blocks=c.blocks, bler=f"{c.bler:.8g}"))

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"\nCSV yazıldı: {csv_path}  (süre {time.time() - t_start:.1f} s)")

    if not args.no_plot:
        png = plot_ber_from_csv(csv_path, out_dir / f"ber_{args.tag}.png")
        print(f"Grafik yazıldı: {png}")


if __name__ == "__main__":
    main()
