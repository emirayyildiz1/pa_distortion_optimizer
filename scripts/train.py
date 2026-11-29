"""Nöral alıcı eğitimi (adil kurulum).

- SNR her pakette U[lo, hi] dB aralığından örneklenir (--snr-range).
- Epoch başına çok adım (--steps-per-epoch), Adam + cosine (veya ReduceLROnPlateau).
- SABİT seed'li SABİT validasyon seti; en iyi model val loss'a göre seçilir.
- Tüm veri CPU generator'ı ile üretilir, sonra cihaza taşınır -> CPU/GPU'da aynı veri akışı.

Örnekler (Colab):
    python scripts/train.py --model cnn1d
    python scripts/train.py --model symbol_mlp --features zf+esnr
    python scripts/train.py --model cnn_bilstm --epochs 60 --steps-per-epoch 200
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn

from src.config import PROJECT_ROOT, load_config
from src.data import generate_batch
from src.receivers.neural import MODELS, build_features, build_model, save_checkpoint
from src.utils import count_parameters, get_device, make_generator, set_seed


def parse_args():
    p = argparse.ArgumentParser(description="Nöral alıcı eğitimi")
    p.add_argument("--model", required=True, choices=list(MODELS))
    p.add_argument("--features", default=None,
                   help="Girdi özellikleri, örn. 'zf', 'zf+esnr', 'zf+h2+logno', 'y_h' (varsayılan: modele göre)")
    p.add_argument("--config", default=None)
    p.add_argument("--seed", type=int, default=None, help="Varsayılan: config seed")
    p.add_argument("--snr-range", type=float, nargs=2, default=None, metavar=("LO", "HI"))
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--steps-per-epoch", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--scheduler", choices=["cosine", "plateau", "none"], default=None)
    p.add_argument("--grad-clip", type=float, default=1.0, help="Gradyan norm kırpma (0 = kapalı)")
    p.add_argument("--val-packets", type=int, default=None)
    p.add_argument("--val-seed", type=int, default=None)
    p.add_argument("--patience", type=int, default=0, help="Erken durdurma sabrı (epoch, 0 = kapalı)")
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default=None, help="Checkpoint yolu (varsayılan checkpoints/<model>_<features>_s<seed>.pth)")
    p.add_argument("--log-dir", default=str(PROJECT_ROOT / "results" / "train_logs"))
    return p.parse_args()


@torch.no_grad()
def evaluate_val(model, val_x, val_bits, criterion, chunk=8192):
    model.eval()
    loss_sum, err, n = 0.0, 0, 0
    for i in range(0, val_x.shape[0], chunk):
        logits = model(val_x[i:i + chunk])
        b = val_bits[i:i + chunk]
        loss_sum += criterion(logits, b).item() * b.numel()
        err += int(((logits > 0).float() != b).sum().item())
        n += b.numel()
    return loss_sum / n, err / n


def main():
    args = parse_args()
    cfg = load_config(args.config)
    tc = cfg.train
    seed = args.seed if args.seed is not None else cfg.seed
    snr_range = tuple(args.snr_range) if args.snr_range else tuple(tc.ebno_range)
    epochs = args.epochs or tc.epochs
    steps = args.steps_per_epoch or tc.steps_per_epoch
    bs = args.batch_size or tc.batch_size
    lr = args.lr or tc.lr
    wd = args.weight_decay if args.weight_decay is not None else tc.weight_decay
    sched_name = args.scheduler or tc.scheduler
    val_packets = args.val_packets or tc.val_packets
    val_seed = args.val_seed if args.val_seed is not None else tc.val_seed

    set_seed(seed)
    device = get_device(args.device)
    model, features = build_model(args.model, args.features, cfg.system.num_bits_per_symbol)
    model.to(device)
    n_params = count_parameters(model)

    tag = f"{args.model}_{features.replace('+', '-')}_s{seed}"
    ckpt_path = Path(args.out) if args.out else PROJECT_ROOT / "checkpoints" / f"{tag}.pth"
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{tag}.csv"

    print(f"Cihaz: {device} | model: {args.model} ({n_params:,} param) | özellikler: {features}")
    print(f"SNR aralığı: U{list(snr_range)} dB | {epochs} epoch × {steps} adım × {bs} paket | lr={lr} | "
          f"scheduler={sched_name} | seed={seed}")

    # Sabit validasyon seti (CPU'da üretilir, cihaza taşınır)
    val = generate_batch(cfg, val_packets, snr_range, generator=make_generator(val_seed, "cpu")).to(device)
    val_x, val_bits = build_features(val, features), val.bits
    del val

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    if sched_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * steps)
    elif sched_name == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3)
    else:
        scheduler = None

    train_gen = make_generator(seed, "cpu")
    best_val, best_epoch, bad_epochs = math.inf, -1, 0
    history = []
    t0 = time.time()
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss", "val_ber", "lr", "elapsed_s"])
        writer.writeheader()
        for epoch in range(1, epochs + 1):
            model.train()
            running = 0.0
            for _ in range(steps):
                batch = generate_batch(cfg, bs, snr_range, generator=train_gen).to(device)
                x = build_features(batch, features)
                logits = model(x)
                loss = criterion(logits, batch.bits)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if args.grad_clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                if sched_name == "cosine":
                    scheduler.step()
                running += loss.item()

            train_loss = running / steps
            val_loss, val_ber = evaluate_val(model, val_x, val_bits, criterion)
            if sched_name == "plateau":
                scheduler.step(val_loss)
            cur_lr = optimizer.param_groups[0]["lr"]
            row = dict(epoch=epoch, train_loss=f"{train_loss:.6f}", val_loss=f"{val_loss:.6f}",
                       val_ber=f"{val_ber:.6f}", lr=f"{cur_lr:.3e}", elapsed_s=f"{time.time() - t0:.1f}")
            writer.writerow(row)
            f.flush()
            history.append({k: float(v) for k, v in row.items()})

            msg = ""
            if val_loss < best_val:
                best_val, best_epoch, bad_epochs = val_loss, epoch, 0
                save_checkpoint(ckpt_path, model, args.model, features, cfg,
                                best_val_loss=best_val, best_epoch=best_epoch, seed=seed,
                                train_args=vars(args), snr_range=list(snr_range), num_parameters=n_params)
                msg = "  --> en iyi model kaydedildi"
            else:
                bad_epochs += 1
            print(f"Epoch {epoch:03d}/{epochs} | train {train_loss:.5f} | val {val_loss:.5f} | "
                  f"val BER {val_ber:.5f} | lr {cur_lr:.2e} | {time.time() - t0:.0f}s{msg}", flush=True)
            if args.patience and bad_epochs >= args.patience:
                print(f"Erken durdurma: {args.patience} epoch boyunca iyileşme yok.")
                break

    # Geçmişi checkpoint'e ekle
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt["history"] = history
    torch.save(ckpt, ckpt_path)
    summary = dict(model=args.model, features=features, params=n_params, best_epoch=best_epoch,
                   best_val_loss=best_val, checkpoint=str(ckpt_path), log=str(log_path),
                   minutes=(time.time() - t0) / 60)
    print("\nEğitim tamamlandı:\n" + json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
