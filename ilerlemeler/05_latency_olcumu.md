# İlerleme 05 — Doğru Latency Ölçümü (Adım 5)

**Tarih:** 2026-11-29 · **Branch:** `refactor/fair-baselines`
**Durum:** Script hazır. CPU sonuçları alındı. **GPU sonuçları Colab'dan gelecek**
(bkz. [`docs/EGITIM_REHBERI.md`](../docs/EGITIM_REHBERI.md) adım 7).

## Ne değişti

| Dosya | İçerik |
|---|---|
| `scripts/benchmark_latency.py` | warmup + N tekrar, batch=1 ve batch=5000 ayrı ayrı, mean ± std / medyan / min / max, CSV + PNG |
| `src/utils.py` (`time_fn`) | CUDA'da `torch.cuda.synchronize()` + CUDA event'leri, CPU'da `perf_counter` |

## Yöntem (belge Bölüm 4.6'daki hataların düzeltilmesi)

| Eski ölçüm | Yeni ölçüm |
|---|---|
| Tek ölçüm, tekrar/ortalama/std yok | 20 warmup + 200 tekrar; mean ± std, medyan, min, max |
| Yalnızca 5000 paketlik batch ("latency" diye raporlanmış) | **batch=1 → gecikme**, **batch=5000 → verim (throughput)**, ayrı ayrı |
| Yalnızca GPU | CPU ve GPU ayrı ayrı |
| Model ileri geçişi | Uçtan uca alıcı: (y, h, N0) → bit kararı (özellik üretimi + ileri geçiş + eşik; klasikte ZF + demapping) |

Zamanlama ağırlıklardan bağımsız olduğu için CPU ölçümünde rastgele başlatılmış modeller kullanıldı
(CSV'de `weights=random`). Colab'da eğitilmiş checkpoint'lerle ölçülecek.

## CPU sonuçları

Donanım: Intel Core i7-12700H, PyTorch 2.15 (CPU), 14 thread.
CSV: `results/latency_cpu.csv` (kopyası [`ekler/latency_cpu.csv`](ekler/latency_cpu.csv)),
grafik: [`ekler/latency_cpu.png`](ekler/latency_cpu.png).

| Alıcı | Param | batch=1 gecikme [ms] | batch=5000 [ms] | µs / paket (5000) |
|---|---|---|---|---|
| ZF + PA'lı 16 nokta (ML) | 0 | **0.087 ± 0.033** | **14.1 ± 1.9** | **2.8** |
| Sembol başına MLP | 4.612 | 0.297 ± 0.054 | 70.1 ± 10.3 | 14.0 |
| 1D CNN (eski Hibrit TCN) | 73.316 | 0.564 ± 0.095 | 273.0 ± 11.4 | 54.6 |
| ZF + PA'lı 16 nokta (APP, Sionna) | 0 | 0.600 ± 0.252 | 201.0 ± 33.5 | 40.2 |
| ZF + ideal 16-QAM (APP, Sionna) | 0 | 0.662 ± 0.246 | 142.9 ± 3.6 | 28.6 |
| CNN-BiLSTM (eski TCN-BiLSTM) | 78.244 | 1.481 ± 0.426 | 561.6 ± 67.6 | 112.3 |

## Gözlemler

- **En hızlı alıcı PA'lı 16 noktalık lookup.** CPU'da 1D CNN'den batch=1'de ~6.5 kat, batch=5000'de
  ~19 kat hızlı, BER'i de aynı seviyede (Adım 3). Eski raporun "hız optimizasyonu" anlatısı bu
  baseline'a karşı geçerli değil.
- LSTM'in kaldırılması (CNN-BiLSTM → 1D CNN) CPU'da gecikmeyi batch=1'de %62, batch=5000'de %51
  azaltıyor. Eski rapordaki GPU sayıları (35.7 → 20.0 ms) ise %44 azalma demek, "yarı yarıya" değil.
  Eski metindeki "~55 ms ekstra gecikme" ifadesi de yanlış; kendi sayılarına göre doğru fark
  20.0 − 7.8 = 12.2 ms.
- Sionna APP demapper (log-sum-exp ile soft LLR) sert ML lookup'tan ~10–14 kat yavaş. Yalnızca BER
  gerekiyorsa sert karar yeterli. LLR gerektiğinde (Adım 6, LDPC) APP kullanılmalı.
- batch=1'de std değerleri görece büyük (ms altı ölçümlerde işletim sistemi gürültüsü), medyan da raporlandı.

## Testler
`pytest tests` → 34 passed (bu adımda yeni test yok; `time_fn` benchmark çalıştırılarak doğrulandı).

## Beklenenden sapma
- GPU ölçümü yerelde yapılamadı (GPU yok). Colab'daki `benchmark_latency.py` çıktısı geldiğinde bu
  rapora GPU tablosu eklenecek.
