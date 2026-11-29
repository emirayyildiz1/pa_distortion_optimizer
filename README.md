# pa_distortion_optimizer

Vericideki güç yükselticisinin (PA) doğrusal olmayan bozulmasına uğramış 16-QAM sinyalinin alıcıda
çözülmesi: klasik alıcılar ile nöral alıcıların **adil** karşılaştırması.

> Bu branch (`refactor/fair-baselines`), ilk sürümdeki kodun yeniden yapılandırılmış hâlidir.
> İnceleme ve iş planı: [`docs/PA_PROJECT_REVIEW_FOR_CLAUDE_CODE.md`](docs/PA_PROJECT_REVIEW_FOR_CLAUDE_CODE.md).
> Adım adım ilerleme raporları: [`ilerlemeler/`](ilerlemeler/).

## Sistem modeli

```
bits (B, 256) -> Sionna Mapper 16-QAM (Gray, birim enerji) -> x (B, 64)
x_pa = c1*x + c3*|x|^2*x + c5*|x|^4*x        c1=1, c3=-0.05+0.05j, c5=-0.01+0.02j
y    = h * x_pa + n                           h ~ CN(0,1) paket başına (blok Rayleigh), n ~ CN(0, N0)
N0   = 1 / (Eb/N0 * 4)                        birim sembol enerjisine göre
```

### Varsayımlar (önemli)
- **Hafızasız PA, sembol hızında**: PA, pulse shaping/OFDM uygulanmış dalga formuna değil doğrudan
  sembollere uygulanıyor. Tek etkisi 16 noktayı sabit 16 başka noktaya taşımak (AM/AM + AM/PM).
  ISI, spektral yayılma ve hafıza etkisi yok.
- **Mükemmel CSI**: h alıcıda hatasız biliniyor.
- **PA katsayıları sabit ve biliniyor.**
- **PA çıkış gücü normalize edilmiyor** (ortalama 0.85 ≈ −0.70 dB): etkin SNR eksen değerinden ~0.7 dB düşük.
  `configs/default.yaml → pa.normalize_output_power` ile değiştirilebilir.
- Semboller bağımsız; komşu sembollerde tahmine yarayacak bilgi yok.

## Alıcılar

| Ad | Tür | Parametre | Açıklama |
|---|---|---|---|
| `no_pa_zf` | referans | 0 | Aynı bit/h/gürültü, PA yok, ZF + Sionna APP demapper |
| `zf_standard` | klasik | 0 | ZF + ideal 16-QAM ızgarası (eski "Klasik ZF") |
| `zf_pa_aware_ml` | klasik | 0 (16 sayılık tablo) | ZF + PA'dan geçirilmiş 16 noktaya en yakın komşu |
| `zf_pa_aware_app` | klasik | 0 | ZF + PA'lı 16 noktayla Sionna custom-constellation APP demapper (soft LLR) |
| `cnn_bilstm` | nöral | 78.244 | Eski "TCN-BiLSTM" ile birebir aynı mimari |
| `cnn1d` | nöral | 73.316 | Eski "Hibrit TCN" ile birebir aynı mimari (dilation/residual yok → düz 1D CNN) |
| `symbol_mlp` | nöral | 4.612 | Sembol başına MLP (Conv1d kernel_size=1) |

## Eğitim nasıl ve hangi sırayla yapılır?

Adım adım talimat, sıranın gerekçesi, tahmini süreler ve eğitim sırasında bakılacak referans değerler:
**[`docs/EGITIM_REHBERI.md`](docs/EGITIM_REHBERI.md)**. Kısaca (Colab, GPU):

1. `pytest` → 2. 1 epoch'luk duman testi → 3. `symbol_mlp` → `cnn1d` → `cnn_bilstm` →
4. (önerilir) `--features zf+esnr` varyantları → 5. (opsiyonel) seed 1, 2 →
6. `evaluate.py --checkpoints "checkpoints/*.pth"` → 7. `benchmark_latency.py` → 8. sonuçları zip'leyip indir.

## Kurulum

```bash
python -m venv .venv
.venv/Scripts/activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt  # Colab: pip install -r requirements-colab.txt
python -m pytest -q tests
```

## Kullanım

```bash
# Eğitim (GPU önerilir). Sıra ve ayrıntılar: docs/EGITIM_REHBERI.md, Colab defteri: notebooks/colab_train.ipynb
python scripts/train.py --model cnn1d
python scripts/train.py --model symbol_mlp --features zf+esnr
python scripts/train.py --model cnn_bilstm --epochs 60 --steps-per-epoch 200 --seed 42

# Değerlendirme: tüm alıcılar AYNI test setinde, CSV + PNG -> results/
python scripts/evaluate.py                                    # yalnızca klasik alıcılar
python scripts/evaluate.py --checkpoints "checkpoints/*.pth" --tag neural

# Kabul kriteri kontrolü (klasik alıcılar)
python scripts/check_acceptance.py results/ber_eval.csv

# Latency / throughput (warmup + tekrar, batch=1 ve batch=5000, mean ± std)
python scripts/benchmark_latency.py
```

Tüm scriptler `--seed` ve `--config` alır; varsayılanlar `configs/default.yaml` içindedir.

## Klasör yapısı

```
configs/      deney yapılandırması (YAML)
src/          tek kaynak: config, modulation, pa_models, channel, data, metrics, utils, plotting, receivers/
scripts/      train.py, evaluate.py, benchmark_latency.py, check_acceptance.py
tests/        pytest testleri
notebooks/    Colab eğitim defteri
results/      (git dışı) CSV + PNG
checkpoints/  (git dışı) .pth
legacy/       eski scriptler (yalnızca referans)
report/       rapor.tex + figures/
ilerlemeler/  adım adım ilerleme raporları
docs/         inceleme belgesi
```

## Sonuçlar

Sonuç tabloları için bkz. [`ilerlemeler/`](ilerlemeler/) (klasik alıcılar: `03_klasik_alicilar.md`).
Nöral sonuçlar Colab eğitimi tamamlandıktan sonra eklenecek.
