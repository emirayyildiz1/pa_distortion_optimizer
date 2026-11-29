# İlerleme 01 — Hazırlık (Adım 0) ve Repo Temizliği (Adım 1)

**Tarih:** 2026-11-29 · **Branch:** `refactor/fair-baselines`

## Adım 0 — Hazırlık

- **Eğitim kodu sorusu:** Kullanıcı, `crnn_pa_dynamic_best.pth` ve `hybrid_tcn_best.pth` dosyalarını
  üreten eğitim scriptlerinin elinde olmadığını belirtti. Bu yüzden eski `.pth` dosyaları **yeni
  sonuçlarda kullanılmayacak**. Yeni `scripts/train.py` sıfırdan yazılacak, eğitim kullanıcı tarafından
  Colab'da yapılacak.
- Repo GitHub'dan klonlanıp proje klasörüne yerleştirildi, `refactor/fair-baselines` branch'i açıldı.
- Proje için ayrı bir sanal ortam (`.venv`, Python 3.11.9) kuruldu. Bilgisayarda kullanılabilir GPU
  yok, bu yüzden **torch CPU** sürümü kullanıldı.

| Paket | Sürüm |
|---|---|
| torch | 2.15.0+cpu |
| sionna / sionna-no-rt | 2.2.0 (PyTorch backend, `sionna.phy`) |
| numpy | 2.4.6 |
| matplotlib | 3.11.2 |
| pyyaml | 6.0.4 |
| pytest | 9.2.0 |

### Eski `Z_final_comparison.py` çalışıyor mu?

**Evet**, Sionna 2.2 + CPU üzerinde değişiklik yapmadan çalıştı (`MPLBACKEND=Agg` ile, eski `.pth`
dosyaları `legacy/weights/` altından yüklenerek). Çıktı (20.000 paket/SNR):

| Eb/N0 [dB] | Klasik ZF | TCN-BiLSTM (eski .pth) | Hibrit TCN (eski .pth) |
|---|---|---|---|
| 0  | 0.21639 | 0.21480 | 0.21387 |
| 5  | 0.12561 | 0.11942 | 0.11685 |
| 10 | 0.06433 | 0.05361 | 0.05136 |
| 15 | 0.03043 | 0.01996 | 0.01862 |
| 20 | 0.01341 | 0.00721 | 0.00613 |
| 25 | 0.00498 | 0.00262 | 0.00183 |
| 30 | 0.00180 | 0.00138 | 0.00061 |

Parametre sayıları: TCN-BiLSTM 78.244, Hibrit TCN 73.316 (raporla uyumlu).
Bu sayılar yalnızca eski kodun çalıştığını göstermek için not edildi; eğitim kodu bilinmediği için
bilimsel karşılaştırmada **kullanılmayacak**. CPU'daki "gecikme" ölçümü (188 / 368 / 236 ms, tek ölçüm)
de aynı nedenle (ve Bölüm 4.6'daki ölçüm hataları yüzünden) anlamlı değildir.

## Adım 1 — Repo temizliği

### Ne değişti

| İşlem | Dosyalar |
|---|---|
| `legacy/` altına taşındı | `step1-4*.py`, `model_training.py`, `TCN_BiLSTM_model.py`, `hybrid_TCN_model.py`, `Z_final_comparison.py`, `old/` → `legacy/old/` |
| `report/` altına taşındı | `rapor.tex`, `rapor.pdf`; grafikler `report/figures/` altına. `rapor.tex` içindeki `\graphicspath` `{figures/}` olacak şekilde güncellendi. |
| Git'ten çıkarıldı | `*.pth` (3 adet — diskte `legacy/weights/` altında duruyor, ignore ediliyor), `.vscode/` |
| Silindi | `tmp_test.tex`, `tmp_test.pdf`, `test.tex` |
| Eklendi | `requirements.txt` (kurulu sürümler sabitlendi), `requirements-colab.txt` (torch hariç), `docs/PA_PROJECT_REVIEW_FOR_CLAUDE_CODE.md` (inceleme belgesi), `ilerlemeler/` |
| Güncellendi | `.gitignore`: `.venv`, `*.pth`, `checkpoints/`, `results/`, LaTeX artıkları, `.vscode/`, `__pycache__` |

Not: Sionna için `sionna-no-rt` paketi seçildi. Proje yalnızca `sionna.phy` kullanıyor; ray-tracing
(mitsuba/drjit) bağımlılıkları gereksiz ve Colab kurulumunu yavaşlatıyor.

### Testler
Bu adımda test yok (kod değişmedi, yalnızca dosya taşındı).

### Beklenenden sapma
- Hedef yapıya ek olarak iki klasör açıldı: `docs/` (inceleme belgesi) ve `ilerlemeler/` (bu raporlar).
