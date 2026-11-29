# İlerleme 04 — Nöral Alıcılar ve Adil Eğitim Altyapısı (Adım 4, kod kısmı)

**Tarih:** 2026-11-29 · **Branch:** `refactor/fair-baselines`
**Durum:** Kod hazır ve test edildi. **Eğitim kullanıcı tarafından Colab'da yapılacak.** Sonuç
tablosu, eğitim çıktıları geldikten sonra bu adımın ikinci raporunda (`04b_...`) verilecek.

> **Eğitimi nasıl ve hangi sırayla yapacağın:** [`docs/EGITIM_REHBERI.md`](../docs/EGITIM_REHBERI.md)
> Colab defteri: [`notebooks/colab_train.ipynb`](../notebooks/colab_train.ipynb). Hücreler rehberle aynı sırada.

## Ne değişti

| Dosya | İçerik |
|---|---|
| `src/receivers/neural.py` | `CNN_BiLSTM`, `CNN1D`, `SymbolMLP`; girdi özellikleri (`build_features`); checkpoint kaydet/yükle; `NeuralReceiver` |
| `scripts/train.py` | Adil eğitim scripti |
| `tests/test_neural.py` | Şekiller, parametre sayıları, eski ağırlıklarla mimari uyumu, sembol başına bağımsızlık, checkpoint, train.py duman testi |
| `notebooks/colab_train.ipynb` | Colab defteri |
| `docs/EGITIM_REHBERI.md` | Eğitim sırası, komutlar, süre tahminleri, referans değerler |
| `README.md` | İlk sürüm |

## Modeller

| Model | Varsayılan girdi | Parametre | Eski karşılığı |
|---|---|---|---|
| `cnn_bilstm` | `y_h` = [y.re, y.im, h.re, h.im] | 78.244 | TCN-BiLSTM, **birebir aynı katmanlar** |
| `cnn1d` | `zf` = [x̂.re, x̂.im] | 73.316 | Hibrit TCN, **birebir aynı katmanlar** |
| `symbol_mlp` | `zf` | 4.612 | yok (yeni): Conv1d kernel_size=1, semboller arası bilgi yok |

- "Birebir aynı" iddiası test ile doğrulandı: eski `hybrid_tcn_best.pth` ve `crnn_pa_dynamic_best.pth`
  state_dict'leri yeni sınıflara hatasız yükleniyor (`test_legacy_weights_load_into_new_classes`).
  Eski ağırlıklar yalnızca bu mimari kontrolü için yükleniyor, hiçbir sonuçta kullanılmıyor.
- Eski modellerdeki son `Sigmoid` modelden çıkarıldı, kayıp `BCEWithLogitsLoss` oldu. Matematiksel olarak
  aynı model, sayısal olarak daha kararlı. Çıkan logit, Sionna'nın LLR tanımıyla (ln P(b=1)/P(b=0))
  aynı olduğu için Adım 6'daki LDPC deneylerinde doğrudan LLR olarak kullanılabilir.
- Ek girdi kanalları (`--features`): `zf+esnr` (ZF sonrası etkin SNR), `zf+h2` (|h|²), `zf+logno` (log10 N0).

## Eğitim kurulumu (belge Bölüm 4.7'deki sorunların çözümü)

| Eski | Yeni |
|---|---|
| Epoch başına 1 gradyan adımı (750 epoch = 750 adım) | Epoch başına 200 adım × 60 epoch = 12.000 adım |
| Tek SNR (15 dB) | Her pakette U[0, 30] dB |
| LR scheduler yok | Adam(1e-3) + cosine (opsiyonel ReduceLROnPlateau) |
| Validasyon seti her epoch yeniden rastgele | **Sabit** 20.000 paketlik validasyon seti (seed 777) |
| Seed yok | `--seed` (varsayılan 42); veri CPU generator'ı ile → CPU/GPU'da aynı veri akışı |
| — | Gradyan norm kırpma 1.0; erken durdurma opsiyonel (`--patience`) |
| — | Epoch log'u CSV'ye (`results/train_logs/`), checkpoint'te config + geçmiş |

## Eğitim için referans değerler (validasyon seti, U[0,30] dB)

Klasik alıcılar sabit validasyon setinde hesaplandı. Eğitim sırasında modellerin hedefi bunlar:

| Alıcı | val BER | val BCE |
|---|---|---|
| PA yok (ulaşılamaz alt sınır) | 0.0426 | 0.0884 |
| ZF + ideal 16-QAM (eski klasik) | 0.0570 | 0.1375 |
| ZF + PA'lı 16 nokta, ML | 0.0486 | — |
| ZF + PA'lı 16 nokta, APP | 0.0482 | 0.0991 |

`zf_pa_aware_app`, x̂ ve etkin gürültü verildiğinde sembol başına Bayes-optimal (ZF bölmesi tersinir
olduğundan bilgi kaybı yok). Bu yüzden nöral modellerin val loss'u 0.099'un belirgin şekilde altına
inmemeli; inerse veri sızıntısından şüphelenilmeli.

## Testler

`pytest tests` → **32 passed** (yeni: `test_neural.py` 10 test).
Yerelde yalnızca 1 epoch × 2 adımlık **kod duman testi** çalıştırıldı (GPU olmadığı için eğitim yapılmadı).

## Beklenenden sapma
- Henüz sonuç yok; eğitim bekleniyor.
- Beklenen sonuç (belge): tüm nöral modeller PA'lı ML baseline'a yaklaşacak, onu geçemeyecek;
  `symbol_mlp`, `cnn1d` ile eşit sonuç verecek.
