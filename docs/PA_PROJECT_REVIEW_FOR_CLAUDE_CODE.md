# pa_distortion_optimizer — Teknik İnceleme ve Yeniden Yapılandırma Talimatı

> **Bu belge Claude Code için yazıldı.** Projenin ne olduğunu, şu anki durumunu, tespit edilen hataları ve yapılması gereken işleri sıfırdan anlatır. Önce belgenin tamamını oku, sonra **Bölüm 7'deki sırayla** çalış. Bir adımda belirsizlik varsa (özellikle Bölüm 4.1'deki eksik eğitim scriptleri) tahmin yürütme, kullanıcıya sor.

- Repo: `https://github.com/emirayyildiz1/pa_distortion_optimizer`
- Sahip: Emir Ayyıldız (YTÜ Bilgisayar Mühendisliği)
- Dil: Python, PyTorch, NVIDIA Sionna (`sionna.phy`, PyTorch backend), Matplotlib
- Rapor: `rapor.tex` / `rapor.pdf` (Türkçe)
- Kod yorumları ve çıktı mesajları Türkçe. Bu kurala uy: yeni koddaki yorumlar ve print mesajları da Türkçe olsun, değişken ve fonksiyon adları İngilizce kalabilir.

---

## 1. Projenin amacı (yazarın niyeti)

Vericideki güç yükselticisinin (Power Amplifier, PA) doğrusal olmayan bozulmasına uğramış 16-QAM sinyalini, alıcı tarafında derin öğrenmeyle düzeltmek. Projede şu iki model ile klasik Zero-Forcing (ZF) alıcı karşılaştırılıyor:

1. **TCN-BiLSTM**: Girdi `[y.real, y.imag, h.real, h.imag]` (4 kanal). Conv1d ×2 → BiLSTM → Linear → Sigmoid.
2. **Hibrit TCN** (önerilen model): Önce ZF uygulanıyor (`x_hat = y / h`), sonra girdi `[x_hat.real, x_hat.imag]` (2 kanal) oluyor. Conv1d ×3 (kernel 7) → Linear → Sigmoid. 73.316 parametre.

Rapordaki iddialar: (a) klasik alıcı PA bozulmasını çözemiyor ve bir "error floor"a takılıyor, (b) Hibrit TCN bu tabanı "yıkıyor", (c) LSTM'in kaldırılmasıyla gecikme yarıya iniyor.

---

## 2. Simülasyon zinciri (mevcut kodda tüm dosyalarda aynı)

```
bits (B, 256)  ──BinarySource
   │
x_ideal (B, 64) ──Mapper("qam", 4)      # Sionna 16-QAM, Gray, birim ortalama enerji
   │
x_pa = c1*x + c3*|x|^2*x + c5*|x|^4*x   # c1=1, c3=-0.05+0.05j, c5=-0.01+0.02j
   │                                     # HAFIZASIZ, SEMBOL HIZINDA
y_faded = x_pa * h                       # h ~ CN(0,1), paket başına tek değer (blok Rayleigh)
   │
y = y_faded + n                          # no = ebnodb2no(EbNo, 4, 1.0) -> birim güce göre
   │
Klasik: x_hat = y/h → Demapper("app","qam",4)(x_hat, no/|h|^2) → llr>0
```

Sabitler: `bits_per_symbol=4`, `num_symbols=64`, `num_bits=256`. h alıcıya hatasız veriliyor (mükemmel CSI).

---

## 3. Mevcut dosya yapısı

| Dosya | Ne yapıyor | Durum |
|---|---|---|
| `step1.py` | PA etkisini constellation üzerinde çizer | Demo |
| `step2.py` | Veri üretme fonksiyonunun ilk hali | Demo |
| `step3.py` | Klasik ZF alıcı + BER (15 dB) | Demo |
| `step4.py` | TCN-BiLSTM tanımı + şekil testi | Demo |
| `step4_detailedTCN_BiLSTM.py` | Sadece TCN-BiLSTM sınıfı (yorumlu) | Kopya |
| `step4_with_time.py` | TCN-BiLSTM eğitimi (250 epoch, 15 dB) + süre ölçümü | Eski |
| `model_training.py` | TCN-BiLSTM eğitimi (750 epoch, 15 dB), `crnn_pa_cozucu_best.pth` kaydeder | Kaydettiği dosya repoda yok |
| `TCN_BiLSTM_model.py` | `crnn_pa_dynamic_best.pth` yükler, BER/latency raporu | Değerlendirme |
| `hybrid_TCN_model.py` | `hybrid_tcn_best.pth` yükler, BER/latency raporu | Değerlendirme |
| `Z_final_comparison.py` | Üç yöntemin karşılaştırması ve rapordaki grafikler | Ana değerlendirme |
| `*.pth` (3 adet) | Eğitilmiş ağırlıklar | Repoda olmamalı |
| `rapor.tex/.pdf`, `*.png` | Rapor ve grafikler | |
| `tmp_test.*`, `test.tex`, `old/`, `.vscode/` | Artık dosyalar | Silinmeli veya ignore edilmeli |

`apply_pa_distortion` ve veri üretme fonksiyonu yaklaşık 9 dosyada kopyala-yapıştır olarak duruyor. Model sınıfları da birden çok dosyada tekrar tanımlanmış.

---

## 4. Tespit edilen sorunlar (öncelik sırasıyla)

### 4.1 Tekrarlanabilirlik — BLOKLAYICI
- `crnn_pa_dynamic_best.pth` ve `hybrid_tcn_best.pth` dosyalarını üreten **eğitim scriptleri repoda yok**. "dynamic" adı, eğitimin değişken SNR ile yapıldığını düşündürüyor ama bu doğrulanamıyor.
- `model_training.py` başka bir dosya adıyla ve yalnızca 15 dB'de eğitim yapıyor.
- Seed, `requirements.txt` ve README yok.
- **Yapılacak:** Kullanıcıya, bu iki modelin eğitim kodunun elinde olup olmadığını sor. Yoksa yeni eğitim scriptini (Bölüm 7, Adım 4) yaz ve modelleri yeniden eğit. Eski `.pth` dosyalarına güvenme.

### 4.2 Baseline zayıf bir rakip — ANA BİLİMSEL SORUN
PA modeli hafızasız ve sembol hızında uygulandığı için PA'nın tek etkisi **16 noktayı sabit 16 başka noktaya taşımak**. Klasik alıcı bu bükülmüş noktaları ideal 16-QAM ızgarasıyla karşılaştırdığı için hata yapıyor. Doğru klasik karşılaştırma şu: ZF uygula, ardından **PA'dan geçirilmiş 16 noktayla en yakın komşu (ML) kararı** ver. Bu sıfır parametreli bir lookup.

Bağımsız NumPy simülasyonunun sonuçları (2M sembol/SNR, aynı kurulum). "Klasik" sütunu rapordaki değerlerle örtüşüyor, yani kurulum doğru:

| Eb/N0 | PA yok | Klasik ZF | ZF + PA'lı 16 nokta | Hibrit TCN (rapordaki) |
|---|---|---|---|---|
| 0  | 0.19639 | 0.21697 | 0.21242 | — |
| 5  | 0.10300 | 0.12690 | 0.11664 | — |
| 10 | 0.04254 | 0.06439 | 0.05019 | — |
| 15 | 0.01477 | 0.03047 | **0.01792** | 0.01895 |
| 20 | 0.00524 | 0.01401 | 0.00636 | 0.00614 |
| 25 | 0.00157 | 0.00536 | 0.00194 | — |
| 30 | 0.00052 | 0.00189 | **0.00065** | 0.00070 |

**Sonuç:** 73K parametreli ağ, 16 sayılık tabloyla aynı seviyede, 15 ve 30 dB'de biraz daha kötü. Ağın öğrendiği şey bükülmüş takımyıldızdan ibaret. "PA yok" ile "PA'lı 16 nokta" arasında kalan fark, PA çıkış gücünün ~0.85'e düşmesinden kaynaklanıyor (~0.7 dB).

### 4.3 "Error floor" iddiası yanlış
Klasik BER her 10 dB'de ~10 kat düşüyor (0.0305 → 0.0140 → 0.0054 → 0.0019). Bu Rayleigh kanalının normal eğimi. Bir taban yok, sabit bir dB kayması var.

### 4.4 Model mimarisinin gerekçesi yok
- Semboller bağımsız, PA hafızasız, ISI yok. Komşu sembollerde tahmine yarayacak bilgi bulunmuyor. Bu yüzden BiLSTM ("hafıza etkisini çöz") ve kernel_size=5/7 evrişimin bu veride bir gerekçesi yok. Sembol başına MLP (Conv1d kernel_size=1) aynı sonucu verir.
- Model "TCN" diye adlandırılmış ama dilation, causal padding ve residual bağlantı içermiyor. Düz bir 1D CNN.
- Hibrit TCN'e |h| veya gürültü seviyesi verilmiyor. Paket başına etkin SNR'ı bilemiyor.

### 4.5 Simülasyonun gerçekçilik sınırları
- PA, pulse shaping veya OFDM uygulanmış (yüksek PAPR'lı) dalga formuna değil, doğrudan sembollere uygulanıyor. Oversampling yok. Bu yüzden gerçek PA'nın ürettiği ISI, spektral yayılma ve hafıza etkisi simülasyonda yok.
- PA katsayıları sabit ve biliniyor. Paketten pakete değişmiyor.
- CSI mükemmel.
- PA çıkış gücü normalize edilmiyor. Etkin SNR eksen değerinden ~0.7 dB düşük.

### 4.6 Ölçüm ve rapordaki tutarsızlıklar
- Rakamlar ZF 7.8 / TCN-BiLSTM 35.7 / Hibrit 20.0 ms, ama metinde "~55 ms ekstra gecikme" yazıyor. Doğru fark 12.2 ms. 35.7 → 20.0 düşüşü %44, "yarı yarıya" değil.
- 5000 paketlik GPU batch'i latency değil throughput ölçer. Tek ölçüm alınmış: tekrar, ortalama ve std yok.
- Eksen etiketlerinde "SNR" ve "Eb/N0" birbirinin yerine kullanılıyor.
- c3/c5 terimleri raporda "3. ve 5. harmonik" olarak anılıyor. Doğrusu: baseband'de AM/AM ve AM/PM üreten tek dereceli intermodülasyon terimleri.
- Raporda "fading'i önlemek için PA kullanıyoruz" deniyor. Bu yanlış: PA vericide sinyali iletim gücüne yükseltmek için var.
- Endüstrideki standart çözüm olan vericide DPD'den (digital predistortion) hiç bahsedilmiyor. Kaynakçada OpenDPD olmasına rağmen.
- Dil akademik değil ("ezici fark", "söküp attık", "veda").

### 4.7 Eğitim döngüsü
- Epoch başına tek gradient adımı atılıyor (750 epoch = 750 adım). Learning rate scheduler yok.
- Validasyon seti her epoch'ta yeniden rastgele üretiliyor. Bu yüzden "en iyi model" seçimi gürültülü. Sabit bir validasyon seti kullanılmalı.

---

## 5. Hedef dosya yapısı

```
pa_distortion_optimizer/
├── README.md
├── requirements.txt
├── .gitignore                 # .venv, *.pth, checkpoints/, results/, LaTeX artıkları, .vscode/
├── configs/
│   └── default.yaml           # tüm sabitler: M, num_symbols, PA katsayıları, SNR aralığı, seed...
├── src/
│   ├── __init__.py
│   ├── config.py              # yaml okuma + dataclass
│   ├── pa_models.py           # memoryless_poly (mevcut), memory_polynomial (yeni), rapp (yeni)
│   ├── channel.py             # rayleigh_block, awgn, (opsiyonel) pilot tabanlı kanal kestirimi
│   ├── data.py                # generate_batch(cfg, batch_size, ebno_db or range, pa_params) — TEK kaynak
│   ├── receivers/
│   │   ├── classical.py       # zf_standard, zf_pa_aware_ml, zf_pilot_estimated_constellation
│   │   └── neural.py          # SymbolMLP, CNN1D (eski Hibrit), CNN_BiLSTM (eski TCN-BiLSTM), gerçek TCN (opsiyonel)
│   ├── metrics.py             # ber, (opsiyonel) bler
│   └── utils.py               # seed, device, timing (tekrarlı ölçüm)
├── scripts/
│   ├── train.py               # --model --snr-range --epochs --steps-per-epoch --seed
│   ├── evaluate.py            # tüm alıcıları aynı test seti üzerinde karşılaştırır, CSV + PNG yazar
│   └── benchmark_latency.py   # warmup + N tekrar, batch=1 ve batch=büyük ayrı ayrı, mean±std
├── tests/
│   ├── test_pa.py             # c3=c5=0 iken PA = identity; çıkış şekilleri
│   ├── test_data.py           # şekiller, güç, seed ile deterministiklik
│   └── test_receivers.py      # gürültüsüz + PA yokken tüm alıcılar BER=0
├── results/                   # (git'e girmez) csv, png
├── checkpoints/               # (git'e girmez) .pth
├── legacy/                    # eski step*.py, *_model.py, Z_final_comparison.py — referans için taşınır
└── report/
    ├── rapor.tex
    └── figures/
```

Kurallar:
- PA, kanal ve veri üretimi **tek bir yerde** tanımlansın. Hiçbir script bunları kopyalamasın.
- Her script `--seed` alsın. Varsayılan seed config'den gelsin.
- Sonuçlar (BER tabloları) CSV'ye yazılsın, grafikler bu CSV'den çizilsin.

---

## 6. Referans: PA'lı ML baseline (doğrulama için)

Bu algoritmayı `src/receivers/classical.py` içinde PyTorch ile uygula:

```python
# Sionna constellation noktalarını al (API'yi kurulu sürümde doğrula: mapper.constellation.points
# veya sionna.phy.mapping.Constellation("qam", 4).points). Bit etiketleri noktaların sırasıyla aynı
# olmalı: nokta k'nın bitleri = k'nın num_bits_per_symbol bitlik ikili gösterimi (MSB önce). Bunu da doğrula.
def zf_pa_aware_ml(y, h, ref_points, labels):
    """y,h: (B,N) complex; ref_points: (M,) complex = pa(constellation); labels: (M,k) {0,1}"""
    x_hat = y / h
    d = (x_hat.unsqueeze(-1) - ref_points.view(1, 1, -1)).abs()   # (B,N,M)
    idx = d.argmin(dim=-1)                                        # (B,N)
    return labels[idx].reshape(y.shape[0], -1).float()            # (B, N*k)
```

İsteğe bağlı soft sürüm: Sionna'nın `Demapper`'ına custom constellation olarak `pa(points)` ver (`Constellation("custom", 4, points=...)`), böylece LLR üretilir. API'yi kurulu sürümde kontrol et.

**Kabul kriteri:** Bölüm 4.2'deki tabloyu ±%5 göreli hata içinde yeniden üret (≥2M sembol/SNR). Özellikle: klasik ZF ≈ 0.0305 @15 dB ve ≈ 0.0019 @30 dB, PA'lı ML ≈ 0.0179 @15 dB ve ≈ 0.00065 @30 dB.

---

## 7. Yapılacak işler (bu sırayla)

### Adım 0 — Hazırlık
1. Kullanıcıya sor: `crnn_pa_dynamic_best.pth` ve `hybrid_tcn_best.pth` eğitim kodu elinde var mı? Varsa repoya `legacy/` altına ekletsin.
2. Yeni bir branch aç (örn. `refactor/fair-baselines`). Commit'leri her adım için ayrı at.
3. Ortamı kur, mevcut `Z_final_comparison.py`'nin çalıştığını doğrula. Çalışmıyorsa nedenini not et ama düzeltmeye çalışma, legacy'ye taşınacak.

### Adım 1 — Repo temizliği
- `.pth`, `tmp_test.*`, `test.tex`, `.vscode/`, `old/` dosyalarını git'ten çıkar. `old/` ve eski scriptleri `legacy/` altına taşı. Rapor dosyalarını `report/` altına taşı.
- `.gitignore`'u güncelle. `requirements.txt` oluştur (torch, sionna, numpy, matplotlib, pyyaml, pytest — kurulu sürümleri sabitle).

### Adım 2 — Ortak modüller
- `configs/default.yaml`, `src/config.py`, `src/pa_models.py` (şimdilik sadece `memoryless_poly`), `src/channel.py`, `src/data.py`, `src/utils.py`, `src/metrics.py`.
- `data.generate_batch` şunları döndürsün: `bits, x, x_pa, y, h, no` ve modellerin istediği girdi tensörleri. Girdi biçimi model tarafında seçilsin.
- `tests/` yaz ve geçir.

### Adım 3 — Klasik alıcılar
- `zf_standard` (mevcut davranış), `zf_pa_aware_ml` (Bölüm 6).
- `scripts/evaluate.py` ile sadece bu iki alıcı + "PA yok" referansı için BER tablosu üret. **Bölüm 6'daki kabul kriterini sağla.** Sağlanmazsa devam etme, farkı bul.

### Adım 4 — Nöral alıcılar ve adil eğitim
- `neural.py` içine: `CNN_BiLSTM` (eski TCN-BiLSTM ile birebir aynı mimari), `CNN1D` (eski Hibrit ile birebir aynı), `SymbolMLP` (Conv1d kernel_size=1 veya Linear; ~1–5K parametre).
- `scripts/train.py`:
  - SNR eğitim sırasında her batch'te `[0, 30]` dB aralığından uniform örneklensin (`--snr-range`).
  - Epoch başına çok adım (`--steps-per-epoch`, örn. 200), Adam + cosine veya ReduceLROnPlateau.
  - **Sabit seed'li sabit validasyon seti**. En iyi model val loss'a göre seçilsin.
  - Girdi seçeneği: ZF sonrası `x_hat` + opsiyonel `|h|^2` / `log(no)` kanalı.
- Üç modeli eğit, `evaluate.py` ile hepsini klasik alıcılarla **aynı test setinde** karşılaştır.
- **Beklenen sonuç:** Mevcut kurulumda tüm nöral modeller PA'lı ML baseline'a yakın çıkacak, onu geçemeyecek. `SymbolMLP`, CNN1D ile eşit sonuç verecek. Bu beklenen ve raporlanması gereken bir bulgu. Sonucu "iyileştirmek" için test setini veya baseline'ı değiştirme.

### Adım 5 — Doğru latency ölçümü
- `scripts/benchmark_latency.py`: warmup (≥10), ardından ≥100 tekrar. `torch.cuda.synchronize()` ve CUDA event'leri kullan. **batch=1** (gerçek latency) ve **batch=5000** (throughput) ayrı ayrı raporlansın, mean ± std ile.
- CPU sonuçları da ayrıca raporlansın.

### Adım 6 — Problemi derin öğrenmenin anlamlı olduğu hale getir (araştırma uzantısı)
Bu adıma geçmeden kullanıcıya kısa bir özet ver ve onay al. Alt adımlar:
1. **Oversampling + RRC pulse shaping** (örn. sps=4, roll-off 0.25). PA'yı şekillendirilmiş dalga formuna uygula. Alıcıda matched filter + downsample.
2. **Hafızalı PA modeli:** memory polynomial `y[n] = Σ_k Σ_m a_km · x[n-m] · |x[n-m]|^(k-1)` (k ∈ {1,3,5}, m ∈ {0,1,2}). Ek olarak Rapp/Saleh modeli ve input back-off (IBO) parametresi.
3. **Bilinmezlik:** PA katsayıları paket başına küçük rastgele sapmalarla örneklensin. Opsiyonel olarak pilot tabanlı LS kanal kestirimi (mükemmel CSI yerine).
4. **Ek baseline'lar:** (a) pilotlardan 16 noktalı takımyıldızı kestiren alıcı, (b) vericide polinom DPD (indirect learning architecture, least squares).
5. **Metrikler:** NN çıkışlarını LLR olarak kullanıp Sionna LDPC ile kodlanmış BER/BLER (opsiyonel). Gerekirse ACPR/EVM.
6. Bu kurulumda nöral modeller (gerçek TCN dahil: dilation + residual) ile baseline'ları yeniden karşılaştır.

### Adım 7 — README ve rapor düzeltmeleri
- README: amaç, kurulum, `train/evaluate/benchmark` komutları, sonuç tablosu, varsayımlar (mükemmel CSI, hafızasız PA, sembol hızı vb.).
- `report/rapor.tex` içinde şunları düzelt (metni yeniden yazmadan önce kullanıcıya hangi kapsamda değişiklik istediğini sor):
  - "Error floor" ve "klasik matematik çaresiz" iddialarını kaldır. Yerine PA'lı ML baseline sonuçlarını koy.
  - "~55 ms" → doğru fark. "Yarı yarıya" → gerçek yüzde. Latency/throughput ayrımını yap.
  - "Harmonik" → AM/AM–AM/PM, tek dereceli intermodülasyon.
  - "PA fading'i önlemek için" ifadesini düzelt. DPD'yi literatür bölümüne ekle.
  - "TCN" adını "1D CNN" olarak düzelt (veya gerçek TCN'e geç).
  - Eksenleri tutarlı olarak "Eb/N0 [dB]" yap. PA çıkış gücü normalizasyonunu belirt.
  - Abartılı ve gayriresmî ifadeleri akademik dile çevir.

---

## 8. Yapma listesi
- Baseline'ı veya test koşullarını, nöral modelin daha iyi görünmesi için değiştirme.
- Eski `.pth` dosyalarını yeni sonuçlarda kullanma (eğitim kodları bilinmiyor).
- Kodu tekrar kopyalama. Her şey `src/` içinden import edilsin.
- Kullanıcıya sormadan raporu baştan yazma.
- Sionna API'si hakkında varsayım yapma. Kurulu sürümün dokümanını veya kaynağını kontrol et (`sionna.phy.mapping`).

## 9. Her adım sonunda kullanıcıya rapor biçimi
- Ne değişti (dosyalar)
- Testler geçti mi
- Varsa yeni BER/latency tablosu (CSV yolu ile)
- Beklenenden sapma var mı ve nedeni
