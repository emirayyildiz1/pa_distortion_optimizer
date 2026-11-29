# Eğitim Rehberi (Colab)

Bu belge nöral alıcıların **nasıl** ve **hangi sırayla** eğitileceğini anlatır. Yerel bilgisayarda GPU
olmadığı için eğitimler Google Colab'da yapılır. Kod tarafı hazır ve test edilmiştir; Colab'da yalnızca
aşağıdaki komutları sırayla çalıştırman yeterli.

Hazır defter: [`notebooks/colab_train.ipynb`](../notebooks/colab_train.ipynb). Defterdeki hücreler bu
rehberdeki adımlarla aynı sırada. Defteri kullanmak istemezsen komutları bir Colab hücresine `!` ile
yapıştırabilirsin.

---

## 0. Ön koşullar

1. **Branch GitHub'da olmalı.** Colab kodu `refactor/fair-baselines` branch'inden klonlar. Bu branch
   her büyük adımdan sonra push ediliyor. Colab'da `git log --oneline -3` çıktısının son commit'i
   göstermesi gerekir.
2. **GPU açık olmalı:** Colab → *Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU*.
3. Defteri Colab'da aç: *Dosya → Not defterini yükle → GitHub* sekmesi →
   `emirayyildiz1/pa_distortion_optimizer`, branch `refactor/fair-baselines` →
   `notebooks/colab_train.ipynb`.

## 1. Kurulum ve testler (zorunlu, ~2 dk)

```bash
!nvidia-smi -L
!git clone -q -b refactor/fair-baselines https://github.com/emirayyildiz1/pa_distortion_optimizer.git
%cd pa_distortion_optimizer
!pip install -q -r requirements-colab.txt
!python -m pytest -q tests
```

**Testlerin hepsi geçmeden eğitime başlama.** Hata alırsan çıktıyı bana gönder.

## 2. Duman testi (zorunlu, <1 dk)

Uzun eğitimlerden önce zincirin Colab GPU'sunda uçtan uca çalıştığını gör:

```bash
!python scripts/train.py --model symbol_mlp --epochs 1 --steps-per-epoch 20 --out checkpoints/_smoke.pth
!rm checkpoints/_smoke.pth
```

Çıktıda `Cihaz: cuda` yazmalı. `cpu` yazıyorsa GPU açık değildir; 0. adıma dön.

## 3. Ana eğitimler — bu sırayla

Üç model de **aynı** ayarlarla eğitilir (varsayılanlar `configs/default.yaml` içinde):
SNR her pakette U[0, 30] dB, 60 epoch × 200 adım × 1024 paket, Adam(1e-3) + cosine, gradyan kırpma 1.0,
sabit 20.000 paketlik validasyon seti (seed 777), seed 42. En iyi model val loss'a göre kaydedilir.
**Bu ayarları modeller arasında değiştirme**, yoksa karşılaştırma adil olmaz.

| Sıra | Komut | Neden bu sırada | Tahmini süre (T4) |
|---|---|---|---|
| 3.1 | `!python scripts/train.py --model symbol_mlp` | En küçük ve en hızlı model (4.6K param). Kurulumun doğru çalıştığını en kısa sürede gösterir. | ~5–8 dk |
| 3.2 | `!python scripts/train.py --model cnn1d` | Eski "Hibrit TCN" (73K param). Raporun ana modeli. | ~6–10 dk |
| 3.3 | `!python scripts/train.py --model cnn_bilstm` | Eski "TCN-BiLSTM" (78K param). En yavaş model (LSTM sıralı çalışır), bu yüzden en sona kaldı. | ~10–20 dk |

Süreler kaba tahmindir. Adım başına veri üretimi CPU'da ~15–20 ms sürüyor, kalan süre GPU'daki
ileri/geri geçişten geliyor. Gerçek süreleri not et; Adım 4 raporuna eklenecek.

Her eğitim iki dosya üretir:
- `checkpoints/<model>_<özellik>_s42.pth`: en iyi model, config'i ve eğitim geçmişiyle birlikte
- `results/train_logs/<model>_<özellik>_s42.csv`: epoch başına train/val loss, val BER, lr

### Eğitim sırasında neye bakmalı

Referans: aynı validasyon setinde klasik alıcıların değerleri.

| Alıcı (val seti, U[0,30] dB) | val BER | val BCE (loss) |
|---|---|---|
| PA yok (alt sınır, ulaşılamaz) | 0.0426 | 0.0884 |
| ZF + ideal 16-QAM (eski "klasik") | 0.0570 | 0.1375 |
| **ZF + PA'lı 16 nokta (ML)** | **0.0486** | — |
| **ZF + PA'lı 16 nokta (APP, soft)** | **0.0482** | **0.0991** |

- **val loss azalmalı** ve ~0.10 civarına yaklaşmalı. `zf_pa_aware_app`, x̂ ve etkin gürültü verildiğinde
  sembol başına Bayes-optimal bir alıcı. Bu yüzden hiçbir model val loss'ta 0.099'un belirgin şekilde
  altına **inemez**. İnerse veri sızıntısı vardır; bana haber ver.
- **val BER ~0.048–0.050'ye** yaklaşmalı. 0.057'nin (eski klasik) üstünde kalıyorsa model PA'yı
  öğrenememiştir.
- Yalnızca `zf` girdisi alan modeller (`symbol_mlp`, `cnn1d`) gürültü seviyesini bilmiyor. Bu yüzden
  val BER'leri iyi olsa bile val loss'ları 0.099'un biraz üstünde kalabilir (LLR kalibrasyonu eksik).
  Bu beklenen bir durum; 4. adımdaki deney bunu ölçüyor.
- loss `nan` olursa veya hiç düşmüyorsa durdur ve log CSV'sini bana gönder.

## 4. Ek deney: etkin SNR bilgisi (önerilir, ~15 dk)

İnceleme belgesi (Bölüm 4.4), Hibrit modelin paket başına etkin SNR'ı bilemediğini not ediyor. Bunu
test etmek için aynı modelleri bir ek girdi kanalıyla (`esnr` = 10·log10(|h|²/N0)/10) yeniden eğit:

```bash
!python scripts/train.py --model symbol_mlp --features zf+esnr
!python scripts/train.py --model cnn1d --features zf+esnr
```

Beklenti: BER pek değişmez (sert kararda gürültü seviyesi önemsiz), ama val loss 0.099'a yaklaşır
(LLR'lar daha iyi kalibre olur). Bu fark, kodlanmış (LDPC) senaryoda önem kazanır.

## 5. Tekrarlanabilirlik: farklı seed'ler (opsiyonel, zaman varsa)

Sonuçların tek bir şanslı başlatmaya bağlı olmadığını göstermek için `cnn1d` ve `symbol_mlp`'yi iki
seed ile daha eğit:

```bash
!python scripts/train.py --model symbol_mlp --seed 1
!python scripts/train.py --model symbol_mlp --seed 2
!python scripts/train.py --model cnn1d --seed 1
!python scripts/train.py --model cnn1d --seed 2
```

Seed yalnızca eğitim verisini ve ağırlık başlatmayı değiştirir. Validasyon ve test setleri sabittir.

## 6. Değerlendirme (zorunlu, ~5–10 dk)

Tüm checkpoint'ler klasik alıcılarla birlikte **aynı test setinde** değerlendirilir (SNR başına 2M sembol).
Test seti CPU generator'ı ile üretildiği için yerelde ürettiğim klasik sonuçlarla birebir aynı veridir.

```bash
!python scripts/evaluate.py --checkpoints "checkpoints/*.pth" --tag neural_2M
```

Çıktılar: `results/ber_neural_2M.csv` ve `results/ber_neural_2M.png`.

**Beklenen sonuç (belge Bölüm 7, Adım 4):** Mevcut kurulumda (hafızasız PA, mükemmel CSI) tüm nöral
modeller `zf_pa_aware_ml` / `zf_pa_aware_app` eğrisine **yaklaşır ama onu geçemez**. `symbol_mlp`,
`cnn1d` ile aynı sonucu verir. Bu bir hata değil, raporlanması gereken bilimsel bulgudur. Sonucu
"iyileştirmek" için test setini, SNR ızgarasını veya baseline'ı değiştirme.

## 7. Latency ölçümü (zorunlu, ~5 dk)

```bash
!python scripts/benchmark_latency.py --checkpoints "checkpoints/*.pth" --tag latency_colab
```

GPU'da CUDA event'leriyle, CPU'da perf_counter ile; warmup 20 + 200 tekrar; batch=1 (gecikme) ve
batch=5000 (verim) ayrı ayrı. Çıktılar: `results/latency_colab.csv` ve `.png`.

## 8. Sonuçları geri getir (zorunlu)

```bash
!zip -q -r colab_outputs.zip results checkpoints
```

```python
from google.colab import files
files.download("colab_outputs.zip")
```

İndirdiğin `colab_outputs.zip`'i **proje klasörüne** aç. `results/` ve `checkpoints/` klasörleri
mevcutlarla birleşir; ikisi de git'e girmez. Sonra bana haber ver. Ben de:
1. Yerelde `pytest` + `evaluate.py --checkpoints "checkpoints/*.pth"` ile sonuçları doğrularım
   (aynı test seti, CPU'da),
2. `ilerlemeler/04_noral_alicilar.md` raporunu tabloyla birlikte yazarım,
3. CPU latency'sini yerelde ölçüp GPU sonuçlarıyla birlikte Adım 5 raporuna eklerim.

Colab oturumu kapanırsa dosyalar silinir. Uzun eğitimlerde defterin son hücresinde
`SAVE_TO_DRIVE = True` yaparak Drive'a da kopyalayabilirsin.

---

## Özet sıra

```
0  GPU aç, defteri branch'ten aç
1  clone + pip + pytest                         (zorunlu)
2  duman testi (1 epoch)                        (zorunlu)
3  symbol_mlp → cnn1d → cnn_bilstm              (zorunlu, ~25–40 dk)
4  symbol_mlp, cnn1d  --features zf+esnr        (önerilir)
5  seed 1, 2 tekrarları                         (opsiyonel)
6  evaluate.py --checkpoints "checkpoints/*.pth" (zorunlu)
7  benchmark_latency.py                         (zorunlu)
8  zip → indir → proje klasörüne aç → bana haber ver
```

## İleride: Adım 6 (araştırma uzantısı)

Adım 6'da (RRC pulse shaping, hafızalı PA, pilot tabanlı kestirim) problem değişeceği için modellerin
**yeniden** eğitilmesi gerekecek. O adım için bu rehbere ayrı bir bölüm eklenecek. Adım 6 senin
onayınla başlayacak.
