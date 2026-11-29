# İlerleme 02 — Ortak Modüller (Adım 2)

**Tarih:** 2026-11-29 · **Branch:** `refactor/fair-baselines`

## Ne değişti

| Dosya | İçerik |
|---|---|
| `configs/default.yaml` | Tüm sabitler: k=4, N=64, PA katsayıları, SNR ızgarası, test/val seed'leri, eğitim ve latency ayarları |
| `src/config.py` | YAML → dataclass (`Config`, `SystemConfig`, `PAConfig`, ...). Bilinmeyen alanlarda hata verir. |
| `src/modulation.py` | Sionna `Constellation/Mapper/Demapper` sarmalayıcıları; `constellation_points`, `bit_labels`, `map_bits`, `custom_demapper` |
| `src/pa_models.py` | `memoryless_poly` (orijinal PA), `apply_pa` (aç/kapa + opsiyonel çıkış gücü normalizasyonu), `pa_constellation` |
| `src/channel.py` | `rayleigh_block` (paket başına h ~ CN(0,1)), `awgn`, `ebnodb_to_no` |
| `src/data.py` | `generate_batch(cfg, B, ebno_db, generator, ...)` → `Batch(bits, x, x_pa, h, no, ebno_db, y, y_nopa)` — **tek kaynak** |
| `src/metrics.py` | `ber`, `bler`, parça parça sayım yapan `ErrorCounter` |
| `src/utils.py` | `set_seed`, `get_device`, `make_generator`, `count_parameters`, `time_fn` (warmup + tekrarlı ölçüm, CUDA event) |
| `tests/` | `conftest.py`, `test_pa.py`, `test_data.py` |

## Tasarım kararları

1. **Sionna API'si kaynaktan doğrulandı** (`sionna/phy/mapping.py`, sürüm 2.2.0):
   - `Constellation("qam", 4).points` birim enerjili 16 nokta döndürüyor.
   - Mapper, bitleri `bitwise_left_shift(bits, [3,2,1,0])` ile indekse çeviriyor → **nokta k'nın
     etiketi = k'nın 4 bitlik ikili gösterimi, MSB önce**. `test_labels_match_sionna_mapper` bunu
     doğruluyor.
   - Demapper LLR'ı logit tanımıyla veriyor: `LLR = ln P(b=1|y)/P(b=0|y)`, yani `LLR > 0 ⇒ bit 1`.
   - `Constellation("custom", 4, points=...)` destekleniyor (PA'lı soft demapper için kullanılacak).
2. **Deterministiklik:** Sionna `BinarySource` kendi global RNG'sini kullandığı için bitler
   `torch.randint(..., generator=g)` ile üretiliyor; eşleme yine Sionna `Mapper` ile yapılıyor.
   Bit, SNR, h ve gürültü aynı `torch.Generator`'dan sabit sırayla çekiliyor → aynı seed = aynı veri.
3. **`ebnodb_to_no`**: Sionna `ebnodb2no` ile aynı formül (`No = 1/(Eb/N0·k·r)`), cihazı bizim
   kontrol etmemiz için açıkça yazıldı. Test, Sionna'nın fonksiyonuyla birebir eşitliği doğruluyor.
4. **Eşleştirilmiş "PA yok" referansı:** `with_nopa=True` ile aynı bit/h/gürültü ile PA'sız alınan
   `y_nopa` da üretiliyor; böylece "PA yok" eğrisi aynı gerçekleşmeler üzerinde hesaplanıyor.
5. **SNR örnekleme:** `ebno_db` skaler, `(lo, hi)` (her pakete ayrı U[lo,hi]) veya tensör olabilir.
6. **PA çıkış gücü:** Varsayılan olarak orijinal projedeki gibi normalize **edilmiyor**
   (`pa.normalize_output_power: false`). Ölçülen ortalama PA çıkış gücü 0.8506 (≈ −0.70 dB) —
   belgedeki ~0.85 değeriyle uyumlu. İstenirse config'den açılabiliyor.
7. Hedef yapıya ek olarak `src/modulation.py` eklendi: takımyıldız/etiket kodu hem PA hem alıcılar
   tarafından kullanıldığından döngüsel import olmadan tek yerde durması için.

## Testler

`pytest tests` → **15 passed**.

- `test_pa.py`: c3=c5=0 iken identity; `enabled=False` identity; şekil/dtype; orijinal formülle
  birebir eşitlik; hafızasızlık (permütasyona eşdeğişkenlik); çıkış gücü ≈0.85; normalize edilince 1.0.
- `test_data.py`: şekiller; seed ile deterministiklik; sembol/PA/kanal gücü; gürültü varyansı ve
  eşleştirilmiş gürültü; SNR aralığı örneklemesi; `ebnodb2no` eşitliği; bit etiketlerinin Sionna
  Mapper ile uyumu.

## Beklenenden sapma
Yok.
