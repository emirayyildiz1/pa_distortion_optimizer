"""İnceleme belgesi Bölüm 4.2 / 6 kabul kriteri kontrolü.

Üç kontrol yapılır:
  (A) Belgedeki kriter: ölçülen BER, referans tablodan en fazla ±%5 göreli sapmalı.
  (B) İstatistiksel kriter: ölçülen ve referans değer arasındaki fark, iki Monte-Carlo tahmininin
      birleşik 95% güven aralığı içinde olmalı. Referans tablonun kendi standart hatası bilinmediği
      için, referansın da 2M sembol ile aynı blok-sönümleme kurulumunda üretildiği varsayılır ve
      ölçülen göreli standart hata 2M sembole ölçeklenerek kullanılır.
  (C) "PA yok" eğrisi için kesin analitik teori (Gray 16-QAM, Rayleigh) ile karşılaştırma. Teori sembol
      bazlı ML kararı içindir; bu yüzden `no_pa_ml` alıcısı kullanılır. Sionna APP (bit bazlı MAP) kararlı
      `no_pa_zf` bilgi amaçlı gösterilir (düşük SNR'da teoriden biraz düşük çıkması beklenir).

Kullanım:
    python scripts/check_acceptance.py results/ber_acceptance.csv [ek.csv ...]
Çıkış kodu: 0 = (C) geçti ve (B) en fazla bir noktada sapma, 1 = aksi.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import math
import sys

from src.metrics import ber_16qam_rayleigh_theory
from src.plotting import read_results_csv

# Bağımsız NumPy simülasyonu (2M sembol/SNR), belge Bölüm 4.2.
REFERENCE = {
    "no_pa_zf":       {0: 0.19639, 5: 0.10300, 10: 0.04254, 15: 0.01477, 20: 0.00524, 25: 0.00157, 30: 0.00052},
    "zf_standard":    {0: 0.21697, 5: 0.12690, 10: 0.06439, 15: 0.03047, 20: 0.01401, 25: 0.00536, 30: 0.00189},
    "zf_pa_aware_ml": {0: 0.21242, 5: 0.11664, 10: 0.05019, 15: 0.01792, 20: 0.00636, 25: 0.00194, 30: 0.00065},
}
REF_SYMBOLS = 2_000_000
KEY_POINTS = {("zf_standard", 15), ("zf_standard", 30), ("zf_pa_aware_ml", 15), ("zf_pa_aware_ml", 30)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv", nargs="+", help="Bir veya daha fazla evaluate.py CSV'si (aynı test seed'i)")
    p.add_argument("--tol", type=float, default=0.05, help="(A) için izin verilen göreli hata")
    args = p.parse_args()

    rows = [r for path in args.csv for r in read_results_csv(path)]
    measured = {(r["receiver"], round(float(r["ebno_db"]))): r for r in rows}
    k = 4

    ok_a, fails_b, ok_c = True, [], True
    print(f"{'alıcı':<16}{'Eb/N0':>6}{'referans':>10}{'ölçülen':>10}{'±95%':>9}{'göreli':>9}  (A)    (B)")
    for rx, table in REFERENCE.items():
        for snr, ref in table.items():
            r = measured.get((rx, snr))
            if r is None:
                print(f"{rx:<16}{snr:>6}{ref:>10.5f}{'—':>10}")
                ok_a = False
                fails_b.append((rx, snr))
                continue
            ber, se, bits = float(r["ber"]), float(r["ber_se"]), int(r["bits"])
            syms = bits // k
            se_ref = (se / ber) * math.sqrt(syms / REF_SYMBOLS) * ref if ber > 0 else float("nan")
            rel = (ber - ref) / ref
            a = abs(rel) <= args.tol
            b = abs(ber - ref) <= 1.96 * math.sqrt(se**2 + se_ref**2)
            ok_a &= a
            if not b:
                fails_b.append((rx, snr))
            star = " *" if (rx, snr) in KEY_POINTS else ""
            print(f"{rx:<16}{snr:>6}{ref:>10.5f}{ber:>10.5f}{1.96 * se:>9.1e}{rel:>+9.2%}  "
                  f"{'OK ' if a else 'SAP'}    {'OK' if b else 'SAP'}{star}")

    print("\n(C) PA yok — kesin analitik teori ile karşılaştırma (z = (ölçülen - teori) / SE)")
    print(f"{'Eb/N0':>6}{'teori':>10}{'no_pa_ml':>10}{'z':>7}{'no_pa_zf':>10}{'z(APP)':>8}"
          f"{'ref.tablo':>11}{'ref-teori':>11}")
    has_ml = any(r["receiver"] == "no_pa_ml" for r in rows)
    for snr in REFERENCE["no_pa_zf"]:
        th = ber_16qam_rayleigh_theory(snr)
        ref = REFERENCE["no_pa_zf"][snr]
        cells = []
        for rx in ("no_pa_ml", "no_pa_zf"):
            r = measured.get((rx, snr))
            if r is None:
                cells.append((float("nan"), float("nan")))
                continue
            ber, se = float(r["ber"]), float(r["ber_se"])
            cells.append((ber, (ber - th) / se))
        (b_ml, z_ml), (b_app, z_app) = cells
        if has_ml and not math.isnan(z_ml):
            ok_c &= abs(z_ml) <= 3.0
        print(f"{snr:>6}{th:>10.5f}{b_ml:>10.5f}{z_ml:>7.2f}{b_app:>10.5f}{z_app:>8.2f}"
              f"{ref:>11.5f}{(ref - th) / th:>+11.2%}")
    if not has_ml:
        print("Uyarı: no_pa_ml sonucu yok; (C) değerlendirilemedi.")
        ok_c = False

    syms = min(int(r["bits"]) for r in rows) // k
    print(f"\nSNR başına en az {syms:,} sembol. (* = belgede vurgulanan noktalar)")
    print(f"(A) belge kriteri ±%{args.tol * 100:.0f}       :", "GEÇTİ" if ok_a else "KALDI")
    print("(B) istatistiksel (95% GA)   :", "GEÇTİ" if not fails_b else f"{len(fails_b)} noktada sapma {fails_b}")
    print("(C) teori (no_pa_ml), |z|<=3 :", "GEÇTİ" if ok_c else "KALDI")
    sys.exit(0 if (ok_c and len(fails_b) <= 1) else 1)


if __name__ == "__main__":
    main()
