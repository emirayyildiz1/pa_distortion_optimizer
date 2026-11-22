import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
import time
from sionna.phy.mapping import BinarySource, Mapper, Demapper
from sionna.phy.utils import ebnodb2no

# --- DONANIM VE YOL AYARLARI ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BILSTM_MODEL_YOLU = "crnn_pa_dynamic_best.pth" 
HIBRIT_MODEL_YOLU = "hybrid_tcn_best.pth"      

# --- SİSTEM PARAMETRELERİ ---
bits_per_symbol = 4
num_symbols = 64
num_bits = num_symbols * bits_per_symbol
TEST_BATCH_SIZE = 20000 
CHUNK_SIZE = 5000 

binary_source = BinarySource()
mapper = Mapper("qam", bits_per_symbol)
demapper = Demapper("app", "qam", bits_per_symbol)

# --- VERİ BORU HATTI ---
def apply_pa_distortion(x):
    c1, c3, c5 = 1.0 + 0.0j, -0.05 + 0.05j, -0.01 + 0.02j 
    return (c1 * x) + (c3 * torch.abs(x)**2 * x) + (c5 * torch.abs(x)**4 * x)

def generate_shared_test_data(batch_size, snr_db):
    bits = binary_source([batch_size, num_bits]).to(device)
    x_ideal = mapper(bits)
    x_pa = apply_pa_distortion(x_ideal)
    
    h_real = torch.randn([batch_size, 1], device=device) / 1.414
    h_imag = torch.randn([batch_size, 1], device=device) / 1.414
    h = torch.complex(h_real, h_imag)
    y_faded = x_pa * h
    
    no = ebnodb2no(snr_db, num_bits_per_symbol=bits_per_symbol, coderate=1.0)
    noise_real = torch.randn_like(y_faded.real) * torch.sqrt(no/2)
    noise_imag = torch.randn_like(y_faded.imag) * torch.sqrt(no/2)
    noise = torch.complex(noise_real, noise_imag)
    y = y_faded + noise
    
    h_expanded = h.expand(-1, num_symbols)
    X_bilstm = torch.stack([y.real, y.imag, h_expanded.real, h_expanded.imag], dim=1)
    
    x_hat = y / h
    X_hybrid = torch.stack([x_hat.real, x_hat.imag], dim=1)
    
    return y, h, no, bits, X_bilstm, X_hybrid

# --- MİMARİLER ---
def classical_receiver(y, h, no):
    x_hat = y / h
    no_effective = no / (torch.abs(h)**2)
    llr = demapper(x_hat, no_effective)
    return (llr > 0).float()

class TCN_BiLSTM_Receiver(nn.Module):
    def __init__(self):
        super(TCN_BiLSTM_Receiver, self).__init__()
        self.tcn = nn.Sequential(
            nn.Conv1d(4, 32, kernel_size=5, padding=2), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=5, padding=2), nn.BatchNorm1d(64), nn.ReLU()
        )
        self.bilstm = nn.LSTM(input_size=64, hidden_size=64, num_layers=1, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(128, 4)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        tcn_out = self.tcn(x)
        lstm_in = tcn_out.permute(0, 2, 1)
        lstm_out, _ = self.bilstm(lstm_in)
        out = self.sigmoid(self.fc(lstm_out))
        return out.view(out.size(0), -1)

class Hybrid_TCN_Receiver(nn.Module):
    def __init__(self):
        super(Hybrid_TCN_Receiver, self).__init__()
        self.tcn = nn.Sequential(
            nn.Conv1d(2, 32, kernel_size=7, padding=3), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=7, padding=3), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=7, padding=3), nn.BatchNorm1d(128), nn.ReLU()
        )
        self.fc = nn.Linear(128, 4) 
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        tcn_out = self.tcn(x) 
        out = tcn_out.permute(0, 2, 1) 
        out = self.sigmoid(self.fc(out)) 
        return out.view(out.size(0), -1)

if __name__ == "__main__":
    print("\n" + "="*75)
    print("🚀 ÜÇLÜ SİSTEM EVRİMİ: BAŞARIM VE KIYASLAMA RAPORU 🚀")
    print("="*75)

    model_bilstm = TCN_BiLSTM_Receiver().to(device)
    model_hybrid = Hybrid_TCN_Receiver().to(device)
    
    try:
        model_bilstm.load_state_dict(torch.load(BILSTM_MODEL_YOLU, map_location=device, weights_only=True))
        model_hybrid.load_state_dict(torch.load(HIBRIT_MODEL_YOLU, map_location=device, weights_only=True))
        model_bilstm.eval()
        model_hybrid.eval()
    except FileNotFoundError as e:
        print(f"\n[!] HATA: Model dosyalarından biri bulunamadı. Lütfen dosya isimlerini kontrol et.\nDetay: {e}")
        exit()

    # --- 1. PARAMETRE ANALİZİ (KONSOL TABLOSU) ---
    param_bilstm = sum(p.numel() for p in model_bilstm.parameters() if p.requires_grad)
    param_hybrid = sum(p.numel() for p in model_hybrid.parameters() if p.requires_grad)

    print("\n[1] MİMARİ KARMAŞIKLIK (PARAMETRE SAYILARI)")
    print("+" + "-"*35 + "+" + "-"*20 + "+")
    print(f"| {'Mimari / Yöntem':<33} | {'Parametre Sayısı':<18} |")
    print("+" + "-"*35 + "+" + "-"*20 + "+")
    print(f"| {'Klasik Zero-Forcing (Matematiksel)':<33} | {'0 (Parametresiz)':<18} |")
    print(f"| {'İlk Aşama: TCN-BiLSTM':<33} | {param_bilstm:<18,} |")
    print(f"| {'Son Aşama: Hibrit TCN (Önerilen)':<33} | {param_hybrid:<18,} |")
    print("+" + "-"*35 + "+" + "-"*20 + "+")

    # --- 2. GECİKME TESTİ (KONSOL TABLOSU) ---
    HIZ_BATCH = 5000 
    y_hiz, h_hiz, no_hiz, bits_hiz, X_bilstm_hiz, X_hybrid_hiz = generate_shared_test_data(HIZ_BATCH, 20.0)
    
    with torch.no_grad():
        _ = classical_receiver(y_hiz, h_hiz, no_hiz)
        _ = (model_bilstm(X_bilstm_hiz) > 0.5).float()
        if torch.cuda.is_available(): torch.cuda.synchronize() 

    with torch.no_grad():
        _ = classical_receiver(y_hiz, h_hiz, no_hiz)
        _ = (model_hybrid(X_hybrid_hiz) > 0.5).float()
        if torch.cuda.is_available(): torch.cuda.synchronize() 

    with torch.no_grad():
        t0 = time.perf_counter()
        _ = classical_receiver(y_hiz, h_hiz, no_hiz)
        if torch.cuda.is_available(): torch.cuda.synchronize()
        sure_klasik = (time.perf_counter() - t0) * 1000 
        
        t0 = time.perf_counter()
        _ = (model_bilstm(X_bilstm_hiz) > 0.5).float()
        if torch.cuda.is_available(): torch.cuda.synchronize()
        sure_bilstm = (time.perf_counter() - t0) * 1000
        
        t0 = time.perf_counter()
        _ = (model_hybrid(X_hybrid_hiz) > 0.5).float()
        if torch.cuda.is_available(): torch.cuda.synchronize()
        sure_hybrid = (time.perf_counter() - t0) * 1000

    print(f"\n[2] ÇIKARIM HIZI / GECİKME (Paket Boyutu: {HIZ_BATCH} Sinyal)")
    print("+" + "-"*35 + "+" + "-"*20 + "+")
    print(f"| {'Mimari / Yöntem':<33} | {'Çözüm Süresi (ms)':<18} |")
    print("+" + "-"*35 + "+" + "-"*20 + "+")
    print(f"| {'Klasik Zero-Forcing (Baseline)':<33} | {sure_klasik:<18.2f} |")
    print(f"| {'İlk Aşama: TCN-BiLSTM (Darboğaz)':<33} | {sure_bilstm:<18.2f} |")
    print(f"| {'Son Aşama: Hibrit TCN (Optimize)':<33} | {sure_hybrid:<18.2f} |")
    print("+" + "-"*35 + "+" + "-"*20 + "+")

    # --- 3. BER TESTİ (KONSOL TABLOSU) ---
    snr_range = np.arange(0, 31, 5)
    ber_klasik_list, ber_bilstm_list, ber_hybrid_list = [], [], []

    print("\n[3] HATA ORANI (BER) PERFORMANS TABLOSU")
    print("+" + "-"*10 + "+" + "-"*20 + "+" + "-"*20 + "+" + "-"*20 + "+")
    print(f"| {'SNR (dB)':<8} | {'Klasik Yöntem':<18} | {'TCN-BiLSTM':<18} | {'Hibrit TCN (Öneri)':<18} |")
    print("+" + "-"*10 + "+" + "-"*20 + "+" + "-"*20 + "+" + "-"*20 + "+")

    with torch.no_grad():
        for snr in snr_range:
            y_t, h_t, no_t, bits_t, X_bilstm_t, X_hybrid_t = generate_shared_test_data(TEST_BATCH_SIZE, float(snr))
            
            preds_k = classical_receiver(y_t, h_t, no_t)
            ber_k = (preds_k != bits_t).sum().float() / bits_t.numel()
            ber_klasik_list.append(ber_k.item())
            
            preds_b_list = []
            for i in range(0, TEST_BATCH_SIZE, CHUNK_SIZE):
                preds_b_list.append((model_bilstm(X_bilstm_t[i:i+CHUNK_SIZE]) > 0.5).float())
            ber_b = (torch.cat(preds_b_list) != bits_t).sum().float() / bits_t.numel()
            ber_bilstm_list.append(ber_b.item())
            
            preds_h_list = []
            for i in range(0, TEST_BATCH_SIZE, CHUNK_SIZE):
                preds_h_list.append((model_hybrid(X_hybrid_t[i:i+CHUNK_SIZE]) > 0.5).float())
            ber_h = (torch.cat(preds_h_list) != bits_t).sum().float() / bits_t.numel()
            ber_hybrid_list.append(ber_h.item())
            
            print(f"| {snr:<8} | {ber_k.item():<18.5f} | {ber_b.item():<18.5f} | {ber_h.item():<18.5f} |")
    print("+" + "-"*10 + "+" + "-"*20 + "+" + "-"*20 + "+" + "-"*20 + "+")


   # --- 4. GÖRSELLEŞTİRME (AYRI PENCERELERDE SIRALI GÖSTERİM) ---
    print("\nGrafikler sırayla ekrana getiriliyor (Sonrakine geçmek için açık olan grafiği kapatın)...")

    # --- 1. GRAFİK: Parametreler ---
    plt.figure(figsize=(8, 6))
    models_param = ['TCN-BiLSTM', 'Hibrit TCN']
    params = [param_bilstm, param_hybrid]
    bars1 = plt.bar(models_param, params, color=['orange', 'blue'], edgecolor='black')
    plt.title('Model Karmaşıklığı (Hafifletme)', fontweight='bold', fontsize=12)
    plt.ylabel('Eğitilebilir Parametre Sayısı')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Çubukların üzerine değerleri yazdır
    for bar in bars1:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 500, f"{int(yval):,}", ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.show() # Kodu bekletir, pencere kapanınca alt satıra geçer

    # --- 2. GRAFİK: Gecikme (Latency) ---
    plt.figure(figsize=(8, 6))
    models_lat = ['Klasik Z.F.', 'TCN-BiLSTM', 'Hibrit TCN']
    lats = [sure_klasik, sure_bilstm, sure_hybrid]
    bars2 = plt.bar(models_lat, lats, color=['gray', 'orange', 'blue'], edgecolor='black')
    plt.title('Çıkarım Gecikmesi (Hız Optimizasyonu)', fontweight='bold', fontsize=12)
    plt.ylabel('İşlem Süresi (ms)')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Çubukların üzerine değerleri yazdır
    for bar in bars2:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 2, f"{yval:.1f} ms", ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.show()

    # --- 3. GRAFİK: BER Şelale Grafiği ---
    plt.figure(figsize=(10, 7))
    plt.semilogy(snr_range, ber_klasik_list, marker='o', linestyle='-', color='gray', linewidth=2.5, label='Klasik Zero-Forcing (Matematiksel Baseline)')
    plt.semilogy(snr_range, ber_bilstm_list, marker='^', linestyle='--', color='orange', linewidth=2, label='TCN-BiLSTM (Ağır & Aşırı Uyuma Yatkın)')
    plt.semilogy(snr_range, ber_hybrid_list, marker='s', linestyle='-', color='blue', linewidth=3, label='Hibrit TCN (Önerilen Hızlı & Kesin Çözüm)')
    
    plt.title('Mimari Optimizasyonun Hata Oranına (BER) Etkisi', fontweight='bold', fontsize=14)
    plt.xlabel('Sinyal Gürültü Oranı ($E_b/N_0$) [dB]', fontsize=12)
    plt.ylabel('Bit Hata Oranı (BER)', fontsize=12)
    plt.ylim([1e-5, 0.5]) 
    plt.xlim([0, 30])
    plt.grid(True, which="both", ls="--", alpha=0.7)
    plt.legend(fontsize=12, loc='lower left')
    
    plt.tight_layout()
    plt.show()
    
    print("\nTüm testler ve görselleştirmeler tamamlandı!")

    # --- 4. GRAFİK: TAKIMYILDIZI (CONSTELLATION) GRAFİĞİ (20 dB) ---
    print("Takımyıldızı grafiği çiziliyor...")
    plt.figure(figsize=(8, 8))
    
    # Sadece bu grafik için 20 dB'lik ufak bir örneklem üretiyoruz
    y_const, h_const, no_const, bits_const, _, _ = generate_shared_test_data(2000, 20.0)
    
    # İdeal sinyali bits verisinden geri elde ediyoruz
    with torch.no_grad():
        x_ideal_const = mapper(bits_const).cpu().numpy().flatten()
    
    y_const_plot = y_const.cpu().numpy().flatten()
    
    nokta_sayisi = min(2000, len(y_const_plot))
    plt.scatter(y_const_plot[:nokta_sayisi].real, y_const_plot[:nokta_sayisi].imag, color='red', alpha=0.5, s=15, label='Bozulmuş Sinyal (PA + Fading)')
    plt.scatter(x_ideal_const[:nokta_sayisi].real, x_ideal_const[:nokta_sayisi].imag, color='black', marker='x', s=60, linewidths=2, label='Kusursuz İdeal Sinyal')
    
    plt.title('16-QAM Sinyal Bozulması (20 dB SNR)', fontweight='bold', fontsize=14)
    plt.xlabel('Reel (I)', fontsize=12)
    plt.ylabel('İmajiner (Q)', fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.axis('equal') 
    plt.tight_layout()
    plt.show()