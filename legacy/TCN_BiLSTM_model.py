import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
import time
from sionna.phy.mapping import BinarySource, Mapper, Demapper
from sionna.phy.utils import ebnodb2no

# --- DONANIM VE YOL AYARLARI ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_YOLU = "crnn_pa_dynamic_best.pth"

# --- SİSTEM PARAMETRELERİ ---
bits_per_symbol = 4
num_symbols = 64
num_bits = num_symbols * bits_per_symbol
TEST_BATCH_SIZE = 20000 

binary_source = BinarySource()
mapper = Mapper("qam", bits_per_symbol)
demapper = Demapper("app", "qam", bits_per_symbol)

# --- VERİ VE BOZULMA FONKSİYONLARI ---
def apply_pa_distortion(x):
    c1, c3, c5 = 1.0 + 0.0j, -0.05 + 0.05j, -0.01 + 0.02j 
    return (c1 * x) + (c3 * torch.abs(x)**2 * x) + (c5 * torch.abs(x)**4 * x)

def generate_test_data(batch_size, snr_db):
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
    X_input = torch.stack([y.real, y.imag, h_expanded.real, h_expanded.imag], dim=1)
    
    return X_input, y, h, no, bits, x_ideal

# --- KLASİK ALICI ---
def classical_receiver(y, h, no):
    x_hat = y / h
    no_effective = no / (torch.abs(h)**2)
    llr = demapper(x_hat, no_effective)
    return (llr > 0).float()

# --- YAPAY ZEKA MİMARİSİ ---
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

if __name__ == "__main__":
    print("\n" + "="*50)
    print("🚀 SİSTEM BAŞARIM VE KALİTE RAPORU 🚀")
    print("="*50)

    # 1. MODEL YÜKLEME VE KARMAŞIKLIK ANALİZİ
    model = TCN_BiLSTM_Receiver().to(device)
    try:
        # weights_only=True eklendi (Güvenlik uyarısını susturmak için)
        model.load_state_dict(torch.load(MODEL_YOLU, map_location=device, weights_only=True))
        model.eval()
    except FileNotFoundError:
        print(f"HATA: '{MODEL_YOLU}' bulunamadı!")
        exit()
        
    toplam_parametre = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n[1] MODEL KARMAŞIKLIĞI:")
    print(f"    - Toplam Eğitilebilir Parametre: {toplam_parametre:,}")
    print(f"    - Mimari: TCN (Evrişim) + Çift Yönlü LSTM")

    # 2. HIZ VE GECİKME (LATENCY) TESTİ
    print(f"\n[2] ÇIKARIM HIZI (INFERENCE LATENCY) TESTİ:")
    HIZ_BATCH = 5000 
    X_hiz, y_hiz, h_hiz, no_hiz, bits_hiz, _ = generate_test_data(HIZ_BATCH, 20.0)
    

    with torch.no_grad():
        _ = classical_receiver(y_hiz, h_hiz, no_hiz)
        _ = (model(X_hiz) > 0.5).float()
        if torch.cuda.is_available(): torch.cuda.synchronize() # Ekran kartının işi bitirmesini bekle


    with torch.no_grad():
        basla_klasik = time.perf_counter()
        _ = classical_receiver(y_hiz, h_hiz, no_hiz)
        if torch.cuda.is_available(): torch.cuda.synchronize()
        sure_klasik = (time.perf_counter() - basla_klasik) * 1000 
        
        basla_yz = time.perf_counter()
        _ = (model(X_hiz) > 0.5).float()
        if torch.cuda.is_available(): torch.cuda.synchronize()
        sure_yz = (time.perf_counter() - basla_yz) * 1000
        
    print(f"    - Paket Boyutu: {HIZ_BATCH} sinyal (Yaklaşık 1.28 Milyon Bit)")
    print(f"    - Klasik Alıcı Çözüm Süresi: {sure_klasik:.2f} ms")
    print(f"    - Yapay Zeka Çözüm Süresi:   {sure_yz:.2f} ms")

    # 3. BER (HATA ORANI) TESTLERİ (PARÇALI ÇIKARIM İLE)
    snr_range = np.arange(0, 31, 5)
    ber_classical_list, ber_ai_list = [], []
    CHUNK_SIZE = 5000 # 4 GB VRAM'i koruyacak parça boyutu

    print(f"\n[3] SİNYAL-GÜRÜLTÜ (SNR) HATA ANALİZİ:")
    print(f"{'SNR (dB)':<10} | {'Klasik BER':<15} | {'CRNN BER':<15}")
    print("-" * 45)

    with torch.no_grad():
        for snr in snr_range:
            X_test, y_test, h_test, no_test, bits_test, x_ideal = generate_test_data(TEST_BATCH_SIZE, float(snr))
            
            if snr == 20: 
                y_plot = y_test.cpu().numpy().flatten()
                x_ideal_plot = x_ideal.cpu().numpy().flatten()
            
            preds_classical = classical_receiver(y_test, h_test, no_test)
            ber_classical = (preds_classical != bits_test).sum().float() / bits_test.numel()
            ber_classical_list.append(ber_classical.item())
            
            # YAPAY ZEKA İÇİN VRAM KORUMALI (PARÇALI) ÇIKARIM
            preds_ai_list = []
            for i in range(0, TEST_BATCH_SIZE, CHUNK_SIZE):
                X_chunk = X_test[i : i + CHUNK_SIZE]
                preds_chunk = (model(X_chunk) > 0.5).float()
                preds_ai_list.append(preds_chunk)
                
            # Parçaları geri birleştir ve hatayı hesapla
            preds_ai = torch.cat(preds_ai_list, dim=0)
            ber_ai = (preds_ai != bits_test).sum().float() / bits_test.numel()
            ber_ai_list.append(ber_ai.item())
            
            print(f"{snr:<10} | {ber_classical.item():<15.5f} | {ber_ai.item():<15.5f}")

    # --- 4. GÖRSELLEŞTİRME (İKİLİ GRAFİK) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    nokta_sayisi = min(2000, len(y_plot))
    ax1.scatter(y_plot[:nokta_sayisi].real, y_plot[:nokta_sayisi].imag, color='red', alpha=0.5, s=10, label='Bozulmuş Sinyal (PA + Fading)')
    ax1.scatter(x_ideal_plot[:nokta_sayisi].real, x_ideal_plot[:nokta_sayisi].imag, color='black', marker='x', s=50, label='Kusursuz İdeal Sinyal')
    ax1.set_title('16-QAM Sinyal Bozulması (20 dB)', fontweight='bold')
    ax1.set_xlabel('Reel (I)')
    ax1.set_ylabel('İmajiner (Q)')
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.6)
    
    ax2.semilogy(snr_range, ber_classical_list, marker='o', linestyle='-', color='red', linewidth=2, label='Klasik Alıcı (Zero-Forcing)')
    ax2.semilogy(snr_range, ber_ai_list, marker='s', linestyle='-', color='blue', linewidth=2, label='CRNN Yapay Zeka (Önerilen)')
    ax2.set_title('Non-Linear PA Etkisi Altında Hata Başarımı', fontweight='bold')
    ax2.set_xlabel('Sinyal Gürültü Oranı ($E_b/N_0$) [dB]')
    ax2.set_ylabel('Bit Hata Oranı (BER)')
    ax2.set_ylim([1e-5, 0.5]) 
    ax2.set_xlim([0, 30])
    ax2.grid(True, which="both", ls="--", alpha=0.7)
    ax2.legend()
    
    plt.tight_layout()
    print("\nRaporlama tamamlandı. Görseller çiziliyor...")
    plt.show()