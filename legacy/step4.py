import torch
import torch.nn as nn
from sionna.phy.mapping import BinarySource, Mapper, Demapper
from sionna.phy.utils import ebnodb2no

# Cihaz Seçimi
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Kullanılan Donanım: {device}\n")

# -----------------------------------------------------------------
# 1. SİSTEM PARAMETRELERİ VE SİONNA BLOKLARI
# -----------------------------------------------------------------
bits_per_symbol = 4      # 16-QAM
num_symbols = 64         # Her pakette 64 radyo sembolü
num_bits = num_symbols * bits_per_symbol # Toplam 256 bit

binary_source = BinarySource()
mapper = Mapper("qam", bits_per_symbol)
demapper = Demapper("app", "qam", bits_per_symbol) 

# -----------------------------------------------------------------
# 2. DONANIM KUSURU: POWER AMPLIFIER (PA) BOZULMASI
# -----------------------------------------------------------------
def apply_pa_distortion(x):
    """Sinyalin genliğini ezen ve fazını büken polinom modeli"""
    c1 = 1.0 + 0.0j  
    c3 = -0.05 + 0.05j 
    c5 = -0.01 + 0.02j 
    return (c1 * x) + (c3 * torch.abs(x)**2 * x) + (c5 * torch.abs(x)**4 * x)

# -----------------------------------------------------------------
# 3. BİRLEŞİK VERİ BORU HATTI (DATA PIPELINE)
# -----------------------------------------------------------------
def generate_research_dataset(batch_size, ebno_db):
    """Hem AI Eğitimi hem de Klasik Kıyaslama için tensörleri üretir."""
    bits = binary_source([batch_size, num_bits]).to(device)
    x_ideal = mapper(bits)
    
    x_pa = apply_pa_distortion(x_ideal)
    
    h_real = torch.randn([batch_size, 1], device=device) / 1.414
    h_imag = torch.randn([batch_size, 1], device=device) / 1.414
    h = torch.complex(h_real, h_imag)
    y_faded = x_pa * h
    
    no = ebnodb2no(ebno_db, num_bits_per_symbol=bits_per_symbol, coderate=1.0)
    noise_real = torch.randn_like(y_faded.real) * torch.sqrt(no/2)
    noise_imag = torch.randn_like(y_faded.imag) * torch.sqrt(no/2)
    noise = torch.complex(noise_real, noise_imag)
    
    y = y_faded + noise
    
    # --- YAPAY ZEKA GİRİŞ FORMATI ---
    h_expanded = h.expand(-1, num_symbols)
    X_ai_input = torch.stack([
        y.real, 
        y.imag, 
        h_expanded.real, 
        h_expanded.imag
    ], dim=1) # Şekil: [Batch, 4, 64]
    
    return bits, X_ai_input, y, h, no

# -----------------------------------------------------------------
# 4. KLASİK MATEMATİKSEL ALICI (BASELINE)
# -----------------------------------------------------------------
def classical_receiver(y, h, no):
    """Standart Zero-Forcing (ZF) Alıcısı"""
    x_hat = y / h
    no_effective = no / (torch.abs(h)**2)
    llr = demapper(x_hat, no_effective) # PyTorch syntax düzeltmesi
    predicted_bits = (llr > 0).float()
    return predicted_bits

# -----------------------------------------------------------------
# 5. YAPAY ZEKA MİMARİSİ: TCN + Bi-LSTM (CRNN)
# -----------------------------------------------------------------
class TCN_BiLSTM_Receiver(nn.Module):
    def __init__(self, in_channels=4, num_symbols=64, bits_per_symbol=4):
        super(TCN_BiLSTM_Receiver, self).__init__()
        
        self.num_symbols = num_symbols
        self.bits_per_symbol = bits_per_symbol
        
        # Yerel Bozulmaları Çıkar (TCN)
        self.tcn = nn.Sequential(
            nn.Conv1d(in_channels=in_channels, out_channels=32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU()
        )
        
        # Hafıza Etkisini Çöz (Bi-LSTM)
        self.bilstm = nn.LSTM(
            input_size=64,      
            hidden_size=64,     
            num_layers=1,       
            batch_first=True,   
            bidirectional=True  
        )
        
        # 128 (64*2) özelliği 4 bite daralt
        self.fc = nn.Linear(128, bits_per_symbol)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        tcn_out = self.tcn(x)                  # [Batch, 64, Seq]
        lstm_in = tcn_out.permute(0, 2, 1)     # [Batch, Seq, 64]
        lstm_out, _ = self.bilstm(lstm_in)     # [Batch, Seq, 128]
        out = self.fc(lstm_out)                # [Batch, Seq, 4]
        out = self.sigmoid(out)                # Olasılığa çevir
        out = out.view(out.size(0), -1)        # [Batch, Seq*4] (Hedef 256 bite düzleştir)
        return out

# -----------------------------------------------------------------
# 6. ENTEGRASYON VE ÇALIŞTIRMA TESTİ
# -----------------------------------------------------------------
if __name__ == "__main__":
    TEST_BATCH_SIZE = 5000
    SNR_DB = 15.0 
    
    print("1. Veriler Üretiliyor...")
    bits_target, X_ai_input, y_raw, h_raw, no_val = generate_research_dataset(TEST_BATCH_SIZE, SNR_DB)
    
    print("\n2. Klasik Alıcı Test Ediliyor...")
    predicted_bits_classical = classical_receiver(y_raw, h_raw, no_val)
    ber_classical = (predicted_bits_classical != bits_target).sum().float() / bits_target.numel()
    print(f"KLASİK ALICI BER SKORU : {ber_classical.item():.5f}")
    
    print("\n3. Yapay Zeka Mimarisi Başlatılıyor...")
    ai_model = TCN_BiLSTM_Receiver().to(device)
    
    # AI Forward Pass Testi (Hata verip vermediğini kontrol et)
    # Girdi tensörünü modelin bulunduğu cihaza alalım
    X_ai_input = X_ai_input.to(device)
    
    with torch.no_grad(): # Sadece test ediyoruz, öğrenme yok
        ai_predictions = ai_model(X_ai_input)
    
    print(f"AI Çıkış Tensörü Şekli : {ai_predictions.shape}")
    print(f"Hedef Tensör Şekli     : {bits_target.shape}")
    
    if ai_predictions.shape == bits_target.shape:
        print("\n>>> BAŞARILI: Veri Boru Hattı ve Hibrit AI Mimarisi Kusursuz Entegre Edildi! Eğitime Geçilebilir. ")
    else:
        print("\n>>> HATA: Boyut uyuşmazlığı var!  ")