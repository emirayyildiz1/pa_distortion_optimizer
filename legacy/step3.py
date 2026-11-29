import torch
from sionna.phy.mapping import BinarySource, Mapper, Demapper
from sionna.phy.utils import ebnodb2no

# Cihaz Seçimi
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Kullanılan Donanım: {device}\n")

# -----------------------------------------------------------------
# 1. SİSTEM PARAMETRELERİ VE SİONNA BLOKLARI
# -----------------------------------------------------------------
bits_per_symbol = 4      # 16-QAM (PA bozulmasını net görmek için)
num_symbols = 64         # Her pakette 64 radyo sembolü
num_bits = num_symbols * bits_per_symbol # Toplam 256 bit

binary_source = BinarySource()
mapper = Mapper("qam", bits_per_symbol)
demapper = Demapper("app", "qam", bits_per_symbol) # Klasik Alıcı Bloğu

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
    """
    Hem AI Eğitimi hem de Klasik Kıyaslama için gereken tüm tensörleri üretir.
    """
    # Dijital Veri ve Kusursuz Modülasyon
    bits = binary_source([batch_size, num_bits]).to(device)
    x_ideal = mapper(bits)
    
    # Kötü Donanımdan (PA) Geçiş
    x_pa = apply_pa_distortion(x_ideal)
    
    # Kanal: Block Rayleigh Fading (Binalardan Yansıma)
    h_real = torch.randn([batch_size, 1], device=device) / 1.414
    h_imag = torch.randn([batch_size, 1], device=device) / 1.414
    h = torch.complex(h_real, h_imag)
    y_faded = x_pa * h
    
    # Kanal: AWGN (Termal Gürültü)
    no = ebnodb2no(ebno_db, num_bits_per_symbol=bits_per_symbol, coderate=1.0)
    noise_real = torch.randn_like(y_faded.real) * torch.sqrt(no/2)
    noise_imag = torch.randn_like(y_faded.imag) * torch.sqrt(no/2)
    noise = torch.complex(noise_real, noise_imag)
    
    # Alınan Nihai Fiziksel Sinyal
    y = y_faded + noise
    
    # --- YAPAY ZEKA GİRİŞ FORMATI (TCN İÇİN) ---
    h_expanded = h.expand(-1, num_symbols)
    X_ai_input = torch.stack([
        y.real, 
        y.imag, 
        h_expanded.real, 
        h_expanded.imag
    ], dim=1) # Şekil: [Batch, 4 Channels, 64 Sequence Length]
    
    # Geriye AI matrisini ve Klasik Alıcı için ham fiziksel değerleri döndür
    return bits, X_ai_input, y, h, no

# -----------------------------------------------------------------
# 4. KLASİK MATEMATİKSEL ALICI (BASELINE)
# -----------------------------------------------------------------
def classical_receiver(y, h, no):
    """Mevcut cihazların kullandığı standart Zero-Forcing (ZF) Alıcısı"""
    # 1. Zero-Forcing Kanal Eşitlemesi (Sinyali yankıya bölerek düzeltme)
    x_hat = y / h
    
    # 2. Efektif Gürültü Hesabı (Sinyal h'a bölününce gürültü de artar)
    no_effective = no / (torch.abs(h)**2)
    
    # 3. Klasik Olasılık Hesabı (LLR)
    llr = demapper(x_hat, no_effective)
    
    # 4. Kesin Karar (Hard Decision: >0 ise 1, <0 ise 0)
    predicted_bits = (llr > 0).float()
    return predicted_bits

# -----------------------------------------------------------------
# 5. ANA ÇALIŞTIRMA VE TEST BLOĞU
# -----------------------------------------------------------------
if __name__ == "__main__":
    print("Simülasyon Verileri Üretiliyor...\n")
    
    TEST_BATCH_SIZE = 5000
    SNR_DB = 15.0 # 15 dB oldukça temiz bir hava şartını temsil eder
    
    # Fabrikadan verileri çekiyoruz
    bits_target, X_ai_input, y_raw, h_raw, no_val = generate_research_dataset(TEST_BATCH_SIZE, SNR_DB)
    
    print("--- BORU HATTI ÇIKTILARI (DATA PIPELINE) ---")
    print(f"Yapay Zeka Giriş Tensörü Şekli : {X_ai_input.shape}")
    print(f"Hedef (Target) Bitlerin Şekli  : {bits_target.shape}\n")
    
    print("--- KLASİK MATEMATİKSEL ALICI TESTİ (BASELINE) ---")
    # Klasik matematik algoritmasını çalıştır
    predicted_bits_classical = classical_receiver(y_raw, h_raw, no_val)
    
    # Hata Hesabı (Bit Error Rate - BER)
    hatali_bit_sayisi = (predicted_bits_classical != bits_target).sum().float()
    toplam_bit_sayisi = bits_target.numel()
    ber_classical = hatali_bit_sayisi / toplam_bit_sayisi
    
    print(f"Sinyal Gücü (SNR)      : {SNR_DB} dB")
    print(f"Toplam Test Edilen Bit : {toplam_bit_sayisi}")
    print(f"Klasik Alıcı Hatası    : {int(hatali_bit_sayisi.item())} bit")
    print(f"KLASİK ALICI BER SKORU : {ber_classical.item():.5f}\n")
    print("NOT: Temiz bir 15 dB kanalında BER skorunun 0'a çok yakın olması gerekirdi.")
    print("Ancak donanım (PA) bozulması nedeniyle klasik denklemler çuvalladı.")