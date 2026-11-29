import torch
import matplotlib.pyplot as plt
from sionna.phy.mapping import BinarySource, Mapper

# Cihaz ayarı
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 16-QAM (Her sembol 4 bit taşır)
bits_per_symbol = 4
num_symbols = 2000 # Ekranda net görmek için 2000 sembol üretelim
num_bits = num_symbols * bits_per_symbol

binary_source = BinarySource()
mapper = Mapper("qam", bits_per_symbol)

# -----------------------------------------------------------------
# KÖTÜ DONANIM FONKSİYONU: POWER AMPLIFIER (PA) DISTORTION
# -----------------------------------------------------------------
def apply_pa_distortion(x):
    """
    Sinyali 3. ve 5. dereceden polinom ile bozar.
    """
    # İdeal kazanç (Doğrusal kısım)
    c1 = 1.0 + 0.0j  
    
    # 3. ve 5. Derece Bozulma Katsayıları (Bunlar donanımın ne kadar kötü olduğunu belirler)
    # Eksi (-) genlikler sinyali ezer, imajiner kısımlar (j) sinyalin fazını saptırır.
    c3 = -0.05 + 0.05j 
    c5 = -0.01 + 0.02j 
    
    # Tensörlerin genliğinin (mutlak değerinin) karesini ve 4. kuvvetini alıyoruz
    abs_x_sq = torch.abs(x)**2
    abs_x_4 = torch.abs(x)**4
    
    # Polinom denkleminin PyTorch karşılığı
    y_pa = (c1 * x) + (c3 * abs_x_sq * x) + (c5 * abs_x_4 * x)
    
    return y_pa

# -----------------------------------------------------------------
# SİMÜLASYON VE GÖRSELLEŞTİRME
# -----------------------------------------------------------------
# 1. İdeal sinyalleri üret (Kusursuz 16-QAM)
bits = binary_source([num_bits]).to(device)
x_ideal = mapper(bits)

# 2. Sinyalleri bozuk yükselteçten geçir
x_distorted = apply_pa_distortion(x_ideal)

# Tensörleri çizim için CPU'ya ve Numpy formatına alıyoruz
x_ideal_np = x_ideal.cpu().numpy()
x_distorted_np = x_distorted.cpu().numpy()

# Grafik Çizimi
plt.figure(figsize=(8, 8))

# Orijinal kusursuz noktaları mavi ile çiz
plt.scatter(x_ideal_np.real, x_ideal_np.imag, c='blue', label='İdeal 16-QAM', alpha=0.5, s=30)

# Yükselteçten çıkıp bozulmuş noktaları kırmızı ile çiz
plt.scatter(x_distorted_np.real, x_distorted_np.imag, c='red', label='PA Çıkışı (Bozuk Sinyal)', alpha=0.7, s=30)

plt.axhline(0, color='black', linewidth=0.5)
plt.axvline(0, color='black', linewidth=0.5)
plt.grid(color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
plt.title("Power Amplifier (PA) Non-Linearity Etkisi")
plt.xlabel("Reel (I)")
plt.ylabel("İmajiner (Q)")
plt.legend()
plt.axis('equal') # Eksenleri eşit oranda tut ki dönmeyi doğru görelim
plt.show()