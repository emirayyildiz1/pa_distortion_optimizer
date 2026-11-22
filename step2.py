import torch
from sionna.phy.mapping import BinarySource, Mapper
from sionna.phy.utils import ebnodb2no

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Araştırma Parametrelerimiz
bits_per_symbol = 4 # 16-QAM kullanıyoruz (Bozulmayı hissetmek için)
num_symbols = 64    # Her bir pakette (sekans) ardışık 64 radyo dalgası olacak
num_bits = num_symbols * bits_per_symbol # 256 bit

binary_source = BinarySource()
mapper = Mapper("qam", bits_per_symbol)

def apply_pa_distortion(x):
    """Adım 1'de yazdığımız Kötü Donanım (Polinom) Fonksiyonu"""
    c1 = 1.0 + 0.0j  
    c3 = -0.05 + 0.05j 
    c5 = -0.01 + 0.02j 
    return (c1 * x) + (c3 * torch.abs(x)**2 * x) + (c5 * torch.abs(x)**4 * x)

def generate_research_dataset(batch_size, ebno_db):
    """
    Sionna + PA Impairment + Fading Channel = AI Pipeline
    """
    # 1. Dijital Boyut (Gerçek Bitler - AI'ın bulmaya çalışacağı HEDEF)
    bits = binary_source([batch_size, num_bits]).to(device)
    
    # 2. Modülasyon (16-QAM Kusursuz Sinyal)
    x_ideal = mapper(bits)
    
    # 3. DONANIM BOZULMASI (Bizim eklediğimiz araştırma odak noktası)
    x_pa = apply_pa_distortion(x_ideal)
    
    # 4. KANAL: Block Rayleigh Fading (Binalardan Yansıma)
    # Her bir batch (paket) için 1 tane yansıma katsayısı üretiyoruz
    # Çünkü bir paket (64 sembol) saniyenin binde biri kadar sürer, hava/bina bu sürede değişmez.
    h_real = torch.randn([batch_size, 1], device=device) / 1.414
    h_imag = torch.randn([batch_size, 1], device=device) / 1.414
    h = torch.complex(h_real, h_imag)
    
    # Yansımayı (Sönümlenmeyi) sinyale uygula
    y_faded = x_pa * h
    
    # 5. KANAL: AWGN (Termal Gürültü)
    no = ebnodb2no(ebno_db, num_bits_per_symbol=bits_per_symbol, coderate=1.0)
    noise_real = torch.randn_like(y_faded.real) * torch.sqrt(no/2)
    noise_imag = torch.randn_like(y_faded.imag) * torch.sqrt(no/2)
    noise = torch.complex(noise_real, noise_imag)
    
    # Antene çarpan nihai bozuk ve gürültülü sinyal
    y = y_faded + noise
    
    # -----------------------------------------------------------------
    # 6. YAPAY ZEKA İÇİN VERİ ŞEKİLLENDİRME (FORMATTING)
    # -----------------------------------------------------------------
    # AI 64 sembollük sinyale bakarken, 'h' değerini her sembol için görebilmeli.
    # [Batch_Size, 1] olan 'h' matrisini, [Batch_Size, 64] boyutuna kopyalayarak genişletiyoruz.
    h_expanded = h.expand(-1, num_symbols)
    
    # 4 farklı kanalımızı (Reel ve İmajinerler) yanyana diziyoruz.
    # dim=1 parametresi, tensörün şeklini tam olarak TCN'in istediği gibi yapar:
    # SONUÇ ŞEKİL: [Batch_Size, 4 (Channels), 64 (Sequence Length)]
    X_ai_input = torch.stack([
        y.real, 
        y.imag, 
        h_expanded.real, 
        h_expanded.imag
    ], dim=1) 
    
    return X_ai_input, bits

# Fonksiyonu test edelim
X_train, y_train = generate_research_dataset(batch_size=10, ebno_db=15.0)
print(f"Yapay Zeka Giriş Tensörü Şekli (X): {X_train.shape}")
print(f"Yapay Zeka Çıkış Tensörü Şekli (Y): {y_train.shape}")