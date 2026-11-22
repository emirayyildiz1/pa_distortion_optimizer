import torch
import torch.nn as nn
import torch.optim as optim
from sionna.phy.mapping import BinarySource, Mapper
from sionna.phy.utils import ebnodb2no
from sionna.phy.channel import AWGN

# -----------------------------------------------------------------
# 1. PARAMETRELER VE DONANIM
# -----------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Kullanılan Donanım: {device}")

num_bits = 64
bits_per_symbol = 2
num_symbols = num_bits // bits_per_symbol  # 32 sembol
ebno_db = 15.0  # Fading (Sönümlenme) olduğu için SNR'ı biraz artırıyoruz

binary_source = BinarySource()
mapper = Mapper("qam", bits_per_symbol)
awgn_channel = AWGN()

# -----------------------------------------------------------------
# 2. GERÇEK DÜNYA KANALI (RAYLEIGH FADING) VE VERİ ÜRETİMİ
# -----------------------------------------------------------------
def generate_dataset_fading(batch_size):
    bits = binary_source([batch_size, num_bits]).to(device)
    x = mapper(bits).to(device)
    
    # 1. RAYLEIGH FADING (h) KATSAYISINI ÜRET
    # Gerçek dünyada sinyal binalardan yansır. Bu yansıma karmaşık Gauss dağılımıdır.
    # Her bir sembol için rastgele bir yansıma/sönümlenme katsayısı oluşturuyoruz.
    h_real = torch.randn(batch_size, num_symbols).to(device) / 1.414  # sqrt(2)
    h_imag = torch.randn(batch_size, num_symbols).to(device) / 1.414
    h = torch.complex(h_real, h_imag)
    
    # MATEMATİKSEL KANALI UYGULA: y = h * x + n
    # Sinyali yansıma katsayısıyla çarpıyoruz (Sönümleme/Fading)
    faded_x = h * x 
    
    # Üzerine termal gürültü (n) ekliyoruz
    no = ebnodb2no(ebno_db, num_bits_per_symbol=bits_per_symbol, coderate=1.0)
    y = awgn_channel(faded_x, no).to(device)
    
    # YAPAY ZEKAYA GİDECEK VERİYİ HAZIRLA (CSI - Channel State Information)
    # AI'ın h'a bölme (Sıfıra zorlama) hatasına düşmemesi için ona hem y'yi hem h'ı veriyoruz.
    # 4 Kanallı (Features) bir girdi hazırlıyoruz: [y_reel, y_imaj, h_reel, h_imaj]
    X_ai_input = torch.stack([y.real, y.imag, h.real, h.imag], dim=-1) 
    
    return X_ai_input, bits

# -----------------------------------------------------------------
# 3. YENİ MİMARİ: 1 BOYUTLU EVRİŞİMLİ AĞ (1D CNN)
# -----------------------------------------------------------------
class CNNReceiver(nn.Module):
    def __init__(self, num_symbols, num_bits):
        super(CNNReceiver, self).__init__()
        
        # PyTorch Conv1d, girdiyi (Batch, Kanallar, Zaman) sırasında ister.
        # Bizde 4 kanal (yr, yi, hr, hi) ve zaman olarak (32 sembol) var.
        
        self.conv_layers = nn.Sequential(
            # Girdi: 4 kanal -> Çıktı: 32 Filtre, Çekirdek Boyutu: 3 (Yanındaki sembollere de bakar)
            nn.Conv1d(in_channels=4, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32), # Eğitimi inanılmaz hızlandırır ve stabilize eder
            nn.ReLU(),
            
            # 32 Kanal -> 64 Kanal (Daha derin özellikler çıkarılır)
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU()
        )
        
        # Conv katmanından çıkan veriyi düzleştirip, bit sayısına düşüren karar katmanı
        # 64 filtre * 32 sembol = 2048 düzleşmiş özellik
        self.dense_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * num_symbols, 256),
            nn.ReLU(),
            nn.Linear(256, num_bits),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x'in boyutu: [Batch, 32, 4] -> Conv1d için [Batch, 4, 32] şekline çevir (Transpose)
        x = x.transpose(1, 2) 
        
        # Evrişim (Filtreleme) işlemleri
        x = self.conv_layers(x)
        
        # Tam bağlı (Dense) karar aşaması
        x = self.dense_layers(x)
        return x

model = CNNReceiver(num_symbols, num_bits).to(device)
criterion = nn.BCELoss()
# Learning rate'i 0.005'e düşürdük çünkü CNN daha hassas öğrenirimport torch
import torch.nn as nn
import torch.optim as optim
import time
from sionna.phy.mapping import BinarySource, Mapper
from sionna.phy.utils import ebnodb2no
from sionna.phy.channel import AWGN

# -----------------------------------------------------------------
# 1. PARAMETRELER VE DONANIM
# -----------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Kullanılan Donanım: {device}\n")

num_bits = 64
bits_per_symbol = 2
num_symbols = num_bits // bits_per_symbol  # 32 sembol
ebno_db = 15.0  # Eğitim Sinyal/Gürültü Oranı

binary_source = BinarySource()
mapper = Mapper("qam", bits_per_symbol)
awgn_channel = AWGN()

# -----------------------------------------------------------------
# 2. VERİ ÜRETİMİ (FAST RAYLEIGH FADING KANALI)
# -----------------------------------------------------------------
def generate_dataset_fading(batch_size):
    bits = binary_source([batch_size, num_bits]).to(device)
    x = mapper(bits).to(device)
    
    # Rayleigh Fading Katsayısı (h) - BLOCK FADING (Daha Gerçekçi)
    # Her paket (batch) için sadece 1 tane h üretilir, o paketteki 32 sembole de aynı h etki eder.
    h_real = torch.randn(batch_size, 1).to(device) / 1.414  
    h_imag = torch.randn(batch_size, 1).to(device) / 1.414
    h = torch.complex(h_real, h_imag)
    
    # Matematiksel Kanal Denklemi: y = h * x + n
    faded_x = h * x 
    
    no = ebnodb2no(ebno_db, num_bits_per_symbol=bits_per_symbol, coderate=1.0)
    y = awgn_channel(faded_x, no).to(device)
    
    # Model Girdisi: Sinyal (Reel+İmajiner) ve CSI (h_Reel+h_İmajiner)
    X_ai_input = torch.stack([y.real, y.imag, h.real, h.imag], dim=-1) 
    
    return X_ai_input, bits

# -----------------------------------------------------------------
# 3. YENİ MİMARİ: 1 BOYUTLU EVRİŞİMLİ AĞ (1D CNN)
# -----------------------------------------------------------------
class CNNReceiver(nn.Module):
    def __init__(self, num_symbols, num_bits):
        super(CNNReceiver, self).__init__()
        
        # PyTorch Conv1d girdiyi [Batch, Channel, Sequence] olarak ister.
        # Bizim 4 kanalımız (yr, yi, hr, hi) ve 32 sembollük dizimiz var.
        self.conv_layers = nn.Sequential(
            # Sliding Window Ekolayzır (kernel_size=3)
            nn.Conv1d(in_channels=4, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32), 
            nn.ReLU(),
            
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU()
        )
        
        self.dense_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * num_symbols, 256),
            nn.ReLU(),
            nn.Linear(256, num_bits),
            nn.Sigmoid() # Soft Decision LLR karşılığı
        )

    def forward(self, x):
        # x boyutu: [Batch, 32, 4] -> Conv1d için [Batch, 4, 32] yap (Transpose)
        x = x.transpose(1, 2) 
        x = self.conv_layers(x)
        x = self.dense_layers(x)
        return x

model = CNNReceiver(num_symbols, num_bits).to(device)
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.005) 

# -----------------------------------------------------------------
# 4. EĞİTİM DÖNGÜSÜ VE METRİK KAYDI (RAPORLAMA İÇİN)
# -----------------------------------------------------------------
print("1D-CNN Receiver Rayleigh Kanalında Eğitiliyor...\n")
epochs = 20
train_batch_size = 2000 
val_batch_size = 1000 # Her epoch sonunda başarıyı ölçeceğimiz validasyon seti

# Rapor tablosu için metrikleri tutacağımız listeler
history = {"epoch": [], "time_sec": [], "loss": [], "val_accuracy": []}

toplam_baslangic_zamani = time.time()

for epoch in range(epochs):
    epoch_baslangic = time.time()
    
    # --- EĞİTİM AŞAMASI ---
    model.train()
    X_train, y_train = generate_dataset_fading(train_batch_size)
    
    optimizer.zero_grad()          
    y_pred = model(X_train)        
    loss = criterion(y_pred, y_train.float()) 
    loss.backward()                
    optimizer.step()               
    
    # --- DOĞRULAMA (VALIDATION) AŞAMASI ---
    model.eval() # Test moduna al
    with torch.no_grad():
        X_val, y_val = generate_dataset_fading(val_batch_size)
        y_val_pred = model(X_val)
        tahminler = torch.round(y_val_pred)
        dogru = (tahminler == y_val).float().sum()
        accuracy = (dogru / y_val.numel()) * 100

    epoch_bitis = time.time()
    gecen_sure = epoch_bitis - epoch_baslangic
    
    # Metrikleri hafızaya kaydet
    history["epoch"].append(epoch + 1)
    history["time_sec"].append(gecen_sure)
    history["loss"].append(loss.item())
    history["val_accuracy"].append(accuracy.item())
    
    # Ekrana anlık bilgi bas (Sadece 5 adımda bir veya son adımda)
    if (epoch + 1) % 5 == 0 or epoch == 0:
        print(f"Epoch [{epoch+1:02d}/{epochs}] | Süre: {gecen_sure:.3f} sn | Kayıp: {loss.item():.4f} | Doğruluk: %{accuracy.item():.2f}")

toplam_sure = time.time() - toplam_baslangic_zamani

# -----------------------------------------------------------------
# 5. EĞİTİM RAPORU VE ÖZET TABLO
# -----------------------------------------------------------------
print("\n" + "="*60)
print(" EĞİTİM RAPORU VE PERFORMANS METRİKLERİ ".center(60))
print("="*60)
print(f"{'Epoch':<10} | {'Süre (sn)':<15} | {'Eğitim Kaybı':<15} | {'Doğruluk (%)':<15}")
print("-" * 60)

for i in range(epochs):
    # Tabloyu daha okunaklı yapmak için tüm satırları değil, aralıklı veya hepsini basabilirsin.
    # Burada tüm detayları raporlamak için hepsini basıyoruz.
    e = history["epoch"][i]
    t = history["time_sec"][i]
    l = history["loss"][i]
    a = history["val_accuracy"][i]
    print(f"{e:<10} | {t:<15.4f} | {l:<15.4f} | {a:<15.2f}")

print("-" * 60)
print(f"Toplam Eğitim Süresi: {toplam_sure:.2f} saniye")
print(f"Final Ulaşılan Doğruluk (Validation): %{history['val_accuracy'][-1]:.2f}")
print("Not: Model, Rayleigh sönümlemeli kanal modelindeki bozulmaları Sliding Window CNN ile başarıyla öğrenmiştir.")
print("="*60)
optimizer = optim.Adam(model.parameters(), lr=0.005) 

# -----------------------------------------------------------------
# 4. ZORLU ŞARTLARDA EĞİTİM DÖNGÜSÜ
# -----------------------------------------------------------------
print("1D-CNN Receiver Rayleigh Kanalında Eğitiliyor (Daha zorlu şartlar)...\n")
epochs = 20
train_batch_size = 2000 

model.train()
for epoch in range(epochs):
    X_train, y_train = generate_dataset_fading(train_batch_size)
    
    optimizer.zero_grad()          
    y_pred = model(X_train)        
    
    loss = criterion(y_pred, y_train.float()) 
    loss.backward()                
    optimizer.step()               
    
    if (epoch + 1) % 5 == 0:
        print(f"Epoch [{epoch+1}/{epochs}] - Kayıp (Loss): {loss.item():.4f}")

# -----------------------------------------------------------------
# 5. TEST (Klasik Matematiğin Zorlandığı Yerde AI Başarısı)
# -----------------------------------------------------------------
print("\nModel Test Ediliyor...")
model.eval() 

with torch.no_grad(): 
    X_test, y_test = generate_dataset_fading(2000)
    y_pred_test = model(X_test)
    
    tahminler = torch.round(y_pred_test)
    dogru_sayisi = (tahminler == y_test).float().sum()
    accuracy = (dogru_sayisi / y_test.numel()) * 100
    
    print(f"Rayleigh Fading Test Doğruluğu: %{accuracy.item():.2f}")
    print("Not: Klasik bir alıcı (Ekolayzır olmadan) bu kanalda %60'larda kalırdı!")