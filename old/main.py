import torch
import torch.nn as nn
import torch.optim as optim

# Artık TensorFlow importları tamamen tarih oldu!
from sionna.phy.utils import ebnodb2no
from sionna.phy.mapping import Mapper,BinarySource
from sionna.phy.channel import AWGN

# -----------------------------------------------------------------
# 1. CİHAZ (DEVICE) SEÇİMİ VE PARAMETRELER
# -----------------------------------------------------------------
# Bilgisayarında ekran kartı (CUDA) ayarlıysa onu, yoksa işlemciyi (CPU) kullanır.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Kullanılan Donanım (Device): {device}\n")

num_bits = 64
bits_per_symbol = 2
ebno_db = 10.0 

# Sionna Haberleşme Blokları
binary_source = BinarySource()
mapper = Mapper("qam", bits_per_symbol)
awgn_channel = AWGN()

# -----------------------------------------------------------------
# 2. VERİ ÜRETİM FONKSİYONU (PyTorch Tensors)
# -----------------------------------------------------------------
def generate_dataset(batch_size):
    # Orijinal bitleri üret (Sionna direkt torch.Tensor döndürür)
    bits = binary_source([batch_size, num_bits]).to(device)
    
    # Modülasyon (torch.complex64 türünde fiziksel radyo sinyalleri oluşur)
    x = mapper(bits)
    
    # Gürültü ekle (AWGN)
    no = ebnodb2no(ebno_db, num_bits_per_symbol=bits_per_symbol, coderate=1.0)
    y = awgn_channel(x, no) 
    
    # Yapay Zeka için Karmaşık sayıyı Reel (I) ve İmajiner (Q) olarak ayır
    y_real = y.real
    y_imag = y.imag
    
    # Son boyutta birleştir: [batch_size, 32 sembol, 2 kanal]
    X_ai_input = torch.stack([y_real, y_imag], dim=-1) 
    
    return X_ai_input, bits

# -----------------------------------------------------------------
# 3. YAPAY SİNİR AĞI MİMARİSİ (PyTorch Modeli)
# -----------------------------------------------------------------
class NeuralReceiver(nn.Module):
    def __init__(self, num_symbols, num_bits):
        super(NeuralReceiver, self).__init__()
        
        # 32 sembol * 2 (Reel+İmajiner koordinatlar) = 64 Girdi
        input_dim = num_symbols * 2
        
        # Keras'taki modelimizin birebir PyTorch karşılığı
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, 128),
            nn.ReLU(),            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_bits),
            nn.Sigmoid() # İkili sınıflandırma (her bit için 0 veya 1 olasılığı)
        )

    def forward(self, x):
        return self.network(x)

# Modeli oluştur ve seçilen cihaza (GPU/CPU) gönder
num_symbols = num_bits // bits_per_symbol
model = NeuralReceiver(num_symbols, num_bits).to(device)

# Hata fonksiyonu (Loss) ve Optimizatör
criterion = nn.BCELoss() # Binary Cross Entropy
optimizer = optim.Adam(model.parameters(), lr=0.01)

# -----------------------------------------------------------------
# 4. EĞİTİM DÖNGÜSÜ (PyTorch TRAINING LOOP)
# -----------------------------------------------------------------
print("Yapay Zeka Modeli Eğitiliyor...")
epochs = 20
train_batch_size = 2000 # Her epoch'ta 2000'lik dev paketler kullanıyoruz

model.train() # Modeli eğitim moduna al
for epoch in range(epochs):
    # Keras'taki .fit() metodunun arka planda yaptığı şeylerin aynısını manuel yazıyoruz:
    
    X_train, y_train = generate_dataset(train_batch_size) # Veri üret
    
    optimizer.zero_grad()          # 1. Eski hesaplamaları (gradientleri) temizle
    y_pred = model(X_train)        # 2. İleri besleme (Tahmin yap)
    
    # PyTorch tip (type) konusunda katıdır. bits tensörünü float'a çeviriyoruz.
    loss = criterion(y_pred, y_train.float()) 
    
    loss.backward()                # 3. Hatayı hesapla ve geriye yay (Backprop)
    optimizer.step()               # 4. Ağırlıkları güncelle
    
    # Sadece her 5 adımda bir ekrana yazdır (Terminal kirlenmesin)
    if (epoch + 1) % 5 == 0:
        print(f"Epoch [{epoch+1}/{epochs}] - Kayıp (Loss): {loss.item():.4f}")

# -----------------------------------------------------------------
# 5. TEST VE DEĞERLENDİRME
# -----------------------------------------------------------------
print("\nModel Test Ediliyor...")
model.eval() # Test moduna al (ağın artık yeni bir şey öğrenmesini durdurur)

with torch.no_grad(): # Test sırasında gradient hesaplanmaz (hızı ve belleği mükemmel optimize eder)
    X_test, y_test = generate_dataset(1000)
    y_pred_test = model(X_test)
    
    # 0.5 olasılık eşiğine göre tahminleri 0 veya 1'e yuvarla
    tahminler = torch.round(y_pred_test)
    
    # Tahminlerin kaç tanesi gerçek bitlerle eşleşiyor?
    dogru_sayisi = (tahminler == y_test).float().sum()
    toplam_bit = y_test.numel() # Tensor içindeki toplam eleman sayısı
    accuracy = (dogru_sayisi / toplam_bit) * 100
    
    print(f"Test Doğruluğu (Accuracy): %{accuracy.item():.2f}")