import torch
import torch.nn as nn
import torch.optim as optim
from sionna.phy.mapping import BinarySource, Mapper
from sionna.phy.utils import ebnodb2no
import time

# --- DONANIM AYARLARI ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Eğitim Donanımı: {device}")

# --- PARAMETRELER ---
bits_per_symbol = 4
num_symbols = 64
num_bits = num_symbols * bits_per_symbol

# Eğitim için devasa veri yığınları
TRAIN_BATCH_SIZE = 20000 
VAL_BATCH_SIZE = 5000
EPOCHS = 750  # İsteğe bağlı olarak 1000'e çıkarabilirsin
SNR_DB = 15.0 # Eğitim sırasındaki sinyal kalitesi
LEARNING_RATE = 0.001

binary_source = BinarySource()
mapper = Mapper("qam", bits_per_symbol)

# --- SİONNA & PA BOZULMASI (DATA PIPELINE) ---
def apply_pa_distortion(x):
    c1 = 1.0 + 0.0j  
    c3 = -0.05 + 0.05j 
    c5 = -0.01 + 0.02j 
    return (c1 * x) + (c3 * torch.abs(x)**2 * x) + (c5 * torch.abs(x)**4 * x)

def generate_batch(batch_size):
    bits = binary_source([batch_size, num_bits]).to(device)
    x_ideal = mapper(bits)
    x_pa = apply_pa_distortion(x_ideal)
    
    h_real = torch.randn([batch_size, 1], device=device) / 1.414
    h_imag = torch.randn([batch_size, 1], device=device) / 1.414
    h = torch.complex(h_real, h_imag)
    y_faded = x_pa * h
    
    no = ebnodb2no(SNR_DB, num_bits_per_symbol=bits_per_symbol, coderate=1.0)
    noise_real = torch.randn_like(y_faded.real) * torch.sqrt(no/2)
    noise_imag = torch.randn_like(y_faded.imag) * torch.sqrt(no/2)
    noise = torch.complex(noise_real, noise_imag)
    
    y = y_faded + noise
    
    h_expanded = h.expand(-1, num_symbols)
    X_input = torch.stack([y.real, y.imag, h_expanded.real, h_expanded.imag], dim=1)
    
    return X_input, bits

# --- YAPAY ZEKA MİMARİSİ (CRNN) ---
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

# --- ANA EĞİTİM DÖNGÜSÜ (TRAINING LOOP) ---
if __name__ == "__main__":
    model = TCN_BiLSTM_Receiver().to(device)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.BCELoss()
    
    best_val_loss = float('inf') # En iyi modeli takip etmek için
    
    print("\n>>> DEVASA EĞİTİM BAŞLIYOR <<<")
    print(f"Toplam Epoch: {EPOCHS} | Batch Size: {TRAIN_BATCH_SIZE}")
    print("-" * 50)
    
    for epoch in range(EPOCHS):
        start_time = time.time()
        
        # 1. Eğitim Aşaması
        model.train()
        X_train, bits_train = generate_batch(TRAIN_BATCH_SIZE)
        
        optimizer.zero_grad()
        predictions = model(X_train)
        loss = criterion(predictions, bits_train)
        loss.backward()
        optimizer.step()
        
        # 2. Doğrulama (Validation) Aşaması
        model.eval()
        with torch.no_grad():
            X_val, bits_val = generate_batch(VAL_BATCH_SIZE)
            val_preds = model(X_val)
            val_loss = criterion(val_preds, bits_val)
            
            # BER Hesaplama (Bilgi amaçlı)
            hard_preds = (val_preds > 0.5).float()
            ber = (hard_preds != bits_val).sum().float() / bits_val.numel()
        
        epoch_time = time.time() - start_time
        
        # 3. Model Kaydetme Mantığı (Sadece en iyi modeli kaydet)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "crnn_pa_cozucu_best.pth")
            kayit_mesaji = "--> MODEL KAYDEDİLDİ!"
        else:
            kayit_mesaji = ""
            
        print(f"Epoch {epoch+1:03d}/{EPOCHS} | Süre: {epoch_time:.2f}s | Train Loss: {loss.item():.4f} | Val Loss: {val_loss.item():.4f} | BER: {ber.item():.5f} {kayit_mesaji}")

    print("\n>>> EĞİTİM TAMAMLANDI! En iyi model 'crnn_pa_cozucu_best.pth' olarak diske yazıldı. <<<")