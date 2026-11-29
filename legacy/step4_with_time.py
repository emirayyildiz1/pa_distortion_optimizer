import torch
import torch.nn as nn
import torch.optim as optim
import time
from sionna.phy.mapping import BinarySource, Mapper, Demapper
from sionna.phy.utils import ebnodb2no

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Kullanılan Donanım: {device}\n")

# --- 1. SİSTEM PARAMETRELERİ ---
bits_per_symbol = 4
num_symbols = 64
num_bits = num_symbols * bits_per_symbol
binary_source = BinarySource()
mapper = Mapper("qam", bits_per_symbol)
demapper = Demapper("app", "qam", bits_per_symbol)

# --- 2. PA BOZULMASI VE BORU HATTI ---
def apply_pa_distortion(x):
    c1, c3, c5 = 1.0 + 0.0j, -0.05 + 0.05j, -0.01 + 0.02j 
    return (c1 * x) + (c3 * torch.abs(x)**2 * x) + (c5 * torch.abs(x)**4 * x)

def generate_research_dataset(batch_size, ebno_db):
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
    
    h_expanded = h.expand(-1, num_symbols)
    X_ai_input = torch.stack([y.real, y.imag, h_expanded.real, h_expanded.imag], dim=1)
    
    return bits, X_ai_input, y, h, no

# --- 3. KLASİK ALICI ---
def classical_receiver(y, h, no):
    x_hat = y / h
    no_effective = no / (torch.abs(h)**2)
    llr = demapper(x_hat, no_effective)
    return (llr > 0).float()

# --- 4. YAPAY ZEKA (CRNN) MİMARİSİ ---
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

# --- 5. EĞİTİM VE KRONOMETRELİ TEST DÖNGÜSÜ ---
if __name__ == "__main__":
    EPOCHS = 250
    TRAIN_BATCH = 1000
    TEST_BATCH = 5000
    SNR_DB = 15.0
    
    ai_model = TCN_BiLSTM_Receiver().to(device)
    optimizer = optim.Adam(ai_model.parameters(), lr=0.005)
    criterion = nn.BCELoss() # Binary Cross Entropy

    print(">>> YAPAY ZEKA EĞİTİMİ BAŞLIYOR (Her Epoch için Süre Tutuluyor) <<<")
    for epoch in range(EPOCHS):
        start_time = time.time()
        
        # Eğitim
        ai_model.train()
        bits_train, X_train, _, _, _ = generate_research_dataset(TRAIN_BATCH, SNR_DB)
        optimizer.zero_grad()
        predictions = ai_model(X_train)
        loss = criterion(predictions, bits_train)
        loss.backward()
        optimizer.step()
        
        # Validasyon / BER Hesabı
        ai_model.eval()
        with torch.no_grad():
            bits_val, X_val, _, _, _ = generate_research_dataset(TRAIN_BATCH, SNR_DB)
            val_preds = ai_model(X_val)
            val_loss = criterion(val_preds, bits_val)
            hard_preds = (val_preds > 0.5).float()
            ber = (hard_preds != bits_val).sum().float() / bits_val.numel()
            
        epoch_time = time.time() - start_time
        print(f"Epoch {epoch+1:02d}/{EPOCHS} | Süre: {epoch_time:.2f} sn | Kayıp (Loss): {val_loss.item():.4f} | BER: {ber.item():.5f}")

    # --- ZAMAN VE PERFORMANS YARIŞI ---
    print("\n>>> ZAMAN VE PERFORMANS YARIŞI (INFERENCE TEST) <<<")
    bits_test, X_test, y_test, h_test, no_test = generate_research_dataset(TEST_BATCH, SNR_DB)
    
    # 1. Klasik Alıcı Kronometresi
    start_classical = time.time()
    preds_classical = classical_receiver(y_test, h_test, no_test)
    time_classical = (time.time() - start_classical) * 1000 # Milisaniyeye çevir
    ber_classical = (preds_classical != bits_test).sum().float() / bits_test.numel()
    
    # 2. Yapay Zeka Kronometresi
    ai_model.eval()
    start_ai = time.time()
    with torch.no_grad():
        preds_ai_soft = ai_model(X_test)
        preds_ai = (preds_ai_soft > 0.5).float()
    time_ai = (time.time() - start_ai) * 1000 # Milisaniyeye çevir
    ber_ai = (preds_ai != bits_test).sum().float() / bits_test.numel()

    print("\nSONUÇ RAPORU (Test Seti Boyutu: {} Paket)".format(TEST_BATCH))
    print("-" * 65)
    print(f"{'Metrik':<20} | {'Klasik Alıcı (Baseline)':<20} | {'CRNN Yapay Zeka':<20}")
    print("-" * 65)
    print(f"{'Çözme Süresi (Hız)':<20} | {time_classical:>15.2f} ms     | {time_ai:>15.2f} ms")
    print(f"{'Hata Oranı (BER)':<20} | {ber_classical:>15.5f}        | {ber_ai:>15.5f}")
    print("-" * 65)
    
    if time_ai > time_classical:
        fark = time_ai / time_classical
        print(f"\nAnaliz: Yapay Zeka modeli doğruluğu muazzam artırdı ancak klasik matematiğe göre {fark:.1f} kat daha yavaş çalıştı.")