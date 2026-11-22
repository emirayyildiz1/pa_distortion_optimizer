import torch
import torch.nn as nn

class TCN_BiLSTM_Receiver(nn.Module):
    def __init__(self, in_channels=4, num_symbols=64, bits_per_symbol=4):
        super(TCN_BiLSTM_Receiver, self).__init__()
        
        self.num_symbols = num_symbols
        self.bits_per_symbol = bits_per_symbol
        
        # ---------------------------------------------------------
        # 1. TCN BLOĞU (Yerel Özellik ve Bozulma Çıkarıcı)
        # ---------------------------------------------------------
        # kernel_size=5 ile komşu sembollerdeki anlık ezilmeleri yakalar.
        self.tcn = nn.Sequential(
            nn.Conv1d(in_channels=in_channels, out_channels=32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU()
        )
        
        # ---------------------------------------------------------
        # 2. Bi-LSTM BLOĞU (Uzun Vadeli Hafıza Etkisi Çözücü)
        # ---------------------------------------------------------
        # TCN'den çıkan 64 özellikli veriyi zaman ekseninde çift yönlü okur.
        self.bilstm = nn.LSTM(
            input_size=64,      # TCN'den gelen kanal sayısı
            hidden_size=64,     # LSTM'in iç hafıza kapasitesi
            num_layers=1,       # İşlem yükünü hafif tutmak için tek katman
            batch_first=True,   # PyTorch'a Batch boyutunun ilk sırada olduğunu söyler
            bidirectional=True  # Hem geçmişten geleceğe, hem gelecekten geçmişe okur
        )
        
        # ---------------------------------------------------------
        # 3. KARAR BLOĞU VE OLASILIK
        # ---------------------------------------------------------
        # Bi-LSTM çift yönlü olduğu için çıkış boyutu: hidden_size * 2 = 128
        self.fc = nn.Linear(128, bits_per_symbol)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x şekli: [Batch, 4 (Channels), 64 (Sequence)]
        
        # 1. Sinyali TCN'den geçir (Yerel ezilmeleri bul)
        tcn_out = self.tcn(x) # Şekil: [Batch, 64, 64]
        
        # 2. Bi-LSTM'e Hazırlık
        # PyTorch Conv1d [Batch, Channels, Seq] kullanırken, 
        # LSTM [Batch, Seq, Features] kullanır. Eksenleri yer değiştiriyoruz.
        lstm_in = tcn_out.permute(0, 2, 1) # Şekil: [Batch, 64 (Seq), 64 (Features)]
        
        # 3. Bi-LSTM'den Geçiş (Hafıza etkisini çöz)
        lstm_out, _ = self.bilstm(lstm_in) # Şekil: [Batch, 64, 128]
        
        # 4. Karar Aşaması (Her semboldeki 128 özelliği 4 bite daralt)
        out = self.fc(lstm_out) # Şekil: [Batch, 64, 4]
        
        # 5. Olasılığa Çevir (0 ile 1 arası)
        out = self.sigmoid(out)
        
        # 6. Hedef Şekle Düzleştir
        # [Batch, 64, 4] tensörünü, Binary Cross Entropy'nin beklediği 
        # [Batch, 256] şekline getiriyoruz.
        out = out.view(out.size(0), -1) 
        
        return out