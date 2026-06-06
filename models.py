import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
import json
import math
import os
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# Set seed
torch.manual_seed(42)
np.random.seed(42)

# ==========================================
# 1. Custom Positional Encoding Layer
# ==========================================
class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, feature_dim, max_len=5):
        super().__init__()
        pe = torch.zeros(max_len, feature_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        # division term for sinusoids
        div_term = torch.exp(torch.arange(0, feature_dim, 2).float() * (-math.log(10000.0) / feature_dim))
        
        pe[:, 0::2] = torch.sin(position * div_term[:(feature_dim + 1) // 2])
        pe[:, 1::2] = torch.cos(position * div_term[:feature_dim // 2])
        
        self.register_buffer('pe', pe.unsqueeze(0)) # Shape: (1, max_len, feature_dim)
        
    def forward(self, x):
        # x shape: (batch_size, seq_len, feature_dim)
        # Adding position information directly to transaction feature embeddings
        return x + self.pe[:, :x.size(1), :]

# ==========================================
# 2. Attention Layer (Bahdanau-style)
# ==========================================
class Attention(nn.Module):
    def __init__(self, hidden_dim, attention_dim=32):
        super().__init__()
        self.W = nn.Linear(hidden_dim, attention_dim)
        self.V = nn.Linear(attention_dim, 1, bias=False)
        
    def forward(self, lstm_outputs):
        # lstm_outputs: (batch_size, seq_len, hidden_dim)
        # Transform outputs to attention space
        u = torch.tanh(self.W(lstm_outputs)) # (batch_size, seq_len, attention_dim)
        scores = self.V(u) # (batch_size, seq_len, 1)
        
        # Softmax normalization over the sequence length (dimension 1)
        weights = torch.softmax(scores, dim=1) # (batch_size, seq_len, 1)
        
        # Context vector is the weighted average of hidden states
        context = torch.sum(weights * lstm_outputs, dim=1) # (batch_size, hidden_dim)
        
        return context, weights.squeeze(-1) # return representation and weights (batch, seq_len)

# ==========================================
# 3. Model A: Dense Network (Baseline)
# ==========================================
class DenseModel(nn.Module):
    def __init__(self, seq_len, feature_dim):
        super().__init__()
        self.seq_len = seq_len
        self.feature_dim = feature_dim
        
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(seq_len * feature_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1)
        )
        
    def forward(self, x):
        # x: (batch_size, seq_len, feature_dim)
        logits = self.net(x).squeeze(-1)
        return torch.sigmoid(logits)

# ==========================================
# 4. Model B: LSTM Network
# ==========================================
class LSTMModel(nn.Module):
    def __init__(self, feature_dim, hidden_dim=64):
        super().__init__()
        self.lstm = nn.LSTM(input_size=feature_dim, hidden_size=hidden_dim, num_layers=1, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1)
        )
        
    def forward(self, x):
        # x: (batch_size, seq_len, feature_dim)
        lstm_out, (h_n, c_n) = self.lstm(x)
        # Use final hidden state
        last_hidden = lstm_out[:, -1, :] # (batch_size, hidden_dim)
        logits = self.fc(last_hidden).squeeze(-1)
        return torch.sigmoid(logits)

# ==========================================
# 5. Model C: LSTM + Attention (with Positional Encoding option)
# ==========================================
class LSTMAttentionModel(nn.Module):
    def __init__(self, feature_dim, hidden_dim=64, use_pe=False, seq_len=5):
        super().__init__()
        self.use_pe = use_pe
        if use_pe:
            self.pe = SinusoidalPositionalEncoding(feature_dim, max_len=seq_len)
            
        self.lstm = nn.LSTM(input_size=feature_dim, hidden_size=hidden_dim, num_layers=1, batch_first=True)
        self.attention = Attention(hidden_dim)
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1)
        )
        
    def forward(self, x):
        # x: (batch_size, seq_len, feature_dim)
        if self.use_pe:
            x = self.pe(x)
            
        lstm_out, _ = self.lstm(x) # (batch_size, seq_len, hidden_dim)
        context, attn_weights = self.attention(lstm_out) # context: (batch_size, hidden_dim)
        
        logits = self.fc(context).squeeze(-1)
        probs = torch.sigmoid(logits)
        
        return probs, attn_weights

# ==========================================
# 6. Training and Evaluation Functions
# ==========================================
def train_model(model, train_loader, val_loader, epochs=15, lr=0.001, is_attn=False):
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    criterion = nn.BCELoss()
    
    history = {'train_loss': [], 'val_loss': [], 'val_f1': []}
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            if is_attn:
                probs, _ = model(batch_x)
            else:
                probs = model(batch_x)
            
            loss = criterion(probs, batch_y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * batch_x.size(0)
            
        train_loss /= len(train_loader.dataset)
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_preds = []
        val_targets = []
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                if is_attn:
                    probs, _ = model(batch_x)
                else:
                    probs = model(batch_x)
                
                loss = criterion(probs, batch_y)
                val_loss += loss.item() * batch_x.size(0)
                
                preds = (probs >= 0.5).float().cpu().numpy()
                val_preds.extend(preds)
                val_targets.extend(batch_y.cpu().numpy())
                
        val_loss /= len(val_loader.dataset)
        val_f1 = f1_score(val_targets, val_preds, zero_division=0)
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_f1'].append(val_f1)
        
    return history

def evaluate_model(model, loader, is_attn=False):
    model.eval()
    all_probs = []
    all_targets = []
    all_preds = []
    
    with torch.no_grad():
        for batch_x, batch_y in loader:
            if is_attn:
                probs, _ = model(batch_x)
            else:
                probs = model(batch_x)
            
            all_probs.extend(probs.cpu().numpy())
            all_targets.extend(batch_y.cpu().numpy())
            preds = (probs >= 0.5).float().cpu().numpy()
            all_preds.extend(preds)
            
    all_probs = np.array(all_probs)
    all_targets = np.array(all_targets)
    all_preds = np.array(all_preds)
    
    metrics = {
        'accuracy': float(accuracy_score(all_targets, all_preds)),
        'precision': float(precision_score(all_targets, all_preds, zero_division=0)),
        'recall': float(recall_score(all_targets, all_preds, zero_division=0)),
        'f1': float(f1_score(all_targets, all_preds, zero_division=0)),
        'roc_auc': float(roc_auc_score(all_targets, all_probs))
    }
    return metrics, all_probs, all_targets

# Helper to run full training cycle
def run_pipeline(data_path="transactions.csv", epochs=20):
    from data_generator import prepare_sequential_datasets
    
    print("Loading data...")
    df = pd.read_csv(data_path)
    train_dataset, val_dataset, test_dataset, features, mean, scale = prepare_sequential_datasets(df)
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
    
    seq_len = 5
    feature_dim = len(features)
    
    print(f"Features dimension: {feature_dim}, Sequence length: {seq_len}")
    
    # Instantiate Models
    model_a = DenseModel(seq_len, feature_dim)
    model_b = LSTMModel(feature_dim)
    model_c = LSTMAttentionModel(feature_dim, use_pe=False)
    model_d = LSTMAttentionModel(feature_dim, use_pe=True) # Positional Encoding
    
    # Train
    print("Training Model A (Dense Baseline)...")
    history_a = train_model(model_a, train_loader, val_loader, epochs=epochs, is_attn=False)
    
    print("Training Model B (LSTM)...")
    history_b = train_model(model_b, train_loader, val_loader, epochs=epochs, is_attn=False)
    
    print("Training Model C (LSTM + Attention)...")
    history_c = train_model(model_c, train_loader, val_loader, epochs=epochs, is_attn=True)
    
    print("Training Model D (LSTM + Attention + Positional Encoding)...")
    history_d = train_model(model_d, train_loader, val_loader, epochs=epochs, is_attn=True)
    
    # Evaluate
    print("Evaluating models...")
    metrics_a, _, _ = evaluate_model(model_a, test_loader, is_attn=False)
    metrics_b, _, _ = evaluate_model(model_b, test_loader, is_attn=False)
    metrics_c, _, _ = evaluate_model(model_c, test_loader, is_attn=True)
    metrics_d, _, _ = evaluate_model(model_d, test_loader, is_attn=True)
    
    print("\nTest Performance Comparison:")
    print(f"Model A (Dense):     F1={metrics_a['f1']:.4f}, ROC-AUC={metrics_a['roc_auc']:.4f}")
    print(f"Model B (LSTM):      F1={metrics_b['f1']:.4f}, ROC-AUC={metrics_b['roc_auc']:.4f}")
    print(f"Model C (LSTM+Attn):  F1={metrics_c['f1']:.4f}, ROC-AUC={metrics_c['roc_auc']:.4f}")
    print(f"Model D (LSTM+Attn+PE): F1={metrics_d['f1']:.4f}, ROC-AUC={metrics_d['roc_auc']:.4f}")
    
    # Save Model Weights
    os.makedirs("weights", exist_ok=True)
    torch.save(model_a.state_dict(), "weights/dense_model.pt")
    torch.save(model_b.state_dict(), "weights/lstm_model.pt")
    torch.save(model_c.state_dict(), "weights/lstm_attention_model.pt")
    torch.save(model_d.state_dict(), "weights/lstm_attention_pe_model.pt")
    
    # Save training logs and config metadata
    metadata = {
        "features": features,
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "metrics": {
            "Dense": metrics_a,
            "LSTM": metrics_b,
            "LSTM_Attention": metrics_c,
            "LSTM_Attention_PE": metrics_d
        },
        "histories": {
            "Dense": history_a,
            "LSTM": history_b,
            "LSTM_Attention": history_c,
            "LSTM_Attention_PE": history_d
        }
    }
    
    with open("weights/model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)
        
    print("Saved weights and metadata successfully!")

if __name__ == "__main__":
    run_pipeline()
