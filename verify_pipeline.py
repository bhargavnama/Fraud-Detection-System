import torch
import numpy as np
import json
from models import DenseModel, LSTMModel, LSTMAttentionModel
from data_generator import prepare_sequential_datasets
import pandas as pd

def test_pipeline():
    print("=== Pipeline Verification Started ===")
    
    # 1. Load metadata
    metadata_path = "weights/model_metadata.json"
    with open(metadata_path, 'r') as f:
        meta = json.load(f)
    print("Metadata loaded successfully.")
    
    # 2. Check feature columns
    features = meta['features']
    print(f"Number of features: {len(features)}")
    
    # 3. Load dataset
    df = pd.read_csv("transactions.csv")
    train_ds, val_ds, test_ds, features_list, mean, scale = prepare_sequential_datasets(df)
    
    # Create a small batch
    batch_x = torch.tensor(np.array([test_ds[i][0].numpy() for i in range(5)])) # batch size 5
    print(f"Input sequence shape: {batch_x.shape} (Expected: (5, 5, {len(features)}))")
    assert batch_x.shape == (5, 5, len(features)), "Input shape mismatch!"
    
    # 4. Load LSTMAttentionModel
    model = LSTMAttentionModel(feature_dim=len(features), use_pe=False)
    model.load_state_dict(torch.load("weights/lstm_attention_model.pt"))
    model.eval()
    print("LSTM + Attention model loaded successfully.")
    
    # 5. Inference
    with torch.no_grad():
        probs, attn_weights = model(batch_x)
        
    print(f"Probabilities shape: {probs.shape} (Expected: (5,))")
    print(f"Attention weights shape: {attn_weights.shape} (Expected: (5, 5))")
    
    assert probs.shape == (5,), "Probability shape mismatch!"
    assert attn_weights.shape == (5, 5), "Attention weights shape mismatch!"
    
    # 6. Verify attention weights sum to 1.0
    attn_sums = attn_weights.sum(dim=1).numpy()
    print(f"Attention weight sums: {attn_sums}")
    for i, s in enumerate(attn_sums):
        assert np.isclose(s, 1.0), f"Attention weights for batch {i} do not sum to 1.0!"
        
    print("=== Pipeline Verification Completed Successfully ===")

if __name__ == "__main__":
    test_pipeline()
