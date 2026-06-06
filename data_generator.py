import pandas as pd
import numpy as np
import torch
from torch.utils.data import TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os

# Set random seed for reproducibility
np.random.seed(42)
torch.manual_seed(42)

def generate_synthetic_data(num_customers=5000, fraud_rate=0.05):
    """
    Generates synthetic transaction sequences.
    Each customer has exactly 5 consecutive transactions (Txn 1 to Txn 5).
    For legitimate customers, all 5 transactions are normal.
    For fraud customers, the first 4 are normal and the 5th is fraudulent.
    """
    data_list = []
    
    # Categories: 0: Groceries, 1: Gas, 2: Dining, 3: Shopping, 4: Cash Withdrawal, 5: Online Gaming
    categories = [0, 1, 2, 3, 4, 5]
    category_weights_normal = [0.4, 0.25, 0.2, 0.1, 0.03, 0.02]
    category_weights_fraud = [0.02, 0.03, 0.05, 0.2, 0.35, 0.35] # cash withdrawals and gaming are high fraud
    
    num_fraud_customers = int(num_customers * fraud_rate)
    num_legit_customers = num_customers - num_fraud_customers
    
    customer_id_counter = 100001
    
    # Generate Legitimate Customers
    for _ in range(num_legit_customers):
        cust_id = f"CUST_{customer_id_counter}"
        customer_id_counter += 1
        
        # Customer baseline characteristics
        base_amount = np.random.exponential(scale=35.0) + 5.0 # average $40 txn
        
        for txn_idx in range(1, 6):
            # Normal transaction behavior
            amount = np.random.normal(loc=base_amount, scale=base_amount * 0.3)
            amount = max(1.0, amount) # minimum $1
            
            time_delta = np.random.exponential(scale=1440.0) # average 1 day in minutes
            if txn_idx == 1:
                time_delta = 0.0 # First transaction has no time delta
                
            distance = np.random.exponential(scale=8.0) # normal distance is small
            hour = np.random.randint(0, 24)
            day_of_week = np.random.randint(0, 7)
            category = np.random.choice(categories, p=category_weights_normal)
            
            data_list.append({
                "customer_id": cust_id,
                "txn_seq": txn_idx,
                "amount": round(amount, 2),
                "time_delta_mins": round(time_delta, 1),
                "distance_miles": round(distance, 2),
                "hour_of_day": hour,
                "day_of_week": day_of_week,
                "category": category,
                "is_fraud": 0
            })
            
    # Generate Fraudulent Customers
    for _ in range(num_fraud_customers):
        cust_id = f"CUST_{customer_id_counter}"
        customer_id_counter += 1
        
        # Customer baseline characteristics (for normal txns)
        base_amount = np.random.exponential(scale=35.0) + 5.0
        
        # First 4 transactions are normal
        for txn_idx in range(1, 5):
            amount = np.random.normal(loc=base_amount, scale=base_amount * 0.3)
            amount = max(1.0, amount)
            
            time_delta = np.random.exponential(scale=1440.0)
            if txn_idx == 1:
                time_delta = 0.0
                
            distance = np.random.exponential(scale=8.0)
            hour = np.random.randint(0, 24)
            day_of_week = np.random.randint(0, 7)
            category = np.random.choice(categories, p=category_weights_normal)
            
            data_list.append({
                "customer_id": cust_id,
                "txn_seq": txn_idx,
                "amount": round(amount, 2),
                "time_delta_mins": round(time_delta, 1),
                "distance_miles": round(distance, 2),
                "hour_of_day": hour,
                "day_of_week": day_of_week,
                "category": category,
                "is_fraud": 0 # first 4 are NOT fraud
            })
            
        # 5th transaction is Fraudulent (anomalous sequential patterns)
        # Randomly choose a fraud pattern
        pattern = np.random.choice(["large_amount", "velocity_attack", "remote_location"])
        
        if pattern == "large_amount":
            amount = base_amount * np.random.uniform(15.0, 40.0) # huge spike
            time_delta = np.random.exponential(scale=600.0) # typical time delta
            distance = np.random.exponential(scale=12.0)
            category = np.random.choice(categories, p=category_weights_fraud)
            hour = np.random.choice([0, 1, 2, 3, 4, 23]) # odd hours
        elif pattern == "velocity_attack":
            amount = np.random.normal(loc=base_amount, scale=base_amount * 0.5)
            amount = max(10.0, amount)
            time_delta = np.random.uniform(0.1, 5.0) # successive transaction in seconds/minutes
            distance = np.random.uniform(15.0, 50.0) # distance changing fast
            category = np.random.choice([4, 5], p=[0.5, 0.5]) # cash withdrawal or online gaming
            hour = np.random.randint(0, 24)
        else: # remote_location
            amount = np.random.normal(loc=base_amount * 1.5, scale=base_amount * 0.5)
            amount = max(5.0, amount)
            time_delta = np.random.uniform(10.0, 60.0) # within an hour
            distance = np.random.uniform(200.0, 2000.0) # very far away (impossible travel velocity)
            category = np.random.choice(categories, p=category_weights_fraud)
            hour = np.random.randint(0, 24)
            
        day_of_week = np.random.randint(0, 7)
        
        data_list.append({
            "customer_id": cust_id,
            "txn_seq": txn_idx + 1, # Txn 5
            "amount": round(amount, 2),
            "time_delta_mins": round(time_delta, 1),
            "distance_miles": round(distance, 2),
            "hour_of_day": hour,
            "day_of_week": day_of_week,
            "category": category,
            "is_fraud": 1 # Fraudulent!
        })
        
    df = pd.DataFrame(data_list)
    # Shuffle customers but keep sequences ordered
    customers = df['customer_id'].unique()
    np.random.shuffle(customers)
    
    # Map back to ordered list
    cust_dict = {cust: i for i, cust in enumerate(customers)}
    df['cust_order'] = df['customer_id'].map(cust_dict)
    df = df.sort_values(by=['cust_order', 'txn_seq']).reset_index(drop=True)
    df.drop(columns=['cust_order'], inplace=True)
    
    return df

def prepare_sequential_datasets(df, test_size=0.2, val_size=0.1):
    """
    Transforms the transaction dataframe into sequences of length 5.
    Features: amount, time_delta_mins, distance_miles, hour_of_day, day_of_week, category.
    Labels: 0 or 1 (whether the 5th transaction is fraudulent).
    """
    # Group by customer and verify that each has 5 transactions
    grouped = df.groupby('customer_id')
    
    sequences = []
    labels = []
    
    feature_cols = ["amount", "time_delta_mins", "distance_miles", "hour_of_day", "day_of_week", "category"]
    
    # We will normalize numeric features globally first
    # Create copy of dataframe for normalization
    norm_df = df.copy()
    
    # Numeric features
    numeric_cols = ["amount", "time_delta_mins", "distance_miles", "hour_of_day", "day_of_week"]
    scaler = StandardScaler()
    norm_df[numeric_cols] = scaler.fit_transform(norm_df[numeric_cols])
    
    # Encode category as one-hot to avoid assuming numeric ordering, total categories is 6
    category_onehot = pd.get_dummies(norm_df['category'], prefix='cat').astype(float)
    feature_cols_expanded = [c for c in numeric_cols] + list(category_onehot.columns)
    
    norm_df = pd.concat([norm_df.drop(columns=['category']), category_onehot], axis=1)
    
    # Re-group
    grouped_norm = norm_df.groupby('customer_id')
    
    for cust_id, group in grouped_norm:
        group_sorted = group.sort_values('txn_seq')
        if len(group_sorted) != 5:
            continue
        
        seq_features = group_sorted[feature_cols_expanded].values # shape (5, D)
        # Label is the fraud status of the 5th transaction
        label = group_sorted.iloc[-1]['is_fraud']
        
        sequences.append(seq_features)
        labels.append(label)
        
    X = np.array(sequences, dtype=np.float32) # shape (N_seq, 5, D)
    y = np.array(labels, dtype=np.float32)    # shape (N_seq,)
    
    # Train/Val/Test Split
    X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)
    
    # Train / Val Split
    val_adj_size = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=val_adj_size, random_state=42, stratify=y_train_val)
    
    # Convert to PyTorch Tensors
    train_dataset = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    val_dataset = TensorDataset(torch.tensor(X_val), torch.tensor(y_val))
    test_dataset = TensorDataset(torch.tensor(X_test), torch.tensor(y_test))
    
    # Save the scaler parameters for later inference use
    mean = scaler.mean_
    scale = scaler.scale_
    
    return train_dataset, val_dataset, test_dataset, feature_cols_expanded, mean, scale

if __name__ == "__main__":
    print("Generating synthetic transaction sequences...")
    df = generate_synthetic_data(num_customers=5000, fraud_rate=0.05)
    
    # Save to CSV
    output_path = "transactions.csv"
    df.to_csv(output_path, index=False)
    print(f"Saved synthetic transactions to {output_path} (shape: {df.shape})")
    
    # Display breakdown
    fraud_count = df[df['txn_seq'] == 5]['is_fraud'].sum()
    legit_count = len(df[df['txn_seq'] == 5]) - fraud_count
    print(f"Total Customer Sequences: {len(df) // 5}")
    print(f"Legitimate Sequences: {legit_count} ({legit_count / (fraud_count + legit_count) * 100:.2f}%)")
    print(f"Fraudulent Sequences: {fraud_count} ({fraud_count / (fraud_count + legit_count) * 100:.2f}%)")
