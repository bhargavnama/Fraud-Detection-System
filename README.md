# GuardianAI: Deep Learning Fraud Detection System
## Sequential Financial Transaction Intelligence

GuardianAI is a sequential credit card fraud detection framework built on deep learning. Unlike classic machine learning fraud systems that analyze transactions in isolation, GuardianAI evaluates a sequence of customer activity (a 5-transaction window) to identify anomalies, time-delta velocities, travel anomalies, and high-frequency cash out attacks.

---

## 🛠️ Tech Stack & Dependencies
* **Core**: Python 3.9+
* **Deep Learning Framework**: PyTorch
* **Data Processing**: Pandas, NumPy, Scikit-Learn
* **Visualizations & Plots**: Plotly Express, Plotly Graph Objects
* **Frontend Interface**: Streamlit (with custom dark mode layout and CSS injections, no sidebars)

---

## 🧠 System Architecture

```mermaid
graph TD
    A[Synthetic customer profile generator] --> B[transactions.csv]
    B --> C[Data sequence formatter - Window Size = 5]
    C --> D[Standard scale & Categorical One-hot expansion]
    D --> E[PyTorch DataLoader]
    E --> F[Deep learning training pipeline]
    F --> G[Model A: Dense Baseline]
    F --> H[Model B: LSTM Sequential]
    F --> I[Model C: LSTM + Attention]
    F --> J[Model D: LSTM + Attention + Positional Encoding]
    G & H & I & J --> K[Performance evaluation & metrics JSON]
    I --> L[Attention weight extraction]
    K & L --> M[Streamlit Dashboard Interface]
```

### 1. Data Sequence Representation (Task 3)
A sliding window of 5 consecutive customer transactions is constructed:
$$\text{Sequence} = [Txn_1, Txn_2, Txn_3, Txn_4] \xrightarrow{\text{Predict}} Txn_5 \text{ (Fraud Probability)}$$
* **$Txn_1$ to $Txn_4$** form the customer's historical behavioral baseline (normal retail amounts, normal distance from home, daytime transactions).
* **$Txn_5$ (Candidate)** is evaluated against this history. Sudden deviations (e.g., a time delta of 1 minute from $Txn_4$ combined with a 500-mile distance jump, or a transaction amount spike of $2000) are caught.

### 2. Deep Learning Models (Task 4)
* **Model A (Dense Baseline)**: Flattens the $5 \times 11$ shape input sequence features and passes it through an MLP. It does not explicitly model time-step transitions.
* **Model B (LSTM)**: Processes transactions step-by-step, feeding the final hidden state to the classifier.
* **Model C (LSTM + Attention)**: Extracts hidden states from all 5 time-steps and applies a self-attention query layer. Alignment weights are used to produce a representation vector, indicating which transaction in history was the primary driver of the fraud prediction.

### 3. Positional Encoding Experiment (Task 5)
To test if sequence order helps, we apply sinusoidal positional encoding directly to the input features prior to the LSTM:
$$X_{encoded} = X + PE$$
$$PE_{(t, 2i)} = \sin\left(\frac{t}{10000^{2i/d}}\right)$$
$$PE_{(t, 2i+1)} = \cos\left(\frac{t}{10000^{2i/d}}\right)$$
* **Why order matters**: In financial transactions, order details temporal velocities and escalations (e.g., $1 micro-authorization test followed by a $1500 checkout).

---

## 📁 Repository Structure
* [data_generator.py](file:///Users/namavenkatabhargav/Tekworks/Fraud-Detection-System/data_generator.py): Synthesizes transactions and structures windowed sequences.
* [models.py](file:///Users/namavenkatabhargav/Tekworks/Fraud-Detection-System/models.py): Implements PyTorch model classes and runs the training pipeline.
* [app.py](file:///Users/namavenkatabhargav/Tekworks/Fraud-Detection-System/app.py): The main Streamlit dashboard.
* [verify_pipeline.py](file:///Users/namavenkatabhargav/Tekworks/Fraud-Detection-System/verify_pipeline.py): Code tests for neural network shapes and forward passes.
* [requirements.txt](file:///Users/namavenkatabhargav/Tekworks/Fraud-Detection-System/requirements.txt): Environment package requirements.

---

## 🚀 How to Run the Project

### 1. Set Up Environment & Install Dependencies
Ensure you have Python 3.9 or higher. Clone or navigate to the directory and run:
```bash
pip install -r requirements.txt
```

### 2. Generate Data & Train Models
Run the training pipeline script. This will generate `transactions.csv` (25,000 transaction rows) and train all 4 model variants, saving the state dicts to the `weights/` directory:
```bash
python3 models.py
```

### 3. Verify Neural Network Pipeline
Run the verification unit tests to validate model dimensions and attention sum properties:
```bash
python3 verify_pipeline.py
```

### 4. Launch the Streamlit Dashboard
Run Streamlit pointing to `app.py`:
```bash
streamlit run app.py --server.port 8505
```
Open your browser and navigate to `http://localhost:8505` to interact with the system.

---

## 🛡️ Interactive Dashboard Walkthrough
* **📈 Business & Data Understanding**: Detailed answers regarding class imbalance challenges, why accuracy is misleading, and sequential modeling concepts.
* **📊 Exploratory Data Analysis**: Imbalance metrics, log-scale amount distributions, travel distances, and a feature correlation matrix.
* **🧠 Model Training & Evaluation**: Compares baseline Dense, LSTM, and LSTM+Attention performance. Provides a slider to trigger complete model retraining.
* **🧪 Positional Encoding Experiment**: Visualizes metric deltas showing the impact of adding positional weights.
* **🛡️ Fraud Intelligence Dashboard**: Supports custom CSV log uploads. Allows selecting customer IDs to display horizontal transaction sequence flows colored by their attention weights (Task 6).
* **⚡ Real-Time Simulator**: A streaming simulator that feeds transactions in real-time, displaying alert logs and tracking risk scores dynamically.
