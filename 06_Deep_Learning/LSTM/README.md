# 🧠 LSTM — Long Short-Term Memory Network

## 📌 Concept Explanation

LSTM is a type of Recurrent Neural Network (RNN) specifically designed to learn **long-range dependencies** in sequential data. It solves the **vanishing gradient problem** that cripples vanilla RNNs on long sequences.

Introduced by Hochreiter & Schmidhuber (1997), LSTM uses a system of **gates** to selectively remember or forget information over long time horizons.

---

## 📐 Mathematical Formulation

LSTM operates with a **hidden state (h_t)** and a **cell state (c_t)** (the "memory").

At each time step t, given input x_t:

### Forget Gate — What to erase from memory:
```
f_t = σ(W_f · [h_{t-1}, x_t] + b_f)
```

### Input Gate — What new info to write:
```
i_t = σ(W_i · [h_{t-1}, x_t] + b_i)
g_t = tanh(W_g · [h_{t-1}, x_t] + b_g)    ← candidate values
```

### Update Cell State:
```
c_t = f_t ⊙ c_{t-1} + i_t ⊙ g_t
```

### Output Gate — What to expose as output:
```
o_t = σ(W_o · [h_{t-1}, x_t] + b_o)
h_t = o_t ⊙ tanh(c_t)
```

Where:
- σ = sigmoid activation (0 to 1, acts as gate)
- tanh = tanh activation (−1 to 1)
- ⊙ = element-wise multiplication (Hadamard product)
- W, b = learnable weights and biases

---

## 🔑 Why Gating Solves Vanishing Gradients

In vanilla RNNs, gradients shrink exponentially through time.
LSTM's forget gate can set f_t ≈ 1 → **gradient flows back unchanged** through the cell state.

This is the **Constant Error Carousel (CEC)** mechanism.

---

## ✅ When to Use LSTM

- Long sequences (> 50 timesteps) with long-range dependencies
- Complex, nonlinear patterns that ARIMA can't capture
- Large datasets (> 1000 observations per series)
- Multivariate time series (multiple input features)
- When historical context far in the past still matters

## ❌ When NOT to Use LSTM

- Small datasets (< 200 observations) — overfits easily
- Short dependencies — simple ARIMA or MLP will suffice
- When interpretability is required — LSTM is a black box
- Very high-frequency data without GPU — too slow
- Tabular data without sequential structure

---

## 🌍 Real-World Use Cases

| Domain | Application | Why LSTM |
|--------|-------------|---------|
| Finance | Stock price prediction | Long market memory |
| NLP | Sentiment in text sequences | Long context |
| Energy | Electricity load forecasting | Complex seasonal patterns |
| Healthcare | ECG anomaly detection | Long signal sequences |
| Traffic | Speed prediction | Temporal dependencies |

---

## ⚡ Complexity Analysis

| Operation | Time Complexity | Space Complexity |
|-----------|----------------|-----------------|
| Forward pass (1 step) | O(n_units²) | O(n_units) |
| Full sequence forward | O(T × n_units²) | O(T × n_units) |
| Backpropagation (BPTT) | O(T × n_units²) | O(T × n_units) |
| Inference (horizon h) | O(h × n_units²) | O(n_units) |

Where T = sequence length, n_units = hidden units.

---

## 🔄 Step-by-Step Workflow

```
1. Data preparation
   ├── Normalize the data (MinMaxScaler or StandardScaler)
   ├── Create sliding window sequences (X, y pairs)
   └── Split into train/val/test (time-ordered)

2. Model architecture design
   ├── Choose sequence length (look-back window)
   ├── Choose number of LSTM layers (1–3 typical)
   ├── Choose hidden units per layer (32–256)
   └── Add Dropout for regularization

3. Training
   ├── Optimizer: Adam (lr=0.001)
   ├── Loss: MSE or MAE
   ├── Callbacks: EarlyStopping, ReduceLROnPlateau
   └── Batch size: 32–128

4. Evaluation
   ├── Inverse-transform predictions
   └── Compute MAE, RMSE, MAPE on test set

5. Forecasting
   └── Multi-step: iterative (1 step at a time) or direct
```

---

## 📊 Advantages & Disadvantages

| Advantages | Disadvantages |
|-----------|--------------|
| Captures long-range dependencies | Black box — hard to interpret |
| Handles nonlinear patterns | Requires large datasets |
| Works with multivariate inputs | Computationally expensive |
| Flexible architecture | Many hyperparameters to tune |
| Learns feature representations automatically | Sensitive to scaling and data prep |
| GPU-accelerated training | Can overfit on short series |

---

## ⚠️ Common Pitfalls

- **Forgetting to normalize**: LSTM gradients explode with unnormalized inputs
- **Data leakage**: Future information leaking into training sequences
- **Wrong split**: Using random split instead of time-ordered split
- **Too few epochs vs too many**: Use EarlyStopping with patience
- **Not inverting transform**: Metrics computed on normalized scale
- **Sequence length too short**: Not capturing relevant history
