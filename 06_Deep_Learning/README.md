# 🧠 06 — Deep Learning for Time Series

> When patterns are too complex, non-linear, or long-range for classical models, deep learning takes over.

---

## 📂 Models in This Section

| Model | Full Name | Parameters | Best For |
|-------|-----------|------------|---------|
| `RNN/` | Recurrent Neural Network | H, layers | Conceptual foundation (use GRU/LSTM in practice) |
| `LSTM/` | Long Short-Term Memory | H, layers, dropout | Long sequences, complex patterns, large data |
| `GRU/` | Gated Recurrent Unit | H, layers, dropout | Moderate sequences, faster than LSTM |

---

## 🔄 The Vanishing Gradient Problem — Why RNN → LSTM/GRU

```
Vanilla RNN:
  h_t = tanh(W_hh · h_{t-1} + W_xh · x_t)

  Gradient: ∂h_T/∂h_1 = ∏_{t=2}^{T} ∂h_t/∂h_{t-1}
  Problem:  If |∂h_t/∂h_{t-1}| < 1 → exponential shrinkage → VANISHING
            If |∂h_t/∂h_{t-1}| > 1 → exponential growth   → EXPLODING

LSTM/GRU solve this with gating mechanisms:
  → Constant Error Carousel (LSTM cell state)
  → Update + Reset gates (GRU)
```

---

## 🏗️ Typical Deep Learning Pipeline

```
Raw Series
  ↓
Normalize (MinMaxScaler — fit on train only!)
  ↓
Create sliding windows [X: seq_len timesteps, y: next value(s)]
  ↓
Train / Val / Test split (time-ordered)
  ↓
Architecture: Input → RNN layers → Dense output
  ↓
Train: Adam optimizer, MSE loss, EarlyStopping
  ↓
Evaluate: inverse-transform → MAE, RMSE, MAPE
  ↓
Compare vs ARIMA / XGBoost baseline
```

---

## 🔑 Key Hyperparameters

| Hyperparameter | Typical Range | Effect |
|---------------|---------------|--------|
| `seq_len` | 10–365 | Look-back window; longer = more history |
| `units` | 32–256 | Model capacity; more = complex patterns |
| `layers` | 1–3 | Depth; deeper = more abstraction |
| `dropout` | 0.1–0.4 | Regularization; prevents overfitting |
| `batch_size` | 16–128 | Trade-off: stability vs speed |
| `learning_rate` | 1e-4–1e-2 | Start with 1e-3 (Adam default) |

---

## ⚠️ Critical Pitfalls

| Mistake | Consequence | Fix |
|---------|------------|-----|
| Fitting scaler on all data | Data leakage | Fit on train only |
| Random train/test split | Future leaks into past | Always time-ordered split |
| No early stopping | Overfitting | `EarlyStopping(patience=15)` |
| Evaluating on scaled data | Wrong metrics | Inverse transform before evaluation |
| Too short seq_len | Misses patterns | Use domain knowledge + experiment |

---

## 📊 Model Selection Guide

```
Series length < 500?          → ARIMA or Holt-Winters
Many features available?      → XGBoost > LSTM
Sequence length > 100?        → LSTM or GRU
Training time budget small?   → GRU (25% fewer params than LSTM)
GPU available?                 → LSTM/GRU both viable
Interpretability needed?       → Not RNN/LSTM/GRU
```
