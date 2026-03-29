# 🔄 RNN — Vanilla Recurrent Neural Network

## 📌 Concept Explanation

A Recurrent Neural Network processes sequential data by maintaining a **hidden state** that carries information from previous timesteps. Unlike feedforward networks, the RNN shares weights across time — making it naturally suited for sequences.

However, vanilla RNNs suffer from the **vanishing gradient problem**, which prevents learning long-range dependencies. For this reason, GRU and LSTM are preferred in practice. RNN is primarily studied as a **conceptual foundation** for understanding GRU and LSTM.

---

## 📐 Mathematical Formulation

```
At each timestep t:

h_t = tanh(W_hh · h_{t-1} + W_xh · x_t + b_h)
ŷ_t = W_hy · h_t + b_y

Where:
  h_t     = hidden state at t (memory)
  h_{t-1} = previous hidden state
  x_t     = input at t
  W_hh    = hidden-to-hidden weight matrix
  W_xh    = input-to-hidden weight matrix
  W_hy    = hidden-to-output weight matrix
  b_h, b_y = biases
  tanh    = activation function (element-wise)
```

### Unrolled Through Time:
```
x₁ → h₁ → ŷ₁
x₂ → h₂ → ŷ₂    (h₂ depends on h₁)
x₃ → h₃ → ŷ₃    (h₃ depends on h₂)
...
```

---

## ⚠️ The Vanishing Gradient Problem

During **Backpropagation Through Time (BPTT)**, gradients are multiplied at each step:

```
∂L/∂h_1 = ∂L/∂h_T × ∏_{t=2}^{T} ∂h_t/∂h_{t-1}

∂h_t/∂h_{t-1} = W_hh^T × diag(1 - h_t²)   [for tanh]
```

If `||W_hh||` < 1 → gradients shrink exponentially → **vanishing gradient** (can't learn long dependencies)
If `||W_hh||` > 1 → gradients explode → **exploding gradient** (use gradient clipping)

**Solution**: Use GRU or LSTM instead.

---

## ✅ When to Use Vanilla RNN

- Educational purposes — understanding the RNN mechanism
- Very short sequences (< 10 steps) where vanishing gradient is not an issue
- Simple sequence classification tasks
- When minimal model complexity is required

## ❌ When NOT to Use in Practice

- Long sequences (> 20+ steps) → Use GRU or LSTM
- Complex time series forecasting → GRU/LSTM/Transformer
- Production systems → More robust alternatives exist

---

## 🔄 Types of RNN Architectures

| Architecture | Input → Output | Use Case |
|-------------|---------------|---------|
| One-to-One | Single → Single | Not recurrent |
| One-to-Many | Single → Sequence | Music generation |
| Many-to-One | Sequence → Single | Sentiment analysis |
| Many-to-Many (synced) | Seq → Seq (same len) | Video classification |
| Many-to-Many (encoder-decoder) | Seq → Seq (diff len) | Machine translation |

For **time series forecasting**: Many-to-One (sequence of history → next value)

---

## 💻 Implementation

```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense, Input

model = Sequential([
    Input(shape=(seq_length, 1)),
    SimpleRNN(64, return_sequences=False),
    Dense(1)
])
model.compile(optimizer='adam', loss='mse')
```
