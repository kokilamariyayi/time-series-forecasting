# 🔁 GRU — Gated Recurrent Unit

## 📌 Concept Explanation

GRU (Cho et al., 2014) is a **streamlined variant of LSTM** that achieves comparable performance with a **simpler, faster architecture**. It merges LSTM's forget and input gates into a single **update gate**, and eliminates the separate cell state.

The result: fewer parameters, faster training, competitive accuracy — especially on smaller datasets.

---

## 📐 Mathematical Formulation

At each timestep t:

### Reset Gate — How much past to forget:
```
r_t = σ(W_r · [h_{t-1}, x_t] + b_r)
```

### Update Gate — How much to update the hidden state:
```
z_t = σ(W_z · [h_{t-1}, x_t] + b_z)
```

### Candidate Hidden State:
```
h̃_t = tanh(W_h · [r_t ⊙ h_{t-1}, x_t] + b_h)
```

### Final Hidden State — Blend of old and new:
```
h_t = (1 - z_t) ⊙ h_{t-1} + z_t ⊙ h̃_t
```

### Output:
```
ŷ_t = W_out · h_t + b_out
```

---

## 🔄 GRU vs LSTM vs RNN

| Feature | RNN | LSTM | GRU |
|---------|-----|------|-----|
| Gates | 0 | 3 (forget, input, output) | 2 (update, reset) |
| Cell state | No | Yes | No |
| Parameters | Fewest | Most | Moderate |
| Training speed | Fastest | Slowest | Fast |
| Long-range memory | Weak | Strong | Good |
| Data requirements | Smallest | Largest | Moderate |
| Vanishing gradient | Severe | Solved | Solved |

---

## ✅ When to Use GRU

- Moderate-length sequences where LSTM is overkill
- Limited data or compute — GRU trains faster
- When LSTM performance is needed at lower cost
- Real-time inference with latency constraints
- As the default recurrent baseline before trying LSTM

## ❌ When NOT to Use GRU

- Very long sequences with complex long-range dependencies → LSTM may be better
- Very small datasets (< 200 obs) → simpler statistical models
- When full interpretability is required

---

## 🌍 Real-World Use Cases

| Domain | Application |
|--------|-------------|
| Energy | Short-term electricity demand |
| Finance | High-frequency trading signals |
| IoT | Sensor anomaly detection |
| Healthcare | Patient vital sign monitoring |
| Manufacturing | Predictive maintenance |

---

## ⚡ Complexity vs LSTM

| Model | Parameters per unit | Relative Speed |
|-------|--------------------|----|
| RNN | 2H² + 2H | 1× |
| GRU | 6H² + 6H | ~1.3× slower than RNN |
| LSTM | 8H² + 8H | ~0.75× of LSTM speed |

Where H = hidden units.
GRU has ~25% fewer parameters than LSTM.

---

## 🔄 Step-by-Step Workflow

```
1. Scale data (MinMaxScaler on training set only)
2. Create sliding window sequences (X, y)
3. Train/Val/Test split (time-ordered)
4. Build GRU model:
   Input → GRU(units, return_sequences) → Dropout → Dense
5. Compile: Adam optimizer, MSE loss
6. Train with EarlyStopping
7. Evaluate on test set (inverse transform first)
8. Compare with LSTM and ARIMA
```

---

## 📊 Advantages & Disadvantages

| ✅ Advantages | ❌ Disadvantages |
|--------------|----------------|
| Fewer parameters than LSTM | Still a black box |
| Faster training | Needs normalization |
| Good for moderate sequences | Requires sequential processing |
| Competitive with LSTM | No native uncertainty estimation |
| Less prone to overfitting | Sensitive to hyperparameters |
