"""
Vanilla RNN for Time Series — Pedagogical Implementation
=========================================================
Purpose: Understand the RNN mechanism before moving to LSTM/GRU.
Demonstrates:
- Manual forward pass
- Vanishing gradient visualization
- Comparison with LSTM on a long-sequence problem

IMPORTANT: In practice, always use LSTM or GRU instead of vanilla RNN.
This file is for LEARNING the concept.

Author: Time Series Repository
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Tuple, Optional, List
import warnings
warnings.filterwarnings("ignore")

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import SimpleRNN, LSTM, Dense, Dropout, Input
    from tensorflow.keras.callbacks import EarlyStopping
    HAS_TF = True
except ImportError:
    HAS_TF = False
    print("⚠️ TensorFlow not found. Install: pip install tensorflow")


# ════════════════════════════════════════════════════════════
# 1. MANUAL RNN — for understanding
# ════════════════════════════════════════════════════════════

class ManualRNN:
    """
    Minimal vanilla RNN forward pass implementation.
    Illustrates exactly what happens at each timestep.

    Architecture:
      h_t = tanh(W_hh * h_{t-1} + W_xh * x_t + b_h)
      y_t = W_hy * h_t + b_y
    """

    def __init__(self, input_size: int, hidden_size: int, output_size: int, seed: int = 42):
        np.random.seed(seed)
        scale    = 0.1
        self.H   = hidden_size
        self.W_xh = np.random.randn(hidden_size, input_size)  * scale
        self.W_hh = np.random.randn(hidden_size, hidden_size) * scale
        self.W_hy = np.random.randn(output_size, hidden_size) * scale
        self.b_h  = np.zeros((hidden_size, 1))
        self.b_y  = np.zeros((output_size, 1))

    def forward(self, X: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
        """
        Forward pass through time.

        Parameters
        ----------
        X : (seq_len, input_size) — input sequence

        Returns
        -------
        (outputs, hidden_states)
        """
        T      = X.shape[0]
        h_prev = np.zeros((self.H, 1))
        hidden_states = []
        outputs       = []

        for t in range(T):
            x_t = X[t].reshape(-1, 1)
            h_t = np.tanh(self.W_xh @ x_t + self.W_hh @ h_prev + self.b_h)
            y_t = self.W_hy @ h_t + self.b_y
            hidden_states.append(h_t.copy())
            outputs.append(y_t.copy())
            h_prev = h_t

        return np.array(outputs).squeeze(), hidden_states


# ════════════════════════════════════════════════════════════
# 2. VANISHING GRADIENT DEMONSTRATION
# ════════════════════════════════════════════════════════════

def demonstrate_vanishing_gradient(
    seq_lengths: List[int] = [5, 10, 20, 50, 100],
    W_hh_vals:   List[float] = [0.5, 0.9, 1.1]
) -> plt.Figure:
    """
    Visualize how gradients shrink/explode as sequence length increases.

    For a simple RNN with scalar W_hh:
    ∂h_T/∂h_1 ≈ W_hh^(T-1)

    |W_hh| < 1 → exponential shrinkage (vanishing)
    |W_hh| > 1 → exponential explosion
    |W_hh| = 1 → gradient preserved (but impractical in practice)
    """
    fig, ax = plt.subplots(figsize=(12, 5))
    colors  = ["#EF4444", "#F59E0B", "#2563EB"]

    for w, color in zip(W_hh_vals, colors):
        gradients = [abs(w) ** (T - 1) for T in seq_lengths]
        style     = "--" if abs(w) > 1 else "-"
        label     = f"|W_hh| = {w}  → {'EXPLODING' if abs(w)>1 else 'VANISHING' if abs(w)<1 else 'stable'}"
        ax.semilogy(seq_lengths, gradients, color=color, linewidth=2,
                    linestyle=style, label=label, marker="o", markersize=5)

    ax.axhline(1.0, color="black", linewidth=0.8, linestyle=":", alpha=0.5)
    ax.set_xlabel("Sequence Length (T)", fontsize=11)
    ax.set_ylabel("Gradient Magnitude (log scale)", fontsize=11)
    ax.set_title(
        "Vanishing/Exploding Gradient Problem in Vanilla RNN\n"
        "Solution: LSTM/GRU use gating to maintain gradient flow",
        fontsize=13, fontweight="bold"
    )
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return fig


# ════════════════════════════════════════════════════════════
# 3. KERAS RNN (for actual training)
# ════════════════════════════════════════════════════════════

def build_rnn_model(seq_len: int, units: int = 64, lr: float = 0.001):
    """Minimal vanilla RNN model (SimpleRNN layer)."""
    if not HAS_TF:
        raise ImportError("TensorFlow required.")
    model = Sequential([
        Input(shape=(seq_len, 1)),
        SimpleRNN(units, return_sequences=False),
        Dropout(0.2),
        Dense(1)
    ], name="Vanilla_RNN")
    model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="mse")
    return model


# ════════════════════════════════════════════════════════════
# 4. RNN vs LSTM COMPARISON ON SHORT/LONG SEQUENCES
# ════════════════════════════════════════════════════════════

def generate_long_range_series(n: int = 600, dependency: int = 30, seed: int = 42) -> pd.Series:
    """
    Series where y_t depends on y_{t-dependency} (long-range dependency).
    Vanilla RNN struggles; LSTM handles it better.
    """
    np.random.seed(seed)
    y    = np.zeros(n)
    y[:dependency] = np.random.normal(0, 1, dependency)
    for t in range(dependency, n):
        y[t] = 0.8 * y[t - dependency] + np.random.normal(0, 0.3)
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    return pd.Series(y, index=dates, name="long_range_series")


def rnn_vs_lstm_comparison(seq_len: int = 50, n: int = 600) -> dict:
    """
    Train RNN and LSTM on long-range dependency series.
    Compare test RMSE to show LSTM's advantage.
    """
    if not HAS_TF:
        print("TensorFlow required for this comparison.")
        return {}

    from sklearn.preprocessing import MinMaxScaler

    series = generate_long_range_series(n=n, dependency=seq_len // 2)
    vals   = series.values.reshape(-1, 1)
    n_test = int(n * 0.15)
    n_val  = int(n * 0.15)

    scaler    = MinMaxScaler()
    train_sc  = scaler.fit_transform(vals[: n - n_test - n_val]).flatten()
    val_sc    = scaler.transform(vals[n - n_test - n_val : n - n_test]).flatten()
    test_sc   = scaler.transform(vals[n - n_test :]).flatten()

    def make_seqs(data):
        X, y = [], []
        for i in range(len(data) - seq_len):
            X.append(data[i: i + seq_len])
            y.append(data[i + seq_len])
        return np.array(X).reshape(-1, seq_len, 1), np.array(y)

    X_tr, y_tr = make_seqs(train_sc)
    X_vl, y_vl = make_seqs(val_sc)
    X_te, y_te = make_seqs(test_sc)

    results = {}
    for name, layer in [("Vanilla RNN", "SimpleRNN"), ("LSTM", "LSTM")]:
        m = Sequential([Input(shape=(seq_len, 1))])
        if layer == "SimpleRNN":
            m.add(SimpleRNN(64))
        else:
            m.add(LSTM(64))
        m.add(Dropout(0.2))
        m.add(Dense(1))
        m.compile(optimizer="adam", loss="mse")
        m.fit(X_tr, y_tr, validation_data=(X_vl, y_vl),
              epochs=50, batch_size=32,
              callbacks=[EarlyStopping(patience=8, restore_best_weights=True)],
              verbose=0)

        pred_sc = m.predict(X_te, verbose=0).flatten()
        pred    = scaler.inverse_transform(pred_sc.reshape(-1, 1)).flatten()
        y_true  = scaler.inverse_transform(y_te.reshape(-1, 1)).flatten()
        rmse    = np.sqrt(np.mean((y_true - pred) ** 2))
        results[name] = round(rmse, 5)
        print(f"  {name:<15}: RMSE = {rmse:.5f}")

    return results


# ════════════════════════════════════════════════════════════
# 5. MAIN DEMO
# ════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  VANILLA RNN — PEDAGOGICAL DEMO")
    print("=" * 60)

    # 1. Manual forward pass demo
    print("\n1️⃣  Manual RNN forward pass (input_size=1, hidden=4, output=1):")
    rnn = ManualRNN(input_size=1, hidden_size=4, output_size=1)
    X   = np.random.randn(10, 1)  # 10 timesteps
    outputs, hidden_states = rnn.forward(X)
    print(f"   Input shape: {X.shape}")
    print(f"   Output shape: {outputs.shape}")
    print(f"   Hidden states: {len(hidden_states)} steps, each ({rnn.H}, 1)")
    print(f"   Outputs (first 5): {outputs[:5].round(4)}")

    # 2. Vanishing gradient visualization
    print("\n2️⃣  Visualizing vanishing/exploding gradient problem...")
    fig1 = demonstrate_vanishing_gradient()
    fig1.savefig("rnn_vanishing_gradient.png", dpi=150, bbox_inches="tight")
    plt.close(fig1)
    print("✅ Saved: rnn_vanishing_gradient.png")

    # 3. RNN vs LSTM comparison
    if HAS_TF:
        print("\n3️⃣  RNN vs LSTM on long-range dependency series...")
        comp = rnn_vs_lstm_comparison(seq_len=30, n=500)
        if comp:
            print(f"\n   Winner: {'LSTM' if comp.get('LSTM', 99) < comp.get('Vanilla RNN', 99) else 'Vanilla RNN'}")
            print("   (LSTM typically wins on long-range dependency tasks)")
    else:
        print("\n3️⃣  RNN vs LSTM comparison skipped (TensorFlow not available)")

    print("\n💡 Key Takeaway:")
    print("   Vanilla RNN is a great conceptual foundation, but in practice")
    print("   always choose LSTM or GRU due to the vanishing gradient problem.")
    print("=" * 60)


if __name__ == "__main__":
    main()
