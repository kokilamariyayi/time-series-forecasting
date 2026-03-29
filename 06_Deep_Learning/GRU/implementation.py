"""
GRU — Gated Recurrent Unit for Time Series Forecasting
========================================================
Complete GRU implementation with:
- Sliding window sequence creation
- Stacked GRU architecture (TensorFlow/Keras)
- Training with early stopping
- Evaluation and comparison with LSTM
- PyTorch GRU class as alternative backend

Author: Time Series Repository
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from typing import Tuple, List, Optional
import warnings
warnings.filterwarnings("ignore")

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import GRU, Dense, Dropout, Input
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    BACKEND = "tensorflow"
except ImportError:
    try:
        import torch
        import torch.nn as nn
        BACKEND = "pytorch"
    except ImportError:
        BACKEND = "none"
        print("⚠️ Neither TensorFlow nor PyTorch found.")


# ─────────────────────────────────────────────
# 1. DATA UTILITIES
# ─────────────────────────────────────────────

def generate_complex_series(n: int = 600, seed: int = 42) -> pd.Series:
    """Complex series: trend + multiple seasonalities + non-linear effects."""
    np.random.seed(seed)
    t = np.arange(n)
    dates = pd.date_range("2019-01-01", periods=n, freq="D")

    trend = 50 + 0.07 * t + 0.00005 * t ** 2  # slight non-linear trend
    weekly = 8 * np.sin(2 * np.pi * t / 7)
    annual = 20 * np.sin(2 * np.pi * t / 365.25) + 10 * np.cos(4 * np.pi * t / 365.25)
    # Non-linear: spike on weekends
    dow = pd.DatetimeIndex(dates).dayofweek
    weekend = np.where(dow >= 5, 15, 0)
    noise = np.random.normal(0, 3, n)

    values = trend + weekly + annual + weekend + noise
    return pd.Series(np.maximum(values, 0), index=dates, name="complex_series")


def create_sequences(
    data: np.ndarray, seq_len: int, horizon: int = 1
) -> Tuple[np.ndarray, np.ndarray]:
    """Sliding window X, y sequences."""
    X, y = [], []
    for i in range(len(data) - seq_len - horizon + 1):
        X.append(data[i: i + seq_len])
        y.append(data[i + seq_len: i + seq_len + horizon])
    X = np.array(X).reshape(-1, seq_len, 1)
    y = np.array(y)
    return X, y.flatten() if horizon == 1 else y


def prepare_data(
    series: pd.Series,
    seq_len: int = 30,
    horizon: int = 1,
    test_size: float = 0.15,
    val_size: float = 0.15
) -> dict:
    """Scale, create sequences, split."""
    vals = series.values.reshape(-1, 1)
    n = len(vals)
    n_test = int(n * test_size)
    n_val  = int(n * val_size)
    n_train = n - n_test - n_val

    scaler = MinMaxScaler()
    train_sc = scaler.fit_transform(vals[:n_train]).flatten()
    val_sc   = scaler.transform(vals[n_train: n_train + n_val]).flatten()
    test_sc  = scaler.transform(vals[n_train + n_val:]).flatten()

    X_tr, y_tr = create_sequences(train_sc, seq_len, horizon)
    X_vl, y_vl = create_sequences(val_sc,   seq_len, horizon)
    X_te, y_te = create_sequences(test_sc,  seq_len, horizon)

    print(f"📊 Data splits → Train: {X_tr.shape} | Val: {X_vl.shape} | Test: {X_te.shape}")
    return {
        "X_train": X_tr, "y_train": y_tr,
        "X_val":   X_vl, "y_val":   y_vl,
        "X_test":  X_te, "y_test":  y_te,
        "scaler": scaler
    }


# ─────────────────────────────────────────────
# 2. TENSORFLOW GRU MODEL
# ─────────────────────────────────────────────

if BACKEND == "tensorflow":

    def build_gru_model(
        seq_len: int,
        units: List[int] = [64, 32],
        dropout: float = 0.2,
        horizon: int = 1,
        lr: float = 0.001
    ) -> keras.Model:
        """
        Stacked GRU model.

        Architecture:
          Input → GRU(units[0], return_sequences) → Dropout → GRU(units[1]) → Dropout → Dense(horizon)
        """
        model = Sequential(name="Stacked_GRU")
        model.add(Input(shape=(seq_len, 1)))

        for i, u in enumerate(units):
            return_seq = (i < len(units) - 1)
            model.add(GRU(u, return_sequences=return_seq, name=f"gru_{i+1}"))
            model.add(Dropout(dropout, name=f"drop_{i+1}"))

        model.add(Dense(horizon, name="output"))
        model.compile(optimizer=keras.optimizers.Adam(lr), loss="mse", metrics=["mae"])
        return model


    class GRUForecaster:
        """GRU forecasting pipeline (TensorFlow backend)."""

        def __init__(
            self,
            seq_len: int = 30,
            units: List[int] = [64, 32],
            dropout: float = 0.2,
            horizon: int = 1,
            lr: float = 0.001
        ):
            self.seq_len = seq_len
            self.units = units
            self.dropout = dropout
            self.horizon = horizon
            self.lr = lr
            self.model = None
            self.scaler = None
            self.history = None

        def build(self):
            self.model = build_gru_model(self.seq_len, self.units, self.dropout, self.horizon, self.lr)
            print("✅ GRU model architecture:")
            self.model.summary()
            return self

        def fit(self, X_train, y_train, X_val, y_val, scaler,
                epochs=100, batch_size=32, patience=15):
            self.scaler = scaler
            cbs = [
                EarlyStopping(monitor="val_loss", patience=patience,
                               restore_best_weights=True, verbose=1),
                ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                   patience=7, min_lr=1e-6, verbose=1)
            ]
            self.history = self.model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                epochs=epochs, batch_size=batch_size,
                callbacks=cbs, verbose=1
            )
            print(f"\n✅ Training done — stopped at epoch {len(self.history.history['loss'])}")
            return self

        def predict(self, X: np.ndarray) -> np.ndarray:
            p = self.model.predict(X, verbose=0)
            return self.scaler.inverse_transform(p.reshape(-1, 1)).flatten()

        def evaluate(self, X_test, y_test) -> Tuple[dict, np.ndarray, np.ndarray]:
            pred = self.predict(X_test)
            y_true = self.scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
            mae_  = mean_absolute_error(y_true, pred)
            rmse_ = np.sqrt(mean_squared_error(y_true, pred))
            mape_ = np.mean(np.abs((y_true - pred) / (np.abs(y_true) + 1e-8))) * 100
            metrics = {"MAE": round(mae_, 4), "RMSE": round(rmse_, 4), "MAPE (%)": round(mape_, 4)}
            print("\n📊 GRU Test Evaluation:")
            for k, v in metrics.items():
                print(f"   {k:<12}: {v}")
            return metrics, pred, y_true

        def plot_training(self) -> plt.Figure:
            fig, ax = plt.subplots(figsize=(12, 4))
            ax.plot(self.history.history["loss"],     color="#2563EB", label="Train Loss")
            ax.plot(self.history.history["val_loss"], color="#EF4444", label="Val Loss")
            ax.set_title("GRU Training History — MSE Loss", fontsize=13, fontweight="bold")
            ax.legend(); ax.grid(True, alpha=0.3)
            ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
            plt.tight_layout()
            return fig

        def plot_predictions(self, y_true, y_pred, title="GRU Forecast") -> plt.Figure:
            fig, ax = plt.subplots(figsize=(14, 5))
            ax.plot(y_true, color="#6B7280", linewidth=1.5, label="Actual")
            ax.plot(y_pred, color="#8B5CF6", linewidth=1.5, linestyle="--", label="GRU Forecast")
            ax.set_title(title, fontsize=14, fontweight="bold")
            ax.legend(); ax.grid(True, alpha=0.3)
            ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
            plt.tight_layout()
            return fig


# ─────────────────────────────────────────────
# 3. PYTORCH GRU MODEL
# ─────────────────────────────────────────────

if BACKEND == "pytorch":
    import torch
    import torch.nn as nn

    class GRUModel(nn.Module):
        """Stacked GRU model (PyTorch)."""
        def __init__(self, input_size=1, hidden_sizes=[64, 32], dropout=0.2, output_size=1):
            super().__init__()
            self.gru_layers = nn.ModuleList()
            in_size = input_size
            for i, h in enumerate(hidden_sizes):
                self.gru_layers.append(nn.GRU(in_size, h, batch_first=True))
                in_size = h
            self.dropout = nn.Dropout(dropout)
            self.fc = nn.Linear(hidden_sizes[-1], output_size)

        def forward(self, x):
            for gru in self.gru_layers:
                x, _ = gru(x)
            x = self.dropout(x[:, -1, :])
            return self.fc(x)


# ─────────────────────────────────────────────
# 4. GRU vs LSTM COMPARISON
# ─────────────────────────────────────────────

def compare_gru_lstm(data: dict, seq_len: int = 30):
    """
    Train both GRU and LSTM on the same data and compare.
    Returns metrics dict for both models.
    """
    if BACKEND != "tensorflow":
        print("⚠️ Comparison requires TensorFlow backend.")
        return {}

    from tensorflow.keras.layers import LSTM as KerasLSTM

    results = {}
    for model_type in ["GRU", "LSTM"]:
        print(f"\n{'─'*45}")
        print(f"  Training {model_type}...")
        print(f"{'─'*45}")

        m = Sequential(name=model_type)
        m.add(Input(shape=(seq_len, 1)))
        if model_type == "GRU":
            m.add(GRU(64, return_sequences=True))
            m.add(Dropout(0.2))
            m.add(GRU(32))
        else:
            m.add(KerasLSTM(64, return_sequences=True))
            m.add(Dropout(0.2))
            m.add(KerasLSTM(32))
        m.add(Dropout(0.2))
        m.add(Dense(1))
        m.compile(optimizer="adam", loss="mse")

        import time
        t0 = time.time()
        m.fit(
            data["X_train"], data["y_train"],
            validation_data=(data["X_val"], data["y_val"]),
            epochs=50, batch_size=32,
            callbacks=[EarlyStopping(patience=10, restore_best_weights=True)],
            verbose=0
        )
        train_time = time.time() - t0

        pred_sc = m.predict(data["X_test"], verbose=0).flatten()
        pred = data["scaler"].inverse_transform(pred_sc.reshape(-1, 1)).flatten()
        y_true = data["scaler"].inverse_transform(data["y_test"].reshape(-1, 1)).flatten()

        rmse = np.sqrt(mean_squared_error(y_true, pred))
        mae  = mean_absolute_error(y_true, pred)
        n_params = m.count_params()

        results[model_type] = {
            "RMSE": round(rmse, 4),
            "MAE":  round(mae, 4),
            "Params": n_params,
            "Train time (s)": round(train_time, 1)
        }
        print(f"  {model_type}: RMSE={rmse:.4f} | MAE={mae:.4f} | Params={n_params} | Time={train_time:.1f}s")

    return results


# ─────────────────────────────────────────────
# 5. MAIN DEMO
# ─────────────────────────────────────────────

def main():
    print("=" * 60)
    print(f"  GRU FORECASTING DEMO  |  Backend: {BACKEND.upper()}")
    print("=" * 60)

    series = generate_complex_series(n=600)
    print(f"\n📊 Series: {len(series)} obs")

    SEQ_LEN = 30
    data = prepare_data(series, seq_len=SEQ_LEN, horizon=1, test_size=0.15, val_size=0.15)

    if BACKEND == "tensorflow":
        gru = GRUForecaster(seq_len=SEQ_LEN, units=[64, 32], dropout=0.2, horizon=1)
        gru.build()
        gru.fit(
            data["X_train"], data["y_train"],
            data["X_val"],   data["y_val"],
            scaler=data["scaler"],
            epochs=100, batch_size=32, patience=15
        )

        metrics, y_pred, y_true = gru.evaluate(data["X_test"], data["y_test"])

        fig1 = gru.plot_training()
        fig1.savefig("gru_training.png", dpi=150, bbox_inches="tight")

        fig2 = gru.plot_predictions(y_true, y_pred)
        fig2.savefig("gru_predictions.png", dpi=150, bbox_inches="tight")

        # GRU vs LSTM comparison
        print("\n\n🆚 GRU vs LSTM Comparison:")
        comparison = compare_gru_lstm(data, SEQ_LEN)
        if comparison:
            comp_df = pd.DataFrame(comparison).T
            print("\n" + comp_df.to_string())

        print("\n✅ Plots saved: gru_training.png, gru_predictions.png")

    elif BACKEND == "pytorch":
        print("⚠️ Full PyTorch training loop not shown. See GRUModel class above.")
    else:
        print("❌ No DL backend available.")

    print("=" * 60)


if __name__ == "__main__":
    main()
