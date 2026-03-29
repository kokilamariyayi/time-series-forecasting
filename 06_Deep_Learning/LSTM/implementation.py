"""
LSTM for Time Series Forecasting
==================================
Production-grade LSTM implementation with:
- Sliding window dataset creation
- Stacked LSTM with Dropout
- Early stopping and LR scheduling
- Multi-step forecasting
- Full evaluation pipeline

Author: Time Series Repository
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from typing import Tuple, Optional, List
import warnings
warnings.filterwarnings("ignore")

# Try TensorFlow; fall back to PyTorch stub if unavailable
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
    BACKEND = "tensorflow"
except ImportError:
    try:
        import torch
        import torch.nn as nn
        BACKEND = "pytorch"
    except ImportError:
        BACKEND = "none"
        print("⚠️ Neither TensorFlow nor PyTorch found. Install one to run LSTM.")


# ─────────────────────────────────────────────
# 1. DATA PREPARATION
# ─────────────────────────────────────────────

def generate_sample_data(n: int = 500, seed: int = 42) -> pd.Series:
    """Generate synthetic time series with trend, seasonality, and noise."""
    np.random.seed(seed)
    t = np.arange(n)
    trend = 0.05 * t
    season = 10 * np.sin(2 * np.pi * t / 52) + 5 * np.sin(2 * np.pi * t / 12)
    noise = np.random.normal(0, 1.5, n)
    values = 50 + trend + season + noise
    dates = pd.date_range("2018-01-01", periods=n, freq="W")
    return pd.Series(values, index=dates, name="synthetic_series")


def create_sequences(
    data: np.ndarray,
    seq_length: int,
    forecast_horizon: int = 1
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create sliding window (X, y) sequences for LSTM training.

    Parameters
    ----------
    data : np.ndarray
        Normalized 1D time series values.
    seq_length : int
        Look-back window size.
    forecast_horizon : int
        Number of future steps to predict.

    Returns
    -------
    X : shape (n_samples, seq_length, 1)
    y : shape (n_samples, forecast_horizon)
    """
    X, y = [], []
    for i in range(len(data) - seq_length - forecast_horizon + 1):
        X.append(data[i : i + seq_length])
        y.append(data[i + seq_length : i + seq_length + forecast_horizon])
    X = np.array(X).reshape(-1, seq_length, 1)
    y = np.array(y)
    if forecast_horizon == 1:
        y = y.flatten()
    return X, y


def prepare_data(
    series: pd.Series,
    seq_length: int = 52,
    forecast_horizon: int = 1,
    test_size: float = 0.15,
    val_size: float = 0.15
) -> dict:
    """
    Full data preparation pipeline:
    - Scale
    - Create sequences
    - Train/Val/Test split (time-ordered)

    Returns dict with all splits, scaler, and metadata.
    """
    values = series.values.reshape(-1, 1)

    # Split raw indices first (to avoid leakage)
    n = len(values)
    n_test = int(n * test_size)
    n_val = int(n * val_size)
    n_train = n - n_test - n_val

    train_raw = values[:n_train]
    val_raw = values[n_train : n_train + n_val]
    test_raw = values[n_train + n_val:]

    # Fit scaler on train ONLY
    scaler = MinMaxScaler(feature_range=(0, 1))
    train_scaled = scaler.fit_transform(train_raw).flatten()
    val_scaled = scaler.transform(val_raw).flatten()
    test_scaled = scaler.transform(test_raw).flatten()

    # Create sequences
    X_train, y_train = create_sequences(train_scaled, seq_length, forecast_horizon)
    X_val, y_val = create_sequences(val_scaled, seq_length, forecast_horizon)
    X_test, y_test = create_sequences(test_scaled, seq_length, forecast_horizon)

    print(f"📊 Data Preparation Summary:")
    print(f"   Sequence length  : {seq_length}")
    print(f"   Forecast horizon : {forecast_horizon}")
    print(f"   X_train shape    : {X_train.shape}")
    print(f"   X_val shape      : {X_val.shape}")
    print(f"   X_test shape     : {X_test.shape}")

    return {
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val,   "y_val": y_val,
        "X_test": X_test,  "y_test": y_test,
        "scaler": scaler,
        "series": series,
        "seq_length": seq_length
    }


# ─────────────────────────────────────────────
# 2. TENSORFLOW/KERAS LSTM MODEL
# ─────────────────────────────────────────────

if BACKEND == "tensorflow":

    def build_lstm_model(
        seq_length: int,
        n_units: List[int] = [128, 64],
        dropout_rate: float = 0.2,
        forecast_horizon: int = 1,
        learning_rate: float = 0.001
    ) -> keras.Model:
        """
        Build a stacked LSTM model.

        Architecture:
          Input → LSTM(n_units[0]) → Dropout → LSTM(n_units[1]) → Dense(forecast_horizon)

        Parameters
        ----------
        seq_length : int
        n_units : list of int — units per LSTM layer
        dropout_rate : float
        forecast_horizon : int
        learning_rate : float

        Returns
        -------
        Compiled Keras model.
        """
        model = Sequential(name="Stacked_LSTM")
        model.add(Input(shape=(seq_length, 1)))

        for i, units in enumerate(n_units):
            return_sequences = (i < len(n_units) - 1)
            model.add(LSTM(units, return_sequences=return_sequences, name=f"lstm_{i+1}"))
            model.add(Dropout(dropout_rate, name=f"dropout_{i+1}"))

        model.add(Dense(forecast_horizon, name="output"))

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
            loss="mse",
            metrics=["mae"]
        )
        return model


    class LSTMForecaster:
        """End-to-end LSTM forecasting pipeline (TensorFlow backend)."""

        def __init__(
            self,
            seq_length: int = 52,
            n_units: List[int] = [128, 64],
            dropout_rate: float = 0.2,
            forecast_horizon: int = 1,
            learning_rate: float = 0.001
        ):
            self.seq_length = seq_length
            self.n_units = n_units
            self.dropout_rate = dropout_rate
            self.forecast_horizon = forecast_horizon
            self.learning_rate = learning_rate
            self.model = None
            self.scaler = None
            self.history = None

        def build(self):
            self.model = build_lstm_model(
                seq_length=self.seq_length,
                n_units=self.n_units,
                dropout_rate=self.dropout_rate,
                forecast_horizon=self.forecast_horizon,
                learning_rate=self.learning_rate
            )
            print(f"✅ Model built:")
            self.model.summary()
            return self

        def fit(
            self,
            X_train, y_train,
            X_val, y_val,
            scaler,
            epochs: int = 100,
            batch_size: int = 32,
            patience: int = 15
        ):
            self.scaler = scaler

            callbacks = [
                EarlyStopping(
                    monitor="val_loss", patience=patience,
                    restore_best_weights=True, verbose=1
                ),
                ReduceLROnPlateau(
                    monitor="val_loss", factor=0.5, patience=7,
                    min_lr=1e-6, verbose=1
                )
            ]

            self.history = self.model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                epochs=epochs,
                batch_size=batch_size,
                callbacks=callbacks,
                verbose=1
            )
            print(f"\n✅ Training complete (stopped at epoch {len(self.history.history['loss'])})")
            return self

        def predict(self, X: np.ndarray) -> np.ndarray:
            """Predict and inverse-transform."""
            pred_scaled = self.model.predict(X, verbose=0)
            if self.forecast_horizon == 1:
                pred_scaled = pred_scaled.flatten().reshape(-1, 1)
            return self.scaler.inverse_transform(pred_scaled).flatten()

        def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
            """Evaluate on test set with original scale."""
            pred = self.predict(X_test)
            y_true = self.scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

            mae = mean_absolute_error(y_true, pred)
            rmse = np.sqrt(mean_squared_error(y_true, pred))
            nonzero = y_true != 0
            mape = np.mean(np.abs((y_true[nonzero] - pred[nonzero]) / y_true[nonzero])) * 100

            metrics = {"MAE": round(mae, 4), "RMSE": round(rmse, 4), "MAPE (%)": round(mape, 4)}
            print("\n📊 Test Set Evaluation:")
            for k, v in metrics.items():
                print(f"   {k:<12}: {v}")
            return metrics, pred, y_true

        def plot_training(self):
            """Plot train/val loss curves."""
            fig, axes = plt.subplots(1, 2, figsize=(14, 4))
            fig.suptitle("LSTM Training History", fontsize=14, fontweight="bold")

            axes[0].plot(self.history.history["loss"], label="Train Loss", color="#2563EB")
            axes[0].plot(self.history.history["val_loss"], label="Val Loss", color="#EF4444")
            axes[0].set_title("MSE Loss")
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)

            axes[1].plot(self.history.history["mae"], label="Train MAE", color="#10B981")
            axes[1].plot(self.history.history["val_mae"], label="Val MAE", color="#F59E0B")
            axes[1].set_title("MAE")
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)

            plt.tight_layout()
            return fig

        def plot_predictions(self, y_true: np.ndarray, y_pred: np.ndarray, title: str = "LSTM Forecast"):
            """Plot actual vs predicted."""
            fig, ax = plt.subplots(figsize=(14, 5))
            ax.plot(y_true, color="#6B7280", linewidth=1.5, label="Actual")
            ax.plot(y_pred, color="#2563EB", linewidth=1.5, linestyle="--", label="LSTM Forecast")
            ax.set_title(title, fontsize=14, fontweight="bold")
            ax.legend()
            ax.grid(True, alpha=0.3)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            plt.tight_layout()
            return fig


# ─────────────────────────────────────────────
# 3. PYTORCH LSTM MODEL (ALTERNATIVE BACKEND)
# ─────────────────────────────────────────────

if BACKEND == "pytorch":
    import torch
    import torch.nn as nn

    class LSTMModel(nn.Module):
        def __init__(self, input_size=1, hidden_sizes=[128, 64], dropout=0.2, output_size=1):
            super().__init__()
            self.lstm_layers = nn.ModuleList()
            in_size = input_size
            for i, h in enumerate(hidden_sizes):
                self.lstm_layers.append(
                    nn.LSTM(in_size, h, batch_first=True)
                )
                in_size = h
            self.dropout = nn.Dropout(dropout)
            self.fc = nn.Linear(hidden_sizes[-1], output_size)

        def forward(self, x):
            for lstm in self.lstm_layers:
                x, _ = lstm(x)
            x = self.dropout(x[:, -1, :])  # Take last timestep
            return self.fc(x)


# ─────────────────────────────────────────────
# 4. MAIN DEMO
# ─────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  LSTM FORECASTING DEMO")
    print(f"  Backend: {BACKEND.upper()}")
    print("=" * 60)

    # Generate data
    series = generate_sample_data(n=600)
    print(f"\n📊 Series: {len(series)} observations")

    # Prepare data
    data = prepare_data(series, seq_length=52, forecast_horizon=1, test_size=0.15, val_size=0.15)

    if BACKEND == "tensorflow":
        forecaster = LSTMForecaster(
            seq_length=52,
            n_units=[128, 64],
            dropout_rate=0.2,
            forecast_horizon=1,
            learning_rate=0.001
        )
        forecaster.build()
        forecaster.fit(
            data["X_train"], data["y_train"],
            data["X_val"], data["y_val"],
            scaler=data["scaler"],
            epochs=100, batch_size=32, patience=15
        )

        # Evaluate
        metrics, y_pred, y_true = forecaster.evaluate(data["X_test"], data["y_test"])

        # Plots
        fig1 = forecaster.plot_training()
        fig1.savefig("lstm_training.png", dpi=150, bbox_inches="tight")

        fig2 = forecaster.plot_predictions(y_true, y_pred)
        fig2.savefig("lstm_predictions.png", dpi=150, bbox_inches="tight")

        print("\n✅ Plots saved: lstm_training.png, lstm_predictions.png")

    elif BACKEND == "pytorch":
        print("⚠️ PyTorch training loop not shown in demo. See LSTMModel class above.")
    else:
        print("❌ No deep learning backend available. Install TensorFlow or PyTorch.")

    print("\n" + "=" * 60)
    print("  LSTM DEMO COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
