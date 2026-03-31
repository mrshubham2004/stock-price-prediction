"""
LSTM (Long Short-Term Memory) Model
-------------------------------------
Deep Learning model designed for sequential/time series data.

Why LSTM for stocks?
- Standard neural networks treat each input independently
- LSTM has memory cells that remember patterns from the past
- The 'forget gate' learns which past information is relevant
- Ideal for learning patterns in 60-day price sequences

Architecture:
  Input → LSTM(128) → Dropout(0.2) → LSTM(64) → Dropout(0.2) → Dense(1)
"""

import numpy as np
import pandas as pd
import os
import joblib
from src.utils.logger import get_logger

logger = get_logger(__name__)


def create_sequences(data: np.ndarray, sequence_length: int):
    """
    Converts time series data into sequences for LSTM input.

    Example with sequence_length=3:
    Input:  [10, 20, 30, 40, 50]
    Output: X = [[10,20,30], [20,30,40]]  y = [40, 50]

    Args:
        data: Scaled feature array
        sequence_length: Number of past days to use as input

    Returns:
        X: 3D array (samples, timesteps, features)
        y: 1D array (targets)
    """
    X, y = [], []
    for i in range(sequence_length, len(data)):
        X.append(data[i - sequence_length:i])
        y.append(data[i, 0])  # Index 0 = Close price (after scaling)
    return np.array(X), np.array(y)


def build_lstm_model(sequence_length: int, n_features: int, config: dict):
    """
    Builds the LSTM neural network architecture.

    Args:
        sequence_length: Timesteps (60 days)
        n_features: Number of input features
        config: Config dict with LSTM hyperparameters

    Returns:
        Compiled Keras model
    """
    try:
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
        from tensorflow.keras.optimizers import Adam
        from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
    except ImportError:
        raise ImportError("TensorFlow not installed. Run: pip install tensorflow")

    lstm_cfg = config['models']['lstm']

    model = Sequential([
        # First LSTM layer — returns sequences for second LSTM layer
        LSTM(
            units=lstm_cfg['units_layer1'],
            return_sequences=True,
            input_shape=(sequence_length, n_features)
        ),
        Dropout(lstm_cfg['dropout_rate']),
        BatchNormalization(),

        # Second LSTM layer — does NOT return sequences
        LSTM(
            units=lstm_cfg['units_layer2'],
            return_sequences=False
        ),
        Dropout(lstm_cfg['dropout_rate']),
        BatchNormalization(),

        # Output layer — single neuron for price prediction
        Dense(25, activation='relu'),
        Dense(1)
    ])

    model.compile(
        optimizer=Adam(learning_rate=lstm_cfg['learning_rate']),
        loss='huber',         # Huber loss is more robust to outliers than MSE
        metrics=['mae']
    )

    logger.info(f"LSTM model built — Parameters: {model.count_params():,}")
    model.summary()
    return model


def train_lstm(X_train, y_train, X_val, y_val, config: dict, save_dir: str = "models"):
    """
    Trains the LSTM model with early stopping and learning rate scheduling.

    Key callbacks:
    - EarlyStopping: Stops training if validation loss doesn't improve
    - ReduceLROnPlateau: Reduces LR when learning plateaus
    - ModelCheckpoint: Saves best model automatically
    """
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

    lstm_cfg = config['models']['lstm']
    os.makedirs(save_dir, exist_ok=True)

    sequence_length = lstm_cfg['sequence_length']
    n_features = X_train.shape[2]

    model = build_lstm_model(sequence_length, n_features, config)

    best_model_path = os.path.join(save_dir, "lstm_best.keras")

    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=lstm_cfg['patience'],
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        ),
        ModelCheckpoint(
            filepath=best_model_path,
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        )
    ]

    logger.info(f"Training LSTM for max {lstm_cfg['epochs']} epochs...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=lstm_cfg['epochs'],
        batch_size=lstm_cfg['batch_size'],
        callbacks=callbacks,
        verbose=1
    )

    logger.info(f"Training complete. Best val_loss: {min(history.history['val_loss']):.6f}")
    return model, history


def load_lstm_model(model_path: str = "models/lstm_best.keras"):
    """Loads saved LSTM model."""
    from tensorflow.keras.models import load_model
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"LSTM model not found: {model_path}")
    return load_model(model_path)