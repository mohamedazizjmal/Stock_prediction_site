import numpy as np


class LSTMModel:
    """LSTM model for stock price prediction using TensorFlow/Keras."""

    def __init__(self, lookback: int = 60):
        self.lookback = lookback
        self.model = None
        self.history = None

    def build(self, input_shape: tuple):
        """Build the LSTM architecture."""
        import tensorflow as tf
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Input, LSTM, Dense, Dropout

        tf.keras.backend.clear_session()

        # Keep behavior stable across reruns
        tf.random.set_seed(42)
        np.random.seed(42)

        model = Sequential([
            Input(shape=input_shape),
            LSTM(50, return_sequences=True),
            Dropout(0.2),
            LSTM(50, return_sequences=False),
            Dropout(0.2),
            Dense(25, activation="relu"),
            Dense(1),
        ])
        optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)
        loss = tf.keras.losses.Huber(delta=1.0)
        model.compile(optimizer=optimizer, loss=loss)
        self.model = model

    def train(self, X_train, y_train, epochs: int = 50, batch_size: int = 32):
        """Train the LSTM model."""
        import tensorflow as tf

        if self.model is None:
            self.build(input_shape=(X_train.shape[1], X_train.shape[2]))

        batch_size = int(max(1, min(batch_size, len(X_train))))

        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=10,
                restore_best_weights=True,
                min_delta=1e-5,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=5,
                min_lr=1e-5,
                verbose=0,
            ),
        ]

        self.history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.1,
            shuffle=False,
            callbacks=callbacks,
            verbose=0,
        )

    def predict(self, X) -> np.ndarray:
        """Generate predictions."""
        return self.model.predict(X, verbose=0).flatten()
