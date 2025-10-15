
import numpy as np
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping
import os

class BitcoinPricePredictor:
    def __init__(self, seq_len=10):
        self.seq_len = seq_len
        self.model = None

    def build_model(self, input_shape):
        model = Sequential()
        model.add(LSTM(50, activation='relu', input_shape=input_shape))
        model.add(Dense(1))
        model.compile(optimizer='adam', loss='mean_squared_error')
        return model

    def train(self, X, y):
        # X shape: (samples, timesteps, features)
        self.model = self.build_model((X.shape[1], X.shape[2]))
        es = EarlyStopping(monitor='loss', patience=5, restore_best_weights=True)
        self.model.fit(X, y, epochs=50, batch_size=16, verbose=0, callbacks=[es])

    def predict(self, X):
        # X shape: (samples, timesteps, features)
        return self.model.predict(X).flatten()

    def save(self, path):
        self.model.save(path)

    def load(self, path):
        self.model = load_model(path)
