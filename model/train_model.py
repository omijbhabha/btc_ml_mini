import numpy as np
import pandas as pd
import yfinance as yf
from bitcoin_price_predictor import BitcoinPricePredictor

def get_bitcoin_data(seq_len=10):
    # Download daily BTC-USD data for the last 3 years
    df = yf.download('BTC-USD', period='3y', interval='1d')
    df = df.dropna()
    df = df.reset_index()
    prices = df['Close'].values
    # Prepare sequences for LSTM
    X, y = [], []
    for i in range(len(prices) - seq_len):
        X.append(prices[i:i+seq_len])
        y.append(prices[i+seq_len])
    X = np.array(X)
    y = np.array(y)
    X = X.reshape((X.shape[0], X.shape[1], 1))  # (samples, timesteps, features)
    return X, y


def main():
    seq_len = 10
    X, y = get_bitcoin_data(seq_len)
    predictor = BitcoinPricePredictor(seq_len=seq_len)
    predictor.train(X, y)
    predictor.save('bitcoin_model.h5')
    print('Model trained and saved as model/bitcoin_model.h5')

if __name__ == '__main__':
    main()
